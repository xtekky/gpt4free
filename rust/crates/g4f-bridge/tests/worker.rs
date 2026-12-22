//! Talks to the real Python worker (skipped when python or g4f is missing).

use g4f_bridge::{Bridge, BridgeConfig, Event};
use serde_json::json;

fn bridge() -> Option<Bridge> {
    let cfg = BridgeConfig::default();
    cfg.g4f_path.as_ref()?;
    Some(Bridge::new(cfg))
}

#[tokio::test]
async fn ping_providers_and_unknown_op() {
    let Some(bridge) = bridge() else {
        eprintln!("g4f checkout not found; skipping");
        return;
    };
    if let Err(e) = bridge.start().await {
        eprintln!("python worker unavailable ({e}); skipping");
        return;
    }
    let info = bridge.info().expect("ready info");
    assert_eq!(info["protocol"], 1);

    let providers = bridge
        .call("providers", json!({}))
        .await
        .expect("providers");
    let list = providers.as_array().expect("list");
    assert!(list.iter().any(|p| p["name"] == "AnyProvider"));

    let err = bridge.call("does-not-exist", json!({})).await.unwrap_err();
    assert_eq!(err.kind, "ValueError");

    let err = bridge
        .call("provider_detail", json!({"provider": "NoSuchProvider123"}))
        .await
        .unwrap_err();
    assert!(err.is("ProviderNotFoundError"), "{err:?}");

    // Concurrent requests are multiplexed over one worker.
    let (a, b) = tokio::join!(
        bridge.call("ping", json!({})),
        bridge.call("ping", json!({}))
    );
    assert!(a.is_ok() && b.is_ok());

    // Dropping a handle cancels it without breaking the worker.
    let mut h = bridge.request("ping", json!({})).await.unwrap();
    drop(h.next().await);
    drop(h);
    assert!(bridge.call("ping", json!({})).await.is_ok());
    let mut h = bridge.request("ping", json!({})).await.unwrap();
    let mut saw_end = false;
    while let Some(ev) = h.next().await {
        if matches!(ev, Event::End) {
            saw_end = true;
        }
    }
    assert!(saw_end);
}

/// Streams, mid-stream cancellation, many concurrent requests and very long
/// request lines all go through the same worker without breaking it.
#[tokio::test]
async fn streaming_cancel_and_large_requests() {
    let mut cfg = BridgeConfig::default();
    if cfg.g4f_path.is_none() {
        eprintln!("g4f checkout not found; skipping");
        return;
    }
    cfg.env.push(("G4F_BRIDGE_BENCH".into(), "1".into()));
    let bridge = Bridge::new(cfg);
    if let Err(e) = bridge.start().await {
        eprintln!("python worker unavailable ({e}); skipping");
        return;
    }

    // Full stream: every chunk arrives, in order, followed by End.
    let mut h = bridge
        .request("bench_stream", json!({"n": 500, "text": "привет "}))
        .await
        .unwrap();
    let mut chunks = 0;
    let mut ended = false;
    while let Some(ev) = h.next().await {
        match ev {
            Event::Chunk(c) => {
                assert_eq!(c.as_str(), "привет ");
                chunks += 1;
            }
            Event::End => ended = true,
            Event::Error(e) => panic!("{e:?}"),
            Event::Result(_) => {}
        }
    }
    assert!(ended);
    assert_eq!(chunks, 500);

    // Cancel a long stream after a few chunks.
    let mut h = bridge
        .request("bench_stream", json!({"n": 10_000_000}))
        .await
        .unwrap();
    for _ in 0..3 {
        assert!(matches!(h.next().await, Some(Event::Chunk(_))));
    }
    drop(h);

    // A request line far larger than any pipe/stream buffer.
    let big = "x".repeat(4 * 1024 * 1024);
    let info = bridge.call("ping", json!({"padding": big})).await.unwrap();
    assert_eq!(info["protocol"], 1);

    // Many concurrent requests are multiplexed and all complete.
    let mut set = tokio::task::JoinSet::new();
    for _ in 0..200 {
        let b = bridge.clone();
        set.spawn(async move { b.call("ping", json!({})).await });
    }
    let mut ok = 0;
    while let Some(r) = set.join_next().await {
        assert!(r.expect("join").is_ok());
        ok += 1;
    }
    assert_eq!(ok, 200);
}
