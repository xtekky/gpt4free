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

    let providers = bridge.call("providers", json!({})).await.expect("providers");
    let list = providers.as_array().expect("list");
    assert!(list.iter().any(|p| p["name"] == "AnyProvider"));

    let err = bridge.call("does-not-exist", json!({})).await.unwrap_err();
    assert_eq!(err.kind, "ValueError");

    let err = bridge.call("provider_detail", json!({"provider": "NoSuchProvider123"})).await.unwrap_err();
    assert!(err.is("ProviderNotFoundError"), "{err:?}");

    // Concurrent requests are multiplexed over one worker.
    let (a, b) = tokio::join!(bridge.call("ping", json!({})), bridge.call("ping", json!({})));
    assert!(a.is_ok() && b.is_ok());

    // Dropping a handle cancels it without breaking the worker.
    let mut h = bridge.request("ping", json!({})).await.unwrap();
    drop(h.next().await);
    drop(h);
    assert!(matches!(bridge.call("ping", json!({})).await, Ok(_)));
    let mut h = bridge.request("ping", json!({})).await.unwrap();
    let mut saw_end = false;
    while let Some(ev) = h.next().await {
        if matches!(ev, Event::End) {
            saw_end = true;
        }
    }
    assert!(saw_end);
}
