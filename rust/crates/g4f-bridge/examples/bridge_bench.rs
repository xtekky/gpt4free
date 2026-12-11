//! Throughput benchmark for the Rust <-> Python bridge.
//!
//!     cargo run --release -p g4f-bridge --example bridge_bench
//!
//! Uses the worker's `bench_stream` op, which is only enabled when
//! G4F_BRIDGE_BENCH=1 is set (the example sets it for the worker).

use std::time::Instant;

use g4f_bridge::{Bridge, BridgeConfig, Event};
use serde_json::json;

#[tokio::main]
async fn main() {
    let mut cfg = BridgeConfig::default();
    cfg.env.push(("G4F_BRIDGE_BENCH".into(), "1".into()));
    let bridge = Bridge::new(cfg);
    bridge.start().await.expect("worker");

    // 1. Request round trips (many small concurrent calls).
    let calls = 4000;
    let concurrency = 64;
    let t = Instant::now();
    let mut set = tokio::task::JoinSet::new();
    for w in 0..concurrency {
        let b = bridge.clone();
        set.spawn(async move {
            for _ in (w..calls).step_by(concurrency) {
                b.call("ping", json!({})).await.expect("ping");
            }
        });
    }
    while set.join_next().await.is_some() {}
    let dt = t.elapsed();
    println!(
        "ping:   {calls} calls / {concurrency} concurrent in {:.3}s = {:.0} req/s",
        dt.as_secs_f64(),
        calls as f64 / dt.as_secs_f64()
    );

    // 2. Streaming throughput (many chunks over many concurrent streams).
    let streams = 32;
    let chunks = 3000;
    let t = Instant::now();
    let mut set = tokio::task::JoinSet::new();
    for _ in 0..streams {
        let b = bridge.clone();
        set.spawn(async move {
            let mut h = b
                .request("bench_stream", json!({"n": chunks, "text": "hello "}))
                .await
                .expect("stream");
            let mut n = 0usize;
            while let Some(ev) = h.next().await {
                match ev {
                    Event::Chunk(_) => n += 1,
                    Event::Error(e) => panic!("{e:?}"),
                    Event::End => break,
                    Event::Result(_) => {}
                }
            }
            n
        });
    }
    let mut total = 0usize;
    while let Some(n) = set.join_next().await {
        total += n.expect("join");
    }
    let dt = t.elapsed();
    println!(
        "stream: {total} chunks / {streams} streams in {:.3}s = {:.0} chunks/s",
        dt.as_secs_f64(),
        total as f64 / dt.as_secs_f64()
    );
}
