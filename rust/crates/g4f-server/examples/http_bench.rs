//! Tiny HTTP load generator for comparing server builds.
//!
//!     cargo run --release -p g4f-server --example http_bench -- http://127.0.0.1:1337/v1/models 20000 64

use std::time::Instant;

#[tokio::main]
async fn main() {
    let mut args = std::env::args().skip(1);
    let url = args
        .next()
        .unwrap_or_else(|| "http://127.0.0.1:1337/v1/models".into());
    let total: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let concurrency: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(64);
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(concurrency)
        .build()
        .expect("client");
    // Warm up (fills server caches and the connection pool).
    for _ in 0..concurrency {
        let _ = client
            .get(&url)
            .send()
            .await
            .and_then(|r| r.error_for_status());
    }
    let t = Instant::now();
    let mut set = tokio::task::JoinSet::new();
    for w in 0..concurrency {
        let client = client.clone();
        let url = url.clone();
        set.spawn(async move {
            let mut bytes = 0usize;
            for _ in (w..total).step_by(concurrency) {
                let body = client
                    .get(&url)
                    .send()
                    .await
                    .expect("request")
                    .bytes()
                    .await
                    .expect("body");
                bytes += body.len();
            }
            bytes
        });
    }
    let mut bytes = 0;
    while let Some(b) = set.join_next().await {
        bytes += b.expect("join");
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "{url}: {total} requests / {concurrency} concurrent in {dt:.3}s = {:.0} req/s ({:.1} MB/s)",
        total as f64 / dt,
        bytes as f64 / dt / 1e6
    );
}
