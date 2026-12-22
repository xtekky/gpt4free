//! CPU benchmark for the OpenAI response formatter.
//!
//!     cargo run --release -p g4f-core --example completion_bench

use std::time::Instant;

use g4f_core::{CompletionBuilder, CompletionOptions, RawChunk};

fn run(label: &str, opts: CompletionOptions, chunks: usize) {
    let t = Instant::now();
    let mut b = CompletionBuilder::new(opts);
    let mut bytes = 0usize;
    for i in 0..chunks {
        for v in b.push(RawChunk::text(if i % 7 == 0 {
            "привет "
        } else {
            "token "
        })) {
            bytes += serde_json::to_vec(&v).unwrap().len();
        }
    }
    for v in b.finish() {
        bytes += serde_json::to_vec(&v).unwrap().len();
    }
    let dt = t.elapsed();
    println!(
        "{label:<28} {chunks} chunks in {:>8.3} ms ({:.0} chunks/s, {bytes} bytes out)",
        dt.as_secs_f64() * 1e3,
        chunks as f64 / dt.as_secs_f64()
    );
}

fn main() {
    let n = 50_000;
    let base = CompletionOptions {
        stream: true,
        model: "gpt-4o-mini".into(),
        ..Default::default()
    };
    run("stream", base.clone(), n);
    run(
        "stream + max_tokens",
        CompletionOptions {
            max_tokens: Some(u64::MAX / 2),
            ..base.clone()
        },
        n,
    );
    run(
        "stream + stop + max_tokens",
        CompletionOptions {
            max_tokens: Some(u64::MAX / 2),
            stop: vec!["<|end|>".into(), "###".into()],
            ..base.clone()
        },
        n,
    );
    run(
        "non-stream + max_tokens",
        CompletionOptions {
            stream: false,
            max_tokens: Some(u64::MAX / 2),
            ..base
        },
        n,
    );
}
