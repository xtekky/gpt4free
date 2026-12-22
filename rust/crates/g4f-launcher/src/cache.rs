//! `g4f cache [clear]`.

use anyhow::Context;

use crate::paths;

pub fn run(args: &[String]) -> anyhow::Result<i32> {
    match args.first().map(String::as_str) {
        Some("clear") => clear(),
        Some("help" | "--help" | "-h") => {
            print_help();
            Ok(0)
        }
        Some(other) => {
            eprintln!("g4f: cache: unknown command {other:?}");
            print_help();
            Ok(2)
        }
        None => {
            println!("cache dir: {}", paths::cache_dir().display());
            println!("usage: g4f cache clear   remove all cached g4f data");
            Ok(0)
        }
    }
}

fn print_help() {
    println!("g4f cache - inspect or clear the g4f cache");
    println!();
    println!("Usage:");
    println!("  g4f cache          print the cache directory");
    println!("  g4f cache clear    remove every cached model list, scrape cache and HTTP cache");
    println!();
    println!("The cache directory can be moved with G4F_CACHE_DIR.");
}

fn clear() -> anyhow::Result<i32> {
    let dir = paths::cache_dir();
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            println!("cache dir: {} (already empty)", dir.display());
            return Ok(0);
        }
        Err(err) => return Err(err).context("reading the cache directory"),
    };
    let mut removed = 0usize;
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            std::fs::remove_dir_all(&path)
        } else {
            std::fs::remove_file(&path)
        }
        .with_context(|| format!("removing {}", path.display()))?;
        removed += 1;
    }
    println!("cleared {removed} item(s) from {}", dir.display());
    Ok(0)
}
