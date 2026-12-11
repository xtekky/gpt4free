//! `g4f uninstall`: remove the launcher and the data it manages.

use std::path::PathBuf;

use anyhow::{bail, Context};

use crate::paths;

#[derive(Debug, Default)]
struct Options {
    keep_binary: bool,
    keep_data: bool,
    dry_run: bool,
    help: bool,
}

pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let mut opts = Options::default();
    for arg in args {
        match arg.as_str() {
            "--keep-binary" => opts.keep_binary = true,
            "--keep-data" => opts.keep_data = true,
            "--dry-run" | "-n" => opts.dry_run = true,
            "help" | "--help" | "-h" => opts.help = true,
            other => bail!("uninstall: unknown option {other:?}"),
        }
    }
    if opts.help {
        print_help();
        return Ok(0);
    }

    if !opts.keep_data {
        for dir in targets() {
            if !dir.exists() {
                println!("uninstall: {} (not present)", dir.display());
                continue;
            }
            if opts.dry_run {
                println!("uninstall: would remove {}", dir.display());
                continue;
            }
            std::fs::remove_dir_all(&dir)
                .with_context(|| format!("removing {}", dir.display()))?;
            println!("uninstall: removed {}", dir.display());
        }
    }

    if opts.keep_binary {
        println!("uninstall: kept the g4f binary (--keep-binary)");
        return Ok(0);
    }
    let exe = paths::canonical_or_self(
        &std::env::current_exe().context("locating the running g4f executable")?,
    );
    if opts.dry_run {
        println!("uninstall: would remove {}", exe.display());
        return Ok(0);
    }
    if let Err(err) = std::fs::remove_file(&exe) {
        eprintln!("g4f: removing {}: {err}", exe.display());
        eprintln!("g4f: close any running g4f process and remove the file manually");
        return Ok(1);
    }
    println!("uninstall: removed {}", exe.display());
    println!("uninstall: done");
    Ok(0)
}

fn targets() -> Vec<PathBuf> {
    let mut dirs = vec![paths::install_dir(), paths::browser_dir(), paths::cache_dir()];
    dirs.sort();
    dirs.dedup();
    dirs
}

pub fn print_help() {
    println!("g4f uninstall - remove g4f and its managed data");
    println!();
    println!("Usage:");
    println!("  g4f uninstall                 remove the binary, runtime, browser and caches");
    println!("  g4f uninstall --keep-binary   keep the g4f executable");
    println!("  g4f uninstall --keep-data     keep the runtime, browser and caches");
    println!("  g4f uninstall --dry-run       show what would be removed");
    println!();
    println!("User configuration outside the managed directories (for example cookies or");
    println!("model settings in the g4f config directory) is left untouched. To remove a");
    println!("single Python package instead, use: g4f uninstall g4f");
}
