//! `g4f install`: copy the launcher onto a directory that is on `PATH`.
//!
//! `g4f install g4f ...` is a pip passthrough and is handled by the
//! dispatcher, not here.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context};

use crate::paths;
use crate::VERSION;

#[derive(Debug, Default)]
struct Options {
    prefix: Option<String>,
    dry_run: bool,
    help: bool,
}

/// True when `install` refers to the launcher itself instead of pip.
pub fn is_self_install(args: &[String]) -> bool {
    match args.first().map(String::as_str) {
        None => true,
        Some("help" | "--help" | "-h" | "--prefix" | "-p" | "--dry-run" | "-n") => true,
        Some(arg) => arg.starts_with("--prefix="),
    }
}

fn parse(args: &[String]) -> anyhow::Result<Options> {
    let mut opts = Options::default();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        match arg.as_str() {
            "help" | "--help" | "-h" => {
                opts.help = true;
                return Ok(opts);
            }
            "--prefix" | "-p" => {
                index += 1;
                let value = args
                    .get(index)
                    .context("install: --prefix requires a directory")?;
                opts.prefix = Some(value.clone());
            }
            "--dry-run" | "-n" => opts.dry_run = true,
            other if other.starts_with("--prefix=") => {
                opts.prefix = Some(other["--prefix=".len()..].to_string());
            }
            other => bail!("install: unknown option {other:?}"),
        }
        index += 1;
    }
    if opts
        .prefix
        .as_deref()
        .is_some_and(|prefix| prefix.trim().is_empty())
    {
        bail!("install: --prefix must not be empty");
    }
    Ok(opts)
}

pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let opts = parse(args)?;
    if opts.help {
        print_help();
        return Ok(0);
    }

    let prefix = match opts.prefix {
        Some(prefix) => paths::expand_user(&prefix),
        None => install_bin_dir()?,
    };

    let exe = current_exe()?;
    let target = prefix.join(
        exe.file_name()
            .context("install: the executable has no file name")?,
    );

    if paths::same_path(&exe, &target) {
        println!("install: g4f is already installed at {}", target.display());
        return Ok(0);
    }
    if opts.dry_run {
        println!(
            "install: would copy {} to {}",
            exe.display(),
            target.display()
        );
        return Ok(0);
    }
    std::fs::create_dir_all(&prefix)
        .with_context(|| format!("creating {}", prefix.display()))?;
    install_executable(&exe, &target)?;
    println!(
        "install: installed g4f {VERSION} at {}",
        target.display()
    );
    if !paths::path_contains_dir(&prefix) {
        eprintln!("g4f: warning: {} is not on PATH", prefix.display());
    }
    Ok(0)
}

fn current_exe() -> anyhow::Result<PathBuf> {
    let exe = std::env::current_exe().context("locating the running g4f executable")?;
    Ok(paths::canonical_or_self(&exe))
}

fn is_termux() -> bool {
    std::env::var_os("TERMUX_VERSION").is_some()
        || std::env::var("PREFIX").is_ok_and(|prefix| prefix.contains("com.termux"))
}

fn home_bin() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)?;
    Some(home.join(".local").join("bin"))
}

/// Pick a writable directory that is already on `PATH`.
fn install_bin_dir() -> anyhow::Result<PathBuf> {
    if let Ok(prefix) = std::env::var("G4F_GO_PREFIX") {
        let prefix = prefix.trim();
        if !prefix.is_empty() {
            return Ok(PathBuf::from(prefix));
        }
    }
    if is_termux() {
        if let Ok(prefix) = std::env::var("PREFIX") {
            if !prefix.trim().is_empty() {
                return Ok(PathBuf::from(prefix).join("bin"));
            }
        }
    }

    let home = home_bin();
    if let Some(dir) = &home {
        if paths::path_contains_dir(dir)
            && std::fs::create_dir_all(dir).is_ok()
            && paths::dir_writable(dir)
        {
            return Ok(dir.clone());
        }
    }
    if let Some(path) = std::env::var_os("PATH") {
        for entry in std::env::split_paths(&path) {
            let entry = entry.as_path();
            if entry.as_os_str().is_empty() || entry == Path::new(".") {
                continue;
            }
            if paths::dir_writable(entry) {
                return Ok(entry.to_path_buf());
            }
        }
    }
    if let Some(dir) = home {
        if std::fs::create_dir_all(&dir).is_ok() && paths::dir_writable(&dir) {
            return Ok(dir);
        }
    }
    bail!("install: no writable bin directory on PATH (use: g4f install --prefix DIR)")
}

/// Copy `source` to `target` atomically and keep it executable.
fn install_executable(source: &Path, target: &Path) -> anyhow::Result<()> {
    let data = std::fs::read(source)
        .with_context(|| format!("reading {}", source.display()))?;
    let dir = target
        .parent()
        .context("install: the destination has no parent directory")?;
    let temp = dir.join(format!(".g4f-install-{}", std::process::id()));
    let write = || -> anyhow::Result<()> {
        std::fs::write(&temp, &data)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&temp, std::fs::Permissions::from_mode(0o755))?;
        }
        Ok(())
    };
    if let Err(err) = write() {
        let _ = std::fs::remove_file(&temp);
        return Err(err);
    }
    let renamed = std::fs::rename(&temp, target);
    if let Err(err) = renamed {
        #[cfg(windows)]
        {
            // Windows cannot replace a running executable. Keep the old file
            // aside and retry.
            let old = target.with_extension("old");
            let _ = std::fs::remove_file(&old);
            std::fs::rename(target, &old)?;
            if let Err(retry) = std::fs::rename(&temp, target) {
                let _ = std::fs::rename(&old, target);
                let _ = std::fs::remove_file(&temp);
                return Err(retry.into());
            }
            let _ = std::fs::remove_file(&old);
            return Ok(());
        }
        #[cfg(not(windows))]
        {
            let _ = std::fs::remove_file(&temp);
            return Err(err).with_context(|| format!("replacing {}", target.display()));
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(target, std::fs::Permissions::from_mode(0o755));
    }
    Ok(())
}

pub fn print_help() {
    println!("g4f install - put the g4f launcher on PATH");
    println!();
    println!("Usage:");
    println!("  g4f install                    install into a bin directory on PATH");
    println!("  g4f install --prefix DIR       install into DIR");
    println!("  g4f install --dry-run          show the destination without writing");
    println!("  g4f install g4f [args...]      pip passthrough (install the g4f package)");
    println!();
    println!("The launcher is copied as-is; the Python environment and the installed");
    println!("g4f package are not touched. The default destination is $G4F_GO_PREFIX");
    println!("when set, otherwise $PREFIX/bin on Termux, ~/.local/bin when it is on");
    println!("PATH, or the first writable directory on PATH.");
}
