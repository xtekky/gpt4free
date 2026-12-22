//! Filesystem locations shared by the launcher commands.
//!
//! These mirror `g4f.config` and the Go launcher: `G4F_CONFIG_DIR` wins,
//! `~/.g4f` is used when it exists, then the platform config directory.

use std::path::{Path, PathBuf};

pub fn home() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn executable_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn is_truthy(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Portable mode stores launcher data next to the executable.
pub fn is_portable() -> bool {
    for key in [
        "G4F_PORTABLE",
        "G4FGO_PORTABLE",
        "PORTABLE",
        "G4F_GO_PORTABLE",
    ] {
        if let Ok(value) = std::env::var(key) {
            if !value.is_empty() && is_truthy(&value) {
                return true;
            }
        }
    }
    let dir = executable_dir();
    [
        ".portable",
        "portable",
        "portable.txt",
        ".g4f-portable",
        "g4f-portable",
        "g4f.portable",
    ]
    .iter()
    .any(|marker| dir.join(marker).exists())
}

pub fn portable_base_dir() -> PathBuf {
    executable_dir().join(".g4f")
}

/// Same lookup order as `g4f.config.get_config_dir()`.
pub fn config_dir() -> PathBuf {
    if is_portable() {
        return portable_base_dir();
    }
    if let Some(dir) = std::env::var_os("G4F_CONFIG_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    let dot = home().join(".g4f");
    if dot.exists() {
        return dot;
    }
    let fallback = if cfg!(windows) {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| home().join("AppData").join("Roaming"))
            .join("g4f")
    } else if cfg!(target_os = "macos") {
        home()
            .join("Library")
            .join("Application Support")
            .join("g4f")
    } else {
        home().join(".config").join("g4f")
    };
    if fallback.exists() {
        fallback
    } else {
        dot
    }
}

/// Central g4f cache (model lists, scrape caches, HTTP cache).
pub fn cache_dir() -> PathBuf {
    std::env::var_os("G4F_CACHE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| config_dir().join("cache"))
}

/// Runtime directory used by the Go launcher for the interpreter and stamps.
pub fn install_dir() -> PathBuf {
    if is_portable() {
        return portable_base_dir().join("python-embed");
    }
    if let Some(dir) = std::env::var_os("G4F_CONFIG_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir).join("python-embed");
        }
    }
    home().join(".g4f").join("python-embed")
}

pub fn runtime_dir() -> PathBuf {
    install_dir().join(".g4f-runtime")
}

pub fn browser_dir() -> PathBuf {
    config_dir().join("browser")
}

pub fn browser_http_cache_dir() -> PathBuf {
    config_dir().join("cache").join("http_cache")
}

pub fn turn_dir() -> PathBuf {
    config_dir().join("turn")
}

pub fn freeflow_dir() -> PathBuf {
    std::env::var_os("G4F_FREEFLOW_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| config_dir().join("freeflow"))
}

pub fn polli_dir() -> PathBuf {
    config_dir().join("polli")
}

pub fn expand_user(path: &str) -> PathBuf {
    if path == "~" {
        return home();
    }
    if let Some(rest) = path.strip_prefix("~/").or_else(|| path.strip_prefix("~\\")) {
        return home().join(rest);
    }
    PathBuf::from(path)
}

/// Resolve symlinks when possible, otherwise keep the original path.
pub fn canonical_or_self(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Test whether two paths refer to the same file.
pub fn same_path(a: &Path, b: &Path) -> bool {
    if canonical_or_self(a) == canonical_or_self(b) {
        return true;
    }
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(ma), Ok(mb)) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                ma.dev() == mb.dev() && ma.ino() == mb.ino()
            }
            #[cfg(not(unix))]
            {
                ma.len() == mb.len() && ma.modified().ok() == mb.modified().ok()
            }
        }
        _ => false,
    }
}

/// A directory is writable when a temporary file can be created in it.
pub fn dir_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let probe = dir.join(format!(".g4f-write-{}", std::process::id()));
    match std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Whether `dir` is one of the entries in `PATH`.
pub fn path_contains_dir(dir: &Path) -> bool {
    let want = canonical_or_self(dir);
    std::env::var_os("PATH")
        .map(|paths| {
            std::env::split_paths(&paths)
                .any(|entry| canonical_or_self(&entry) == want)
        })
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truthy_values() {
        for value in ["1", "true", "YES", "on", " On "] {
            assert!(is_truthy(value), "{value}");
        }
        for value in ["0", "false", "no", "off", ""] {
            assert!(!is_truthy(value), "{value}");
        }
    }

    #[test]
    fn expands_home() {
        assert_eq!(expand_user("~"), home());
        assert_eq!(expand_user("~/bin"), home().join("bin"));
        assert_eq!(expand_user("/tmp/x"), PathBuf::from("/tmp/x"));
    }
}
