//! `-v <version>` pinning for the Python `g4f` package.

use std::path::PathBuf;

use crate::paths;

pub const PACKAGE: &str = "g4f";
pub const LATEST: &str = "latest";

pub fn pin_file() -> PathBuf {
    paths::runtime_dir().join(".g4f-version")
}

pub fn installed_stamp() -> PathBuf {
    paths::runtime_dir().join(".installed")
}

pub fn builtin_stamp() -> PathBuf {
    paths::runtime_dir().join(".builtin")
}

/// Parse a leading `-v <version>` (or `-v latest`) and strip it from the args.
/// A bare `-v` stays a version query, exactly like the Go launcher.
pub fn parse_version_flag(args: &[String]) -> (Option<String>, bool, Vec<String>) {
    if args.len() < 2 || args[0] != "-v" || !looks_like_version(&args[1]) {
        return (None, false, args.to_vec());
    }
    let mut pin = args[1].clone();
    if pin == LATEST {
        pin.clear();
    }
    let pin = if pin.is_empty() { None } else { Some(pin) };
    (pin, true, args[2..].to_vec())
}

pub fn looks_like_version(value: &str) -> bool {
    value == LATEST || value.chars().next().is_some_and(|c| c.is_ascii_digit())
}

/// Resolve the effective pin: an explicit flag wins, otherwise the stored pin.
pub fn resolve(args: &[String]) -> (Option<String>, bool, Vec<String>) {
    let (pin, explicit, rest) = parse_version_flag(args);
    if !explicit {
        return (read_pinned().filter(|p| !p.is_empty()), false, rest);
    }
    if pin.is_none() {
        if let Err(err) = write_pinned(None) {
            eprintln!("g4f: clearing version pin: {err}");
        }
    }
    (pin, true, rest)
}

pub fn read_pinned() -> Option<String> {
    let data = std::fs::read_to_string(pin_file()).ok()?;
    let value = data.trim();
    (!value.is_empty()).then(|| value.to_string())
}

pub fn write_pinned(pin: Option<&str>) -> std::io::Result<()> {
    match pin.filter(|p| !p.is_empty()) {
        Some(pin) => {
            std::fs::create_dir_all(paths::runtime_dir())?;
            std::fs::write(pin_file(), format!("{pin}\n"))
        }
        None => match std::fs::remove_file(pin_file()) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err),
        },
    }
}

pub fn g4f_is_installed() -> bool {
    installed_stamp().is_file()
}

pub fn builtin() -> bool {
    builtin_stamp().is_file()
}

pub fn mark_installed() -> std::io::Result<()> {
    std::fs::create_dir_all(paths::runtime_dir())?;
    std::fs::write(installed_stamp(), "g4f installed\n")
}

pub fn mark_builtin() -> std::io::Result<()> {
    mark_installed()?;
    std::fs::write(builtin_stamp(), "builtin\n")
}

pub fn clear_builtin() {
    let _ = std::fs::remove_file(builtin_stamp());
}

pub fn needs_install(pin: Option<&str>) -> bool {
    if !g4f_is_installed() {
        return true;
    }
    match pin {
        Some(pin) => read_pinned().as_deref() != Some(pin),
        None => false,
    }
}

pub fn spec(pin: Option<&str>) -> String {
    match pin {
        Some(pin) => format!("{PACKAGE}[slim]=={pin}"),
        None => format!("{PACKAGE}[slim]"),
    }
}

/// An editable/local checkout install (`pip install -e /path`) is the
/// image's own g4f and must not be replaced by PyPI upgrades.
pub fn is_editable_install(pip_args: &[String]) -> bool {
    if pip_args.first().map(String::as_str) != Some("install") {
        return false;
    }
    pip_args[1..].iter().any(|arg| {
        if arg == "-e" || arg == "--editable" || arg.starts_with("--editable=") {
            return true;
        }
        if arg.starts_with('-') {
            return false;
        }
        let name = arg.split('[').next().unwrap_or(arg);
        name.starts_with('.') || name.starts_with('/') || name.starts_with('~')
    })
}

/// Keep the persisted pin in sync with an explicit `pip install` passthrough.
pub fn sync_with_pip_args(pip_args: &[String]) {
    if pip_args.first().map(String::as_str) != Some("install") {
        return;
    }
    for arg in &pip_args[1..] {
        let name = arg
            .split(['=', ';', ' ', '\t'])
            .next()
            .unwrap_or(arg)
            .split('[')
            .next()
            .unwrap_or(arg);
        if name != PACKAGE {
            continue;
        }
        let pin = arg.split_once("==").map(|(_, version)| version);
        let _ = write_pinned(pin);
        clear_builtin();
        return;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| v.to_string()).collect()
    }

    #[test]
    fn parses_versions() {
        let (pin, explicit, rest) = parse_version_flag(&args(&["-v", "1.5.0", "api"]));
        assert_eq!(pin.as_deref(), Some("1.5.0"));
        assert!(explicit);
        assert_eq!(rest, args(&["api"]));

        let (pin, explicit, rest) = parse_version_flag(&args(&["-v", "latest", "api"]));
        assert!(pin.is_none());
        assert!(explicit);
        assert_eq!(rest, args(&["api"]));

        let (pin, explicit, rest) = parse_version_flag(&args(&["-v", "client"]));
        assert!(pin.is_none());
        assert!(!explicit);
        assert_eq!(rest, args(&["-v", "client"]));
    }

    #[test]
    fn detects_editable_installs() {
        assert!(is_editable_install(&args(&["install", "-e", "/app"])));
        assert!(is_editable_install(&args(&["install", "./gpt4free[all]"])));
        assert!(!is_editable_install(&args(&["install", "g4f"])));
    }

    #[test]
    fn builds_requirements() {
        assert_eq!(spec(None), "g4f[slim]");
        assert_eq!(spec(Some("1.2.3")), "g4f[slim]==1.2.3");
    }
}
