//! Finding and driving the Python interpreter that runs the providers.
//!
//! Unlike `g4f-go`, the Rust launcher does not download CPython. It prefers
//! `G4F_PYTHON`, then a launcher-managed runtime if one is already present
//! (created by the Go launcher or a sandbox image), then the system Python.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{bail, Context};
use serde_json::Value;

use crate::paths;
use crate::pin;

#[derive(Debug, Clone)]
pub struct Interpreter {
    pub program: PathBuf,
    pub prefix_args: Vec<String>,
    pub home: Option<PathBuf>,
    /// True when this is an interpreter shipped by the Go launcher/sandbox.
    pub managed: bool,
}

impl Interpreter {
    pub fn display(&self) -> String {
        if self.prefix_args.is_empty() {
            self.program.display().to_string()
        } else {
            format!(
                "{} {}",
                self.program.display(),
                self.prefix_args.join(" ")
            )
        }
    }
}

fn is_executable(path: &Path) -> bool {
    path.is_file()
}

pub fn find_in_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let exts: Vec<String> = if cfg!(windows) {
        std::env::var("PATHEXT")
            .unwrap_or_else(|_| ".EXE;.CMD;.BAT;.COM".into())
            .split(';')
            .map(|e| e.to_ascii_lowercase())
            .collect()
    } else {
        vec![String::new()]
    };
    for dir in std::env::split_paths(&path) {
        for ext in &exts {
            let candidate = dir.join(format!("{name}{ext}"));
            if is_executable(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

fn managed_candidates() -> Vec<PathBuf> {
    let root = paths::install_dir();
    let mut candidates = vec![];
    if cfg!(windows) {
        candidates.push(root.join("python.exe"));
        candidates.push(root.join("python-home").join("python.exe"));
    } else {
        candidates.push(root.join("python-home").join("bin").join("python3"));
        candidates.push(root.join("python-home").join("bin").join("python"));
        candidates.push(root.join("bin").join("python3"));
    }
    candidates
}

/// Locate the interpreter used for the provider worker / pip commands.
pub fn interpreter() -> anyhow::Result<Interpreter> {
    if let Ok(raw) = std::env::var("G4F_PYTHON") {
        let value = raw.trim();
        if !value.is_empty() {
            let path = paths::expand_user(value);
            let program = if value.contains(std::path::MAIN_SEPARATOR)
                || value.contains('/')
                || value.contains('\\')
            {
                path
            } else {
                find_in_path(value).unwrap_or(path)
            };
            return Ok(Interpreter {
                program,
                prefix_args: vec![],
                home: None,
                managed: false,
            });
        }
    }

    for candidate in managed_candidates() {
        if is_executable(&candidate) {
            let home = candidate
                .parent()
                .and_then(|bin| bin.parent())
                .map(Path::to_path_buf);
            return Ok(Interpreter {
                program: candidate,
                prefix_args: vec![],
                home,
                managed: true,
            });
        }
    }

    let candidates: &[(&str, &[&str])] = if cfg!(windows) {
        &[("python", &[]), ("py", &["-3"]), ("python3", &[])]
    } else {
        &[("python3", &[]), ("python", &[])]
    };
    for (name, prefix) in candidates {
        if let Some(program) = find_in_path(name) {
            return Ok(Interpreter {
                program,
                prefix_args: prefix.iter().map(|s| s.to_string()).collect(),
                home: None,
                managed: false,
            });
        }
    }
    bail!(
        "no Python interpreter found; install Python 3.10+ or set G4F_PYTHON=/path/to/python3"
    );
}

fn apply_env(cmd: &mut Command, interp: &Interpreter, extra_env: &[(String, String)]) {
    cmd.env_remove("PYTHONHOME");
    cmd.env("PYTHONUNBUFFERED", "1");
    cmd.env("PYTHONUTF8", "1");
    cmd.env("PYTHONDONTWRITEBYTECODE", "1");
    if let Some(home) = &interp.home {
        cmd.env("PYTHONHOME", home);
        cmd.env("PYTHONNOUSERSITE", "1");
    }
    for (key, value) in extra_env {
        cmd.env(key, value);
    }
}

/// Run the interpreter, forwarding stdio, and return its exit code.
pub fn run(interp: &Interpreter, args: &[String], extra_env: &[(String, String)]) -> anyhow::Result<i32> {
    let mut cmd = Command::new(&interp.program);
    cmd.args(&interp.prefix_args)
        .args(args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    apply_env(&mut cmd, interp, extra_env);
    let status = cmd
        .status()
        .with_context(|| format!("running {}", interp.display()))?;
    Ok(exit_code(status))
}

/// Run the interpreter and capture stdout (for capability probes).
pub fn capture(interp: &Interpreter, args: &[String], extra_env: &[(String, String)]) -> anyhow::Result<String> {
    let mut cmd = Command::new(&interp.program);
    cmd.args(&interp.prefix_args)
        .args(args)
        .stderr(Stdio::null());
    apply_env(&mut cmd, interp, extra_env);
    let out = cmd
        .output()
        .with_context(|| format!("running {}", interp.display()))?;
    if !out.status.success() {
        bail!("{} exited with {}", interp.display(), out.status);
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub fn capture_json(interp: &Interpreter, args: &[String]) -> anyhow::Result<Value> {
    let text = capture(interp, args, &[])?;
    serde_json::from_str(&text).context("decoding Python JSON output")
}

fn exit_code(status: std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return 128 + signal;
        }
    }
    1
}

pub fn run_python(interp: &Interpreter, args: &[String]) -> anyhow::Result<i32> {
    run(interp, args, &[])
}

pub fn run_pip(interp: &Interpreter, args: &[String]) -> anyhow::Result<i32> {
    let mut full = vec!["-m".to_string(), "pip".to_string()];
    full.extend(args.iter().cloned());
    run(interp, &full, &[])
}

pub fn run_module(interp: &Interpreter, module: &str, args: &[String]) -> anyhow::Result<i32> {
    let mut full = vec!["-m".to_string(), module.to_string()];
    full.extend(args.iter().cloned());
    run(interp, &full, &[])
}

pub fn ensure_pip(interp: &Interpreter) -> anyhow::Result<()> {
    let probe = vec!["-c".to_string(), "import pip".to_string()];
    if run(interp, &probe, &[])?.eq(&0) {
        return Ok(());
    }
    let args = vec!["-m".to_string(), "ensurepip".to_string(), "--upgrade".to_string()];
    let code = run(interp, &args, &[])?;
    if code != 0 {
        bail!("could not bootstrap pip in {}", interp.display());
    }
    Ok(())
}

pub fn g4f_installed(interp: &Interpreter) -> bool {
    let args = vec![
        "-c".to_string(),
        "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('g4f') else 1)"
            .to_string(),
    ];
    matches!(run(interp, &args, &[]), Ok(0))
}

pub fn g4f_version(interp: &Interpreter) -> Option<String> {
    let args = vec![
        "-c".to_string(),
        "import g4f.version as v; print(getattr(v.utils, 'current_version', '') or '')"
            .to_string(),
    ];
    capture(interp, &args, &[])
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

pub fn install_g4f(interp: &Interpreter, wanted_pin: Option<&str>, upgrade: bool) -> anyhow::Result<()> {
    ensure_pip(interp)?;
    let mut args = vec!["install".to_string(), "--no-input".to_string()];
    if upgrade {
        args.push("--upgrade".to_string());
    }
    args.push(pin::spec(wanted_pin));
    let code = run_pip(interp, &args)?;
    if code != 0 {
        bail!("installing {} failed with exit code {code}", pin::spec(wanted_pin));
    }
    pin::mark_installed()?;
    pin::clear_builtin();
    pin::write_pinned(wanted_pin)?;
    Ok(())
}

/// Make sure the requested g4f package is available, installing it when needed.
pub fn ensure_g4f(interp: &Interpreter, wanted_pin: Option<&str>) -> anyhow::Result<()> {
    if pin::needs_install(wanted_pin) || !g4f_installed(interp) {
        println!("g4f: installing {}", pin::spec(wanted_pin));
        return install_g4f(interp, wanted_pin, false);
    }
    Ok(())
}

/// Install/build a bundled Python module from the checkout, if present.
pub fn g4f_package_root() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("G4F_PATH") {
        let path = PathBuf::from(path);
        if path.join("g4f").join("__init__.py").is_file() {
            return Some(path);
        }
    }
    let mut starts = vec![];
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    starts.push(paths::executable_dir());
    for start in starts {
        let mut dir: Option<&Path> = Some(&start);
        while let Some(d) = dir {
            if d.join("g4f").join("__init__.py").is_file() {
                return Some(d.to_path_buf());
            }
            dir = d.parent();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_programs_on_path() {
        // sh is available on every Unix CI runner.
        #[cfg(unix)]
        assert!(find_in_path("sh").is_some());
        assert!(find_in_path("definitely-not-a-real-program-42").is_none());
    }
}
