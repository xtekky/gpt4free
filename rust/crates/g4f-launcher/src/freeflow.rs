//! `g4f freeflow`: run the pi-freeflow proxy without Pi or OMP.
//!
//! pi-freeflow is normally loaded as an extension by Pi. This command installs
//! the same npm package into a private directory and starts its daemon
//! directly, so it works without either host (and without Python).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context};
use serde::Deserialize;

use crate::paths;

pub const PLUGIN: &str = "pi-freeflow";
pub const DEFAULT_PORT: u16 = 28180;
pub const DEFAULT_INSTALL_SPEC: &str = "pi-freeflow@latest";
/// Keep a standalone daemon alive until Ctrl-C (the extension retires after
/// ten idle seconds).
pub const DAEMON_GRACE: &str = "31536000000";

#[derive(Debug)]
struct Options {
    action: Action,
    port: u16,
    port_set: bool,
    force: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum Action {
    Help,
    Install,
    Status,
    Serve,
}

pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let opts = match parse(args) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("freeflow: {err}");
            return Ok(2);
        }
    };
    let code = match opts.action {
        Action::Help => {
            print_help();
            0
        }
        Action::Install => match ensure_package(opts.force) {
            Ok(source) => {
                println!("{PLUGIN} is installed at {}", source.display());
                0
            }
            Err(err) => {
                eprintln!("freeflow: {err}");
                1
            }
        },
        Action::Status => match status(&opts) {
            Ok(code) => code,
            Err(err) => {
                eprintln!("freeflow: {err}");
                1
            }
        },
        Action::Serve => match serve(&opts) {
            Ok(code) => code,
            Err(err) => {
                eprintln!("freeflow: {err}");
                1
            }
        },
    };
    Ok(code)
}

fn parse(args: &[String]) -> anyhow::Result<Options> {
    let mut opts = Options {
        action: Action::Serve,
        port: DEFAULT_PORT,
        port_set: false,
        force: false,
    };
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "help" | "--help" | "-h" => opts.action = Action::Help,
            "serve" | "start" | "run" => opts.action = Action::Serve,
            "install" => opts.action = Action::Install,
            "status" => opts.action = Action::Status,
            "--force" | "-f" => opts.force = true,
            "--port" | "-p" => {
                index += 1;
                let value = args
                    .get(index)
                    .with_context(|| format!("{arg} requires a port"))?;
                opts.port = parse_port(value)?;
                opts.port_set = true;
            }
            other if other.starts_with("--port=") => {
                opts.port = parse_port(&other["--port=".len()..])?;
                opts.port_set = true;
            }
            other if other.starts_with('-') && other != "-" => {
                bail!("unknown option {other:?} (run: g4f freeflow help)");
            }
            other => bail!("unknown command {other:?} (run: g4f freeflow help)"),
        }
        index += 1;
    }
    Ok(opts)
}

fn parse_port(value: &str) -> anyhow::Result<u16> {
    let port = value
        .parse::<u16>()
        .ok()
        .filter(|port| *port > 0)
        .with_context(|| format!("invalid port {value:?} (expected 1-65535)"))?;
    Ok(port)
}

fn print_help() {
    println!("g4f freeflow - run the pi-freeflow proxy without Pi/OMP");
    println!();
    println!("Usage:");
    println!("  g4f freeflow [serve] [--port N]   install (if needed) and run the proxy");
    println!("  g4f freeflow install [--force]    install/update the proxy package only");
    println!("  g4f freeflow status [--port N]    show the package, endpoint and API key");
    println!("  g4f freeflow help                 show this help");
    println!();
    println!("The proxy listens on http://127.0.0.1:{DEFAULT_PORT}/v1 by default.");
    println!("Clients use the bearer token from ~/.pi/agent/token");
    println!("(or PI_FREEFLOW_DATA_DIR/token). Node.js >=22.19 is preferred; Bun >=1.0");
    println!("is used otherwise. npm or Bun installs the package.");
    println!();
    println!("Environment:");
    println!("  PI_FREEFLOW_PORT       proxy port (default {DEFAULT_PORT})");
    println!("  PI_FREEFLOW_DATA_DIR   data directory for token and log");
    println!("  PI_CODING_AGENT_DIR    Pi agent directory (default ~/.pi/agent)");
    println!("  G4F_FREEFLOW_HOME      where g4f keeps the standalone npm install");
}

fn install_root() -> PathBuf {
    std::env::var_os("G4F_FREEFLOW_HOME")
        .map(|value| paths::expand_user(&value.to_string_lossy()))
        .unwrap_or_else(paths::freeflow_dir)
}

fn package_candidates() -> Vec<PathBuf> {
    let mut dirs = vec![install_root().join("node_modules").join(PLUGIN)];
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let home = PathBuf::from(home);
        dirs.push(home.join(".g4f").join("freeflow").join("node_modules").join(PLUGIN));
        dirs.push(home.join(".omp").join("plugins").join("node_modules").join(PLUGIN));
        dirs.push(home.join(".pi").join("agent").join("npm").join("node_modules").join(PLUGIN));
    }
    dirs
}

fn is_package_dir(dir: &Path) -> bool {
    dir.join("src").join("daemon.ts").is_file()
}

fn find_package() -> Option<PathBuf> {
    package_candidates()
        .into_iter()
        .find(|dir| is_package_dir(dir))
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let candidates: Vec<String> = if cfg!(windows) {
        std::env::var("PATHEXT")
            .unwrap_or_else(|_| ".EXE;.CMD;.BAT;.COM".into())
            .split(';')
            .map(|ext| format!("{name}{}", ext.to_ascii_lowercase()))
            .collect()
    } else {
        vec![name.to_string()]
    };
    for dir in std::env::split_paths(&path) {
        for candidate in &candidates {
            let path = dir.join(candidate);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

fn command_output(program: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsRuntime {
    Node,
    Bun,
}

impl JsRuntime {
    fn name(self) -> &'static str {
        match self {
            JsRuntime::Node => "node",
            JsRuntime::Bun => "bun",
        }
    }

    fn args(self, daemon: &Path) -> Vec<String> {
        match self {
            JsRuntime::Bun => vec!["run".into(), daemon.display().to_string()],
            JsRuntime::Node => vec![
                "--experimental-strip-types".into(),
                daemon.display().to_string(),
            ],
        }
    }
}

fn node_supported(version: &str) -> bool {
    let version = version.trim().trim_start_matches('v');
    let mut parts = version.split('.');
    let Some(major) = parts.next().and_then(|p| p.parse::<u32>().ok()) else {
        return false;
    };
    if major > 22 {
        return true;
    }
    let Some(minor) = parts.next().and_then(|p| p.parse::<u32>().ok()) else {
        return false;
    };
    major == 22 && minor >= 19
}

fn bun_supported(version: &str) -> bool {
    let version = version.trim().trim_start_matches('v');
    let mut parts = version.split('.');
    let major = parts.next().and_then(|p| p.parse::<u32>().ok());
    let minor = parts.next().and_then(|p| p.parse::<u32>().ok());
    matches!((major, minor), (Some(major), Some(_)) if major >= 1)
}

fn find_runtime() -> anyhow::Result<(JsRuntime, PathBuf)> {
    let node_error = if let Some(path) = find_in_path("node") {
        let version = command_output(&path, &["--version"]);
        match version {
            Some(version) if node_supported(&version) => {
                return Ok((JsRuntime::Node, path));
            }
            Some(version) => format!("Node.js {version} is too old (requires >=22.19)"),
            None => "cannot run Node.js".to_string(),
        }
    } else {
        "Node.js not found".to_string()
    };

    let bun_error = if let Some(path) = find_in_path("bun") {
        let version = command_output(&path, &["--version"]);
        match version {
            Some(version) if bun_supported(&version) => {
                return Ok((JsRuntime::Bun, path));
            }
            Some(version) => format!("Bun {version} is too old or invalid (requires >=1.0)"),
            None => "cannot run Bun".to_string(),
        }
    } else {
        "Bun not found".to_string()
    };
    bail!(
        "Node.js >=22.19 or Bun >=1.0 is required ({node_error}; {bun_error}); install one or run: sandbox-cli ensure_nodejs"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Installer {
    Npm,
    Bun,
}

fn find_installer() -> anyhow::Result<(Installer, PathBuf)> {
    if let Some(path) = find_in_path("npm") {
        return Ok((Installer::Npm, path));
    }
    if cfg!(windows) {
        if let Some(path) = find_in_path("npm.cmd") {
            return Ok((Installer::Npm, path));
        }
    }
    if let Some(path) = find_in_path("bun") {
        return Ok((Installer::Bun, path));
    }
    bail!("npm or Bun is required to install {PLUGIN}");
}

fn ensure_package(force: bool) -> anyhow::Result<PathBuf> {
    if !force {
        if let Some(source) = find_package() {
            return Ok(source);
        }
    }
    let (installer, program) = find_installer()?;
    let root = install_root();
    std::fs::create_dir_all(&root)
        .with_context(|| format!("creating {}", root.display()))?;
    eprintln!("Installing {DEFAULT_INSTALL_SPEC} into {}", root.display());
    let mut command = match installer {
        Installer::Npm => {
            let mut command = Command::new(program);
            command
                .arg("install")
                .arg("--prefix")
                .arg(&root)
                .arg("--no-audit")
                .arg("--no-fund")
                .arg(DEFAULT_INSTALL_SPEC);
            command
        }
        Installer::Bun => {
            let mut command = Command::new(program);
            command.arg("add").arg(DEFAULT_INSTALL_SPEC).current_dir(&root);
            command
        }
    };
    let status = command
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .context("starting the package installer")?;
    if !status.success() {
        bail!("installing {DEFAULT_INSTALL_SPEC} failed ({status})");
    }
    let source = root.join("node_modules").join(PLUGIN);
    if !is_package_dir(&source) {
        bail!(
            "the installer did not create {}",
            source.display()
        );
    }
    Ok(source)
}

fn data_dir() -> PathBuf {
    for name in ["PI_FREEFLOW_DATA_DIR", "PI_CODING_AGENT_DIR"] {
        if let Ok(dir) = std::env::var(name) {
            let dir = dir.trim();
            if !dir.is_empty() {
                return paths::expand_user(dir);
            }
        }
    }
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".pi")
        .join("agent")
}

fn token_path() -> PathBuf {
    data_dir().join("token")
}

fn read_token() -> String {
    std::fs::read_to_string(token_path())
        .map(|token| token.trim().to_string())
        .unwrap_or_default()
}

fn env_port() -> u16 {
    std::env::var("PI_FREEFLOW_PORT")
        .ok()
        .and_then(|value| parse_port(&value).ok())
        .unwrap_or(DEFAULT_PORT)
}

fn package_version(source: &Path) -> String {
    #[derive(Deserialize)]
    struct Package {
        #[serde(default)]
        version: String,
    }
    std::fs::read_to_string(source.join("package.json"))
        .ok()
        .and_then(|data| serde_json::from_str::<Package>(&data).ok())
        .map(|package| package.version)
        .filter(|version| !version.is_empty())
        .unwrap_or_else(|| "0".to_string())
}

fn copy_tree(source: &Path, destination: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(destination)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let target = destination.join(entry.file_name());
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else if file_type.is_file() {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

fn ensure_undici(source: &Path, destination: &Path) -> anyhow::Result<()> {
    let target = destination.join("node_modules").join("undici");
    if target.is_dir() {
        return Ok(());
    }
    let undici = source
        .parent()
        .context("the package has no parent directory")?
        .join("undici");
    if !undici.is_dir() {
        bail!(
            "undici is missing next to {}; reinstall {PLUGIN}",
            source.display()
        );
    }
    copy_tree(&undici, &target)
}

/// Node refuses to strip TypeScript types below a `node_modules` path, so the
/// daemon always runs from a normal directory.
fn stage_daemon(source: &Path) -> anyhow::Result<(PathBuf, PathBuf)> {
    let destination = install_root().join("daemon");
    let stamp = destination.join(".version");
    let version = package_version(source);
    let current = std::fs::read_to_string(&stamp)
        .map(|value| value.trim().to_string())
        .unwrap_or_default();
    if current == version && is_package_dir(&destination) {
        ensure_undici(source, &destination)?;
        return Ok((destination.clone(), destination.join("src").join("daemon.ts")));
    }
    if destination.exists() {
        std::fs::remove_dir_all(&destination)
            .with_context(|| format!("removing {}", destination.display()))?;
    }
    copy_tree(source, &destination)?;
    ensure_undici(source, &destination)?;
    std::fs::write(&stamp, format!("{version}\n"))?;
    let daemon = destination.join("src").join("daemon.ts");
    Ok((destination, daemon))
}

fn wait_for_token(timeout: Duration) -> String {
    let deadline = Instant::now() + timeout;
    loop {
        let token = read_token();
        if !token.is_empty() || Instant::now() >= deadline {
            return token;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn serve(opts: &Options) -> anyhow::Result<i32> {
    let (runtime, program) = find_runtime()?;
    let source = ensure_package(opts.force)?;
    let (daemon_dir, daemon) = stage_daemon(&source)?;
    let port = if opts.port_set { opts.port } else { env_port() };

    println!(
        "Starting {PLUGIN} on http://127.0.0.1:{port}/v1 (Ctrl-C to stop)"
    );
    let mut command = Command::new(program);
    command
        .args(runtime.args(&daemon))
        .current_dir(&daemon_dir)
        .env("PI_FREEFLOW_PORT", port.to_string())
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    if std::env::var_os("PI_FREEFLOW_DAEMON_GRACE_MS").is_none() {
        command.env("PI_FREEFLOW_DAEMON_GRACE_MS", DAEMON_GRACE);
    }
    let mut child = command
        .spawn()
        .with_context(|| format!("starting {}", runtime.name()))?;
    let token = wait_for_token(Duration::from_secs(3));
    if token.is_empty() {
        println!(
            "API key:  not written yet ({})",
            token_path().display()
        );
    } else {
        println!("API key:  {token}");
    }
    let status = child.wait().context("waiting for the freeflow daemon")?;
    if let Some(code) = status.code() {
        return Ok(code);
    }
    Ok(1)
}

fn status(opts: &Options) -> anyhow::Result<i32> {
    let Some(source) = find_package() else {
        println!("{PLUGIN} is not installed (run: g4f freeflow install)");
        return Ok(1);
    };
    let port = if opts.port_set { opts.port } else { env_port() };
    println!("package:  {}", source.display());
    println!("base URL: http://127.0.0.1:{port}/v1");
    println!("log:      {}", data_dir().join("pi-freeflow.log").display());
    let token = read_token();
    if token.is_empty() {
        println!("API key:  not written yet ({})", token_path().display());
    } else {
        println!("API key:  {token}");
    }
    match probe_health(port, &token) {
        Ok(health) => println!("daemon:   {health}"),
        Err(err) => println!("daemon:   not running ({err})"),
    }
    Ok(0)
}

/// Ask the daemon for its version with a minimal HTTP/1.1 request, so the
/// launcher does not need an asynchronous client for `status`.
fn probe_health(port: u16, token: &str) -> anyhow::Result<String> {
    use std::net::{TcpStream, ToSocketAddrs};
    let address = ("127.0.0.1", port)
        .to_socket_addrs()?
        .next()
        .context("resolving 127.0.0.1")?;
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    let auth = if token.is_empty() {
        String::new()
    } else {
        format!("Authorization: Bearer {token}\r\n")
    };
    write!(
        stream,
        "GET /_health HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Connection: close\r\n\r\n"
    )?;
    let mut response = String::new();
    let _ = stream.read_to_string(&mut response);
    let status_ok = response
        .split_whitespace()
        .nth(1)
        .is_some_and(|code| code == "200");
    if !status_ok {
        let status = response.lines().next().unwrap_or("no response").trim();
        bail!("{status}");
    }
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, body)| body)
        .unwrap_or_default();
    if let Ok(payload) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(version) = payload.get("version").and_then(|v| v.as_str()) {
            if !version.is_empty() {
                return Ok(format!("running v{version}"));
            }
        }
    }
    Ok(body
        .lines()
        .next()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .unwrap_or("running")
        .to_string())
}
