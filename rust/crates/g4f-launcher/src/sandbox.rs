//! `g4f sandbox`: launcher for the g4f sandbox container image.
//!
//! The launcher never embeds the image. It finds Docker, Podman, Kiri or (on
//! Termux) udocker, pulls only the image for the selected mode and creates or
//! reuses the container. The native Termux backend runs the API with the
//! system Python instead of a container.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context};
use sha2::{Digest, Sha256};

use crate::paths;
use crate::python::find_in_path;

pub const VERSION: &str = crate::VERSION;

const DEFAULT_DESKTOP_IMAGE: &str = "hlohaus789/g4f:latest-sandbox-desktop";
const DEFAULT_API_IMAGE: &str = "hlohaus789/g4f:latest-slim";
const LOCAL_DESKTOP_IMAGE: &str = "g4f-sandbox:desktop";
const DEFAULT_DESKTOP_NAME: &str = "g4f-sandbox-desktop";
const DEFAULT_API_NAME: &str = "g4f-sandbox-api";
const DEFAULT_PORT: i64 = 8080;
const DEFAULT_VNC_PORT: i64 = 5900;
const UDOCKER_HINT: &str = "pip install udocker";
const TERMUX_PYTHON_HINT: &str = "pkg install python";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Api,
    Desktop,
}

#[derive(Debug, Clone)]
struct Options {
    action: String,
    mode: Mode,
    engine: String,
    backend: String,
    image: String,
    name: String,
    app: String,
    port: i64,
    vnc_port: i64,
    bind: String,
    data_dir: PathBuf,
    app_dir: Option<PathBuf>,
    api_key: String,
    domain_suffix: String,
    domain_router: bool,
    block_local: bool,
    firewall_strict: bool,
    no_firewall: bool,
    open: bool,
    detach: bool,
    recreate: bool,
    keep: bool,
    always_pull: bool,
    no_pull: bool,
    build_first: bool,
    user_id: i64,
    context: String,
    dockerfile: String,
    image_set: bool,
    forwarded: Vec<String>,
}

fn env_string(name: &str, fallback: &str) -> String {
    match std::env::var(name) {
        Ok(value) if !value.is_empty() => value,
        _ => fallback.to_string(),
    }
}

fn env_int(name: &str, fallback: i64) -> i64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<i64>().ok())
        .unwrap_or(fallback)
}

fn env_bool(name: &str, fallback: bool) -> bool {
    match std::env::var(name).map(|value| value.to_ascii_lowercase()) {
        Ok(value) => match value.as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => fallback,
        },
        Err(_) => fallback,
    }
}

fn default_options() -> Options {
    let home = paths::home();
    let mode = match std::env::var("G4F_SANDBOX_MODE")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "desktop" | "gui" => Mode::Desktop,
        _ => Mode::Api,
    };
    Options {
        action: "up".to_string(),
        mode,
        engine: std::env::var("G4F_SANDBOX_ENGINE").unwrap_or_default(),
        backend: std::env::var("G4F_SANDBOX_BACKEND").unwrap_or_default(),
        port: env_int("PORT", DEFAULT_PORT),
        vnc_port: env_int("VNC_PORT", DEFAULT_VNC_PORT),
        bind: env_string("SANDBOX_BIND_ADDR", "127.0.0.1"),
        data_dir: std::env::var("G4F_SANDBOX_DATA_DIR")
            .ok()
            .filter(|value| !value.is_empty())
            .map(|value| paths::expand_user(&value))
            .unwrap_or_else(|| home.join(".g4f-sandbox")),
        app_dir: std::env::var("G4F_APP_DIR")
            .ok()
            .filter(|value| !value.is_empty())
            .map(|value| paths::expand_user(&value)),
        api_key: std::env::var("G4F_API_KEY").unwrap_or_default(),
        domain_suffix: env_string("G4F_DOMAIN_SUFFIX", "g4f.local"),
        domain_router: env_bool("G4F_DOMAIN_ROUTER", true),
        block_local: env_bool("SANDBOX_BLOCK_LOCAL_NETWORK", true),
        firewall_strict: env_bool("SANDBOX_FIREWALL_STRICT", false),
        no_firewall: env_bool("SANDBOX_NO_FIREWALL", false),
        open: !env_bool("G4F_SANDBOX_NO_OPEN", false),
        detach: true,
        recreate: false,
        keep: false,
        always_pull: false,
        no_pull: false,
        build_first: false,
        user_id: env_int("G4F_USER_ID", 1000),
        context: String::new(),
        dockerfile: String::new(),
        image: String::new(),
        name: String::new(),
        app: String::new(),
        image_set: false,
        forwarded: Vec::new(),
    }
}

fn default_image(mode: Mode) -> String {
    match std::env::var("G4F_SANDBOX_IMAGE") {
        Ok(value) if !value.is_empty() => return value,
        _ => {}
    }
    match mode {
        Mode::Desktop => DEFAULT_DESKTOP_IMAGE.to_string(),
        Mode::Api => DEFAULT_API_IMAGE.to_string(),
    }
}

fn default_name(mode: Mode) -> String {
    match std::env::var("G4F_SANDBOX_NAME") {
        Ok(value) if !value.is_empty() => return value,
        _ => {}
    }
    match mode {
        Mode::Desktop => DEFAULT_DESKTOP_NAME.to_string(),
        Mode::Api => DEFAULT_API_NAME.to_string(),
    }
}

/// `g4f-sandbox` entry point.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let mut opts = match parse_args(args) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("g4f-sandbox: {err}");
            return Ok(2);
        }
    };

    match opts.action.as_str() {
        "help" => {
            print_help();
            return Ok(0);
        }
        "version" => {
            println!("g4f-sandbox {VERSION}");
            return Ok(0);
        }
        _ => {}
    }

    if opts.action == "open" {
        if use_udocker(&opts) {
            let path = udocker_state_path(&opts);
            opts = apply_state(opts, &path);
        } else if use_termux(&opts) {
            let path = termux_state_path(&opts);
            opts = apply_state(opts, &path);
        }
        let url = mode_url(&opts);
        println!("{url}");
        if let Err(err) = open_browser(&url) {
            eprintln!("g4f-sandbox: could not open a browser: {err}");
            eprintln!("g4f-sandbox: open this URL manually: {url}");
            return Ok(1);
        }
        return Ok(0);
    }

    if use_udocker(&opts) {
        if let Err(err) = run_udocker(&opts) {
            eprintln!("g4f-sandbox: {err}");
            return Ok(1);
        }
        return Ok(0);
    }

    if use_termux(&opts) {
        if let Err(err) = run_termux(&opts) {
            eprintln!("g4f-sandbox: {err}");
            return Ok(1);
        }
        return Ok(0);
    }

    let engine = match resolve_engine(&opts) {
        Ok(engine) => engine,
        Err(err) => {
            eprintln!("g4f-sandbox: {err}");
            return Ok(1);
        }
    };

    let result = match opts.action.as_str() {
        "up" => run_up(&engine, &opts),
        "down" => run_down(&engine, &opts),
        "restart" => run_restart(&engine, &opts),
        "status" => run_status(&engine, &opts),
        "logs" => run_logs(&engine, &opts),
        "shell" | "connect" => run_exec(&engine, &opts, &["bash".to_string()]),
        "exec" => run_exec(&engine, &opts, &opts.forwarded),
        "cli" => run_container_cli(&engine, &opts),
        "install" => run_install(&engine, &opts),
        "pull" => ensure_image(&engine, &opts, true),
        "build" => run_build(&engine, &opts),
        other => bail!("unknown command: {other}"),
    };
    if let Err(err) = result {
        eprintln!("g4f-sandbox: {err}");
        return Ok(1);
    }
    Ok(0)
}

/// `g4f sandbox-cli`: run sandbox-cli in the desktop container, starting it on
/// demand.
pub fn run_cli(args: &[String]) -> anyhow::Result<i32> {
    if args.is_empty() || matches!(args[0].as_str(), "help" | "--help" | "-h") {
        print_cli_help();
        return Ok(0);
    }

    let mut opts = default_options();
    opts.mode = Mode::Desktop;
    opts.action = "cli".to_string();
    opts.open = false;
    opts.forwarded = args.to_vec();
    if let Err(err) = finish(&mut opts) {
        eprintln!("g4f-sandbox: {err}");
        return Ok(1);
    }

    if use_udocker(&opts) {
        if let Err(err) = run_udocker(&opts) {
            eprintln!("g4f-sandbox: {err}");
            return Ok(1);
        }
        return Ok(0);
    }

    if use_termux(&opts) {
        eprintln!("g4f-sandbox: sandbox-cli needs the desktop container; the native Termux backend runs the API only");
        return Ok(1);
    }

    let engine = match resolve_engine(&opts) {
        Ok(engine) => engine,
        Err(err) => {
            eprintln!("g4f-sandbox: {err}");
            return Ok(1);
        }
    };

    if !container_exists(&engine, &opts.name) {
        if let Err(err) = run_up(&engine, &opts) {
            eprintln!("g4f-sandbox: {err}");
            return Ok(1);
        }
    } else if !container_running(&engine, &opts.name) {
        if let Err(err) = engine.run_str(&["start", &opts.name]) {
            eprintln!("g4f-sandbox: {err}");
            return Ok(1);
        }
    }

    if let Err(err) = run_container_cli(&engine, &opts) {
        eprintln!("g4f-sandbox: {err}");
        return Ok(1);
    }
    Ok(0)
}

/// Arguments for `g4f start-desktop-sandbox`: always select the desktop image.
pub fn desktop_args(args: &[String]) -> Vec<String> {
    let mut out = vec!["up".to_string()];
    out.extend(args.iter().cloned());
    out.push("--desktop".to_string());
    out
}

fn parse_args(args: &[String]) -> anyhow::Result<Options> {
    let mut opts = default_options();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        if arg == "--" {
            opts.forwarded.extend(args[index + 1..].iter().cloned());
            break;
        }
        if !arg.starts_with('-') {
            let Some(action) = parse_command(arg) else {
                bail!("unknown command {arg:?} (run g4f-sandbox help)");
            };
            opts.action = action.to_string();
            if matches!(action, "exec" | "cli" | "install") {
                let mut rest = &args[index + 1..];
                if rest.first().map(|value| value.as_str()) == Some("--") {
                    rest = &rest[1..];
                }
                opts.forwarded.extend(rest.iter().cloned());
                break;
            }
            index += 1;
            continue;
        }

        let (name, inline) = split_flag(arg);
        let take_value = |index: &mut usize| -> anyhow::Result<String> {
            if let Some(value) = inline.clone() {
                return Ok(value);
            }
            *index += 1;
            args.get(*index)
                .cloned()
                .with_context(|| format!("--{name} requires a value"))
        };

        match name {
            "h" | "help" => opts.action = "help".to_string(),
            "v" | "version" => opts.action = "version".to_string(),
            "d" | "detach" => opts.detach = true,
            "f" | "foreground" => opts.detach = false,
            "b" | "build" => opts.build_first = true,
            "p" | "port" => {
                let value = take_value(&mut index)?;
                opts.port = value
                    .parse::<i64>()
                    .with_context(|| format!("invalid port {value:?}"))?;
            }
            "vnc-port" => {
                let value = take_value(&mut index)?;
                opts.vnc_port = value
                    .parse::<i64>()
                    .with_context(|| format!("invalid VNC port {value:?}"))?;
            }
            "bind" | "bind-address" => opts.bind = take_value(&mut index)?,
            "image" => {
                opts.image = take_value(&mut index)?;
                opts.image_set = true;
            }
            "name" => opts.name = take_value(&mut index)?,
            "app" => {
                let value = take_value(&mut index)?;
                if value.is_empty() {
                    bail!("--app requires a sandbox-cli tool name");
                }
                opts.app = value;
            }
            "data-dir" => opts.data_dir = paths::expand_user(&take_value(&mut index)?),
            "app-dir" => opts.app_dir = Some(paths::expand_user(&take_value(&mut index)?)),
            "api-key" => opts.api_key = take_value(&mut index)?,
            "domain-suffix" => opts.domain_suffix = take_value(&mut index)?,
            "no-domain-router" => opts.domain_router = false,
            "allow-local-network" => opts.block_local = false,
            "no-firewall" => {
                opts.no_firewall = true;
                opts.block_local = false;
            }
            "firewall-strict" => opts.firewall_strict = true,
            "no-open" => opts.open = false,
            "recreate" => opts.recreate = true,
            "keep" => opts.keep = true,
            "pull" => opts.always_pull = true,
            "no-pull" => opts.no_pull = true,
            "desktop" | "gui" => opts.mode = Mode::Desktop,
            "api" | "api-only" | "no-desktop" => opts.mode = Mode::Api,
            "engine" => opts.engine = take_value(&mut index)?,
            "backend" => opts.backend = take_value(&mut index)?,
            "termux" => opts.backend = "termux".to_string(),
            "udocker" => opts.backend = "udocker".to_string(),
            "user-id" | "uid" => {
                let value = take_value(&mut index)?;
                opts.user_id = value
                    .parse::<i64>()
                    .with_context(|| format!("invalid user id {value:?}"))?;
            }
            "context" => opts.context = take_value(&mut index)?,
            "dockerfile" => opts.dockerfile = take_value(&mut index)?,
            _ => bail!("unknown option {arg:?} (run g4f-sandbox help)"),
        }
        index += 1;
    }

    finish(&mut opts)?;
    Ok(opts)
}

fn split_flag(arg: &str) -> (&str, Option<String>) {
    let name = arg.trim_start_matches('-');
    match name.split_once('=') {
        Some((name, value)) => (name, Some(value.to_string())),
        None => (name, None),
    }
}

fn parse_command(arg: &str) -> Option<&'static str> {
    Some(match arg {
        "up" | "start" => "up",
        "down" | "stop" => "down",
        "restart" => "restart",
        "status" => "status",
        "logs" => "logs",
        "shell" | "bash" | "connect" => "shell",
        "exec" => "exec",
        "cli" => "cli",
        "install" => "install",
        "open" => "open",
        "pull" => "pull",
        "build" => "build",
        "version" | "--version" => "version",
        "help" | "--help" => "help",
        _ => return None,
    })
}

fn absolute(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

fn finish(opts: &mut Options) -> anyhow::Result<()> {
    if opts.image.is_empty() {
        opts.image = default_image(opts.mode);
    }
    if opts.build_first && !opts.image_set && opts.mode == Mode::Desktop {
        opts.image = LOCAL_DESKTOP_IMAGE.to_string();
    }
    if opts.name.is_empty() {
        opts.name = default_name(opts.mode);
    }
    if !opts.app.is_empty() {
        if opts.mode != Mode::Desktop {
            bail!("--app requires --desktop");
        }
        if !opts
            .app
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
        {
            bail!("invalid app {:?}: use a sandbox-cli tool name (lowercase letters, numbers and hyphens)", opts.app);
        }
        if opts.app.starts_with('-') {
            bail!("invalid app {:?}: tool name must not start with a hyphen", opts.app);
        }
    }
    if opts.bind.is_empty() {
        bail!("bind address must not be empty");
    }
    if opts.bind.contains(':') {
        bail!("IPv6 bind addresses are not supported; use IPv4 or 0.0.0.0");
    }
    if !(1..=65535).contains(&opts.port) {
        bail!("port must be between 1 and 65535: {}", opts.port);
    }
    if opts.mode == Mode::Desktop {
        if !(1..=65535).contains(&opts.vnc_port) {
            bail!("VNC port must be between 1 and 65535: {}", opts.vnc_port);
        }
        if opts.port == opts.vnc_port {
            bail!(
                "API/noVNC port and VNC port must differ ({})",
                opts.port
            );
        }
    }
    if opts.data_dir.as_os_str().is_empty() {
        bail!("data directory must not be empty");
    }
    opts.data_dir = absolute(&opts.data_dir);
    if let Some(app_dir) = opts.app_dir.clone() {
        let info = std::fs::metadata(&app_dir)
            .with_context(|| format!("app directory: {}", app_dir.display()))?;
        if !info.is_dir() {
            bail!("app directory is not a directory: {}", app_dir.display());
        }
        opts.app_dir = Some(absolute(&app_dir));
    }
    if opts.user_id < 1 {
        bail!("user id must be greater than 0: {}", opts.user_id);
    }
    if opts.domain_suffix.is_empty() {
        bail!("domain suffix must not be empty");
    }
    if !opts.domain_suffix.chars().all(|c| {
        c.is_ascii_alphanumeric() || c == '.' || c == '-'
    }) {
        bail!("invalid domain suffix: {}", opts.domain_suffix);
    }
    if !opts.engine.is_empty()
        && !matches!(opts.engine.as_str(), "docker" | "podman" | "kiri" | "udocker")
    {
        bail!("engine must be docker, podman, kiri or udocker: {}", opts.engine);
    }
    if opts.engine == "udocker"
        && matches!(opts.backend.as_str(), "docker" | "podman" | "container")
    {
        bail!("--engine udocker cannot be combined with --backend {}", opts.backend);
    }
    match opts.backend.as_str() {
        "" | "auto" => opts.backend.clear(),
        "udocker" => {
            if !opts.engine.is_empty() && opts.engine != "udocker" {
                bail!("--backend udocker cannot be combined with --engine {}", opts.engine);
            }
            opts.engine.clear();
        }
        "termux" => {
            if !opts.engine.is_empty() {
                bail!("--termux cannot be combined with --engine {}", opts.engine);
            }
            if opts.mode == Mode::Desktop {
                bail!("the native Termux backend runs the API only; use --backend udocker for desktop mode");
            }
        }
        "docker" | "podman" | "container" => {
            let backend = opts.backend.clone();
            if backend != "container" && opts.engine.is_empty() {
                opts.engine = backend;
            }
            opts.backend.clear();
        }
        other => bail!("backend must be auto, docker, podman, udocker or termux: {other}"),
    }
    if opts.engine == "udocker" {
        if !opts.backend.is_empty() {
            bail!("--engine udocker cannot be combined with --backend {}", opts.backend);
        }
        opts.backend = "udocker".to_string();
        opts.engine.clear();
    }
    if opts.build_first && opts.mode != Mode::Desktop && opts.backend != "termux" {
        bail!("--build is only available in desktop mode; pass --desktop");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Container engine
// ---------------------------------------------------------------------------

struct Engine {
    bin: PathBuf,
}

impl Engine {
    fn base(&self) -> String {
        self.bin
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_else(|| self.bin.display().to_string())
    }

    fn run_str(&self, args: &[&str]) -> anyhow::Result<()> {
        self.run_vec(&args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>())
    }

    fn run_vec(&self, args: &[String]) -> anyhow::Result<()> {
        let mut command = Command::new(&self.bin);
        command
            .args(args)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        let status = command
            .status()
            .with_context(|| format!("running {} {}", self.base(), args.join(" ")))?;
        if !status.success() {
            bail!("{} {}: {status}", self.base(), args.join(" "));
        }
        Ok(())
    }

    fn output_str(&self, args: &[&str]) -> anyhow::Result<String> {
        let output = Command::new(&self.bin)
            .args(args)
            .output()
            .with_context(|| format!("running {} {}", self.base(), args.join(" ")))?;
        if !output.status.success() {
            let message = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let message = if message.is_empty() {
                output.status.to_string()
            } else {
                message
            };
            bail!("{} {}: {message}", self.base(), args.join(" "));
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }

    fn check_ready(&self) -> anyhow::Result<()> {
        if self.output_str(&["info"]).is_ok() {
            return Ok(());
        }
        let base = self.base();
        if matches!(base.as_str(), "podman" | "kiri")
            && (cfg!(target_os = "macos") || cfg!(windows))
        {
            if base == "kiri" {
                if let Ok(bin) = find_kiri_binary() {
                    let _ = run_install_command(&bin, &["start"]);
                }
            } else {
                prepare_podman_machine();
            }
            if self.output_str(&["info"]).is_ok() {
                return Ok(());
            }
        }
        bail!("{base} is installed but its daemon is not reachable; start Docker Desktop, Kiri or the Docker/Podman service")
    }
}

fn find_engine(preferred: &str) -> anyhow::Result<Engine> {
    let candidates: Vec<&str> = if preferred.is_empty() {
        vec!["kiri", "docker", "podman"]
    } else {
        vec![preferred]
    };
    let mut tried = Vec::new();
    for name in candidates {
        let found = match name {
            "podman" => find_podman_binary(),
            "kiri" => find_kiri_binary(),
            _ => find_in_path(name).ok_or_else(|| anyhow::anyhow!("{name} not found")),
        };
        if let Ok(bin) = found {
            return Ok(Engine { bin });
        }
        tried.push(name.to_string());
    }
    bail!(
        "container engine not found ({}); install Kiri (https://github.com/libracoder/kiri), Docker Desktop, or Podman, or pass --engine",
        tried.join(", ")
    )
}

fn resolve_engine(opts: &Options) -> anyhow::Result<Engine> {
    let engine = match find_engine(&opts.engine) {
        Ok(engine) => engine,
        Err(mut err) => {
            let may_install =
                opts.engine.is_empty() || opts.engine == "podman" || opts.engine == "kiri";
            if may_install {
                if install_kiri().is_ok() {
                    if let Ok(engine) = find_engine("kiri") {
                        return engine.check_ready().map(|_| engine);
                    }
                } else if opts.engine != "kiri" {
                    match install_podman() {
                        Ok(()) => {
                            if let Ok(engine) = find_engine("podman") {
                                return engine.check_ready().map(|_| engine);
                            }
                        }
                        Err(podman_err) => {
                            err = anyhow::anyhow!(
                                "{err}; automatic Kiri install failed; automatic Podman install failed: {podman_err}"
                            );
                        }
                    }
                } else {
                    err = anyhow::anyhow!("{err}; automatic Kiri install failed");
                }
            }
            return Err(err);
        }
    };
    engine.check_ready()?;
    Ok(engine)
}

fn container_exists(engine: &Engine, name: &str) -> bool {
    engine
        .output_str(&["inspect", "--format", "{{.Id}}", name])
        .is_ok()
}

fn container_running(engine: &Engine, name: &str) -> bool {
    engine
        .output_str(&["inspect", "--format", "{{.State.Running}}", name])
        .map(|value| value.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn container_image(engine: &Engine, name: &str) -> String {
    engine
        .output_str(&["inspect", "--format", "{{.Config.Image}}", name])
        .unwrap_or_default()
}

fn image_exists(engine: &Engine, image: &str) -> bool {
    engine.output_str(&["image", "inspect", image]).is_ok()
}

fn remove_container(engine: &Engine, name: &str) -> anyhow::Result<()> {
    if !container_exists(engine, name) {
        return Ok(());
    }
    engine.run_str(&["rm", "-f", name])
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

fn run_up(engine: &Engine, opts: &Options) -> anyhow::Result<()> {
    if opts.build_first {
        run_build(engine, opts)?;
    }
    ensure_data_dir(opts)?;
    let args = match opts.mode {
        Mode::Desktop => desktop_run_args(opts),
        Mode::Api => api_run_args(opts),
    };
    up_container(engine, opts, &args)
}

fn up_container(engine: &Engine, opts: &Options, run_args: &[String]) -> anyhow::Result<()> {
    let mut exists = container_exists(engine, &opts.name);
    if exists && opts.recreate {
        remove_container(engine, &opts.name)?;
        exists = false;
    }

    if exists {
        let spec = run_spec(run_args);
        let current_image = container_image(engine, &opts.name);
        let current_spec = engine
            .output_str(&[
                "inspect",
                "--format",
                "{{index .Config.Labels \"g4f.sandbox.spec\"}}",
                &opts.name,
            ])
            .unwrap_or_default();
        let changed_image = !current_image.is_empty() && current_image != opts.image;
        let changed_spec = !current_spec.is_empty() && current_spec != spec;
        if changed_image || changed_spec {
            eprintln!(
                "g4f-sandbox: container settings changed; recreating {}",
                opts.name
            );
            remove_container(engine, &opts.name)?;
            exists = false;
        }
    }

    if !exists {
        ensure_image(engine, opts, false)?;
        let mut args = vec!["run".to_string(), "-d".to_string(), "--name".to_string(), opts.name.clone()];
        args.extend(run_args.iter().cloned());
        engine.run_vec(&args)?;
    } else {
        if opts.always_pull {
            ensure_image(engine, opts, true)?;
        }
        if !container_running(engine, &opts.name) {
            engine.run_str(&["start", &opts.name])?;
        }
    }

    print_banner(opts);
    if opts.open {
        let url = mode_url(opts);
        if let Err(err) = open_browser(&url) {
            eprintln!("g4f-sandbox: could not open a browser: {err}");
            eprintln!("g4f-sandbox: open this URL manually: {url}");
        }
    }
    if !opts.detach {
        engine.run_str(&["logs", "-f", &opts.name])?;
    }
    Ok(())
}

fn ensure_image(engine: &Engine, opts: &Options, force: bool) -> anyhow::Result<()> {
    if opts.no_pull {
        if !image_exists(engine, &opts.image) {
            bail!("image {} is not available locally and --no-pull was set", opts.image);
        }
        return Ok(());
    }
    if !force && image_exists(engine, &opts.image) {
        return Ok(());
    }
    let arch = std::env::consts::ARCH;
    let platform = if matches!(arch, "x86_64" | "aarch64") {
        format!("linux/{arch}")
    } else {
        "the host architecture".to_string()
    };
    eprintln!("Pulling {}", opts.image);
    eprintln!(
        "Multi-arch image; {} downloads only the {platform} layers.",
        engine.base()
    );
    engine
        .run_str(&["pull", &opts.image])
        .with_context(|| format!("pull {}", opts.image))
}

fn run_down(engine: &Engine, opts: &Options) -> anyhow::Result<()> {
    if !container_exists(engine, &opts.name) {
        println!("container {} does not exist", opts.name);
        return Ok(());
    }
    if opts.keep {
        engine.run_str(&["stop", &opts.name])?;
        println!("stopped {}", opts.name);
        return Ok(());
    }
    engine.run_str(&["rm", "-f", &opts.name])?;
    println!("removed {}", opts.name);
    Ok(())
}

fn run_restart(engine: &Engine, opts: &Options) -> anyhow::Result<()> {
    if !container_exists(engine, &opts.name) {
        return run_up(engine, opts);
    }
    let current = container_image(engine, &opts.name);
    if !current.is_empty() && current != opts.image {
        return run_up(engine, opts);
    }
    engine.run_str(&["restart", &opts.name])?;
    print_banner(opts);
    Ok(())
}

fn run_status(engine: &Engine, opts: &Options) -> anyhow::Result<()> {
    if !container_exists(engine, &opts.name) {
        println!("container {} does not exist", opts.name);
        return Ok(());
    }
    let state = engine
        .output_str(&["inspect", "--format", "{{.State.Status}}", &opts.name])
        .unwrap_or_default();
    println!("container: {}", opts.name);
    println!("status:    {state}");
    println!("image:     {}", container_image(engine, &opts.name));
    println!("web:       {}", mode_url(opts));
    if opts.mode == Mode::Desktop {
        println!("vnc:       {}:{}", display_host(&opts.bind), opts.vnc_port);
    }
    Ok(())
}

fn run_logs(engine: &Engine, opts: &Options) -> anyhow::Result<()> {
    if !container_exists(engine, &opts.name) {
        bail!(
            "container {} does not exist; start it first with g4f-sandbox up",
            opts.name
        );
    }
    engine.run_str(&["logs", "-f", &opts.name])
}

fn run_exec(engine: &Engine, opts: &Options, command: &[String]) -> anyhow::Result<()> {
    if command.is_empty() {
        bail!("no command given; usage: g4f-sandbox exec <command> [args...]");
    }
    if !container_exists(engine, &opts.name) {
        bail!(
            "container {} does not exist; start it first with g4f-sandbox up",
            opts.name
        );
    }
    let mut args = vec!["exec".to_string(), "-it".to_string(), opts.name.clone()];
    args.extend(command.iter().cloned());
    engine.run_vec(&args)
}

fn run_container_cli(engine: &Engine, opts: &Options) -> anyhow::Result<()> {
    if opts.mode != Mode::Desktop {
        bail!("sandbox-cli is only available in desktop mode; run: g4f-sandbox --desktop cli <args>");
    }
    let mut command = vec!["sandbox-cli".to_string()];
    command.extend(opts.forwarded.iter().cloned());
    run_exec(engine, opts, &command)
}

fn run_install(engine: &Engine, opts: &Options) -> anyhow::Result<()> {
    if opts.mode != Mode::Desktop {
        bail!("on-demand tools live in the desktop image; run: g4f-sandbox --desktop install <tool>");
    }
    if opts.forwarded.is_empty() {
        bail!("usage: g4f-sandbox --desktop install <tool> (see g4f-sandbox --desktop cli list)");
    }
    let mut command = vec!["sandbox-cli".to_string(), "install".to_string()];
    command.extend(opts.forwarded.iter().cloned());
    run_exec(engine, opts, &command)
}

fn run_build(engine: &Engine, opts: &Options) -> anyhow::Result<()> {
    let context_dir = if opts.context.is_empty() {
        PathBuf::from(".")
    } else {
        paths::expand_user(&opts.context)
    };
    let abs_context = absolute(&context_dir);
    let dockerfile = if opts.dockerfile.is_empty() {
        abs_context
            .join("docker")
            .join("Dockerfile-sandbox-desktop")
    } else {
        paths::expand_user(&opts.dockerfile)
    };
    if !dockerfile.exists() {
        bail!(
            "desktop Dockerfile not found ({}); pass --context <checkout> or --dockerfile <file>",
            dockerfile.display()
        );
    }
    let tag = if opts.image_set {
        opts.image.clone()
    } else {
        LOCAL_DESKTOP_IMAGE.to_string()
    };
    eprintln!("Building {tag} from {}", abs_context.display());
    engine.run_vec(&[
        "build".to_string(),
        "--build-arg".to_string(),
        format!("G4F_USER_ID={}", opts.user_id),
        "-f".to_string(),
        dockerfile.display().to_string(),
        "-t".to_string(),
        tag.clone(),
        abs_context.display().to_string(),
    ])?;
    println!("built {tag}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Run arguments
// ---------------------------------------------------------------------------

fn api_run_args(opts: &Options) -> Vec<String> {
    let mut args = vec![
        "--init".to_string(),
        "--label".to_string(),
        "g4f.sandbox=1".to_string(),
        "--label".to_string(),
        "g4f.sandbox.mode=api".to_string(),
        "-p".to_string(),
        format!("{}:{}:8080", opts.bind, opts.port),
        "-v".to_string(),
        format!(
            "{}:/app/har_and_cookies",
            opts.data_dir.join("har_and_cookies").display()
        ),
        "-v".to_string(),
        format!(
            "{}:/app/generated_media",
            opts.data_dir.join("generated_media").display()
        ),
    ];
    if !opts.api_key.is_empty() {
        args.push("-e".to_string());
        args.push(format!("G4F_API_KEY={}", opts.api_key));
    }
    with_spec_label(args, &opts.image)
}

fn desktop_run_args(opts: &Options) -> Vec<String> {
    let mut args = vec![
        "--hostname".to_string(),
        "sandbox".to_string(),
        "--init".to_string(),
        "--shm-size".to_string(),
        "2gb".to_string(),
        "--label".to_string(),
        "g4f.sandbox=1".to_string(),
        "--label".to_string(),
        "g4f.sandbox.mode=desktop".to_string(),
        "-p".to_string(),
        format!("{}:{}:8080", opts.bind, opts.port),
        "-p".to_string(),
        format!("{}:{}:5900", opts.bind, opts.vnc_port),
        "-v".to_string(),
        format!("{}:/home/pn/.config", opts.data_dir.join("config").display()),
        "-v".to_string(),
        format!("{}:/home/pn/.local", opts.data_dir.join("local").display()),
        "-e".to_string(),
        "XDG_RUNTIME_DIR=/tmp/sandbox-runtime".to_string(),
        "-e".to_string(),
        "SANDBOX_DESKTOP=1".to_string(),
        "-e".to_string(),
        format!(
            "SANDBOX_BLOCK_LOCAL_NETWORK={}",
            bool_int(opts.block_local && !opts.no_firewall)
        ),
        "-e".to_string(),
        format!(
            "SANDBOX_FIREWALL_STRICT={}",
            bool_int(opts.firewall_strict && !opts.no_firewall)
        ),
        "-e".to_string(),
        format!("G4F_DOMAIN_SUFFIX={}", opts.domain_suffix),
        "-e".to_string(),
        format!("G4F_DOMAIN_ROUTER={}", bool_int(opts.domain_router)),
    ];
    if !opts.no_firewall {
        args.push("--cap-add".to_string());
        args.push("NET_ADMIN".to_string());
    }
    if let Some(app_dir) = &opts.app_dir {
        args.push("-v".to_string());
        args.push(format!("{}:/app/gpt4free", app_dir.display()));
    }
    if !opts.app.is_empty() {
        args.push("-e".to_string());
        args.push(format!("G4F_DESKTOP_APP={}", opts.app));
    }
    if !opts.api_key.is_empty() {
        args.push("-e".to_string());
        args.push(format!("G4F_API_KEY={}", opts.api_key));
    }
    with_spec_label(args, &opts.image)
}

fn with_spec_label(mut args: Vec<String>, image: &str) -> Vec<String> {
    let mut spec_input = args.clone();
    spec_input.push(image.to_string());
    let spec = run_spec(&spec_input);
    args.push("--label".to_string());
    args.push(format!("g4f.sandbox.spec={spec}"));
    args.push(image.to_string());
    args
}

fn run_spec(args: &[String]) -> String {
    let mut filtered = Vec::new();
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--label"
            && index + 1 < args.len()
            && args[index + 1].starts_with("g4f.sandbox.spec=")
        {
            index += 2;
            continue;
        }
        if args[index] == "-e"
            && index + 1 < args.len()
            && args[index + 1].starts_with("G4F_API_KEY=")
        {
            index += 2;
            continue;
        }
        filtered.push(args[index].clone());
        index += 1;
    }
    let digest = Sha256::digest(filtered.join("\u{0}").as_bytes());
    hex8(&digest)
}

fn hex8(bytes: &[u8]) -> String {
    bytes[..8].iter().map(|byte| format!("{byte:02x}")).collect()
}

fn ensure_data_dir(opts: &Options) -> anyhow::Result<()> {
    let mut dirs = vec![opts.data_dir.clone()];
    if opts.mode == Mode::Desktop {
        dirs.push(opts.data_dir.join("config"));
        dirs.push(opts.data_dir.join("local"));
    } else {
        dirs.push(opts.data_dir.join("har_and_cookies"));
        dirs.push(opts.data_dir.join("generated_media"));
    }
    for dir in dirs {
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("create data directory {}", dir.display()))?;
    }
    Ok(())
}

fn bool_int(value: bool) -> i32 {
    i32::from(value)
}

fn mode_url(opts: &Options) -> String {
    let host = display_host(&opts.bind);
    match opts.mode {
        Mode::Desktop => format!("http://{host}:{}/desktop/", opts.port),
        Mode::Api => format!("http://{host}:{}/", opts.port),
    }
}

fn display_host(bind: &str) -> String {
    if bind.is_empty() || bind == "0.0.0.0" || bind == "::" {
        return "127.0.0.1".to_string();
    }
    bind.to_string()
}

fn print_banner(opts: &Options) {
    println!();
    match opts.mode {
        Mode::Desktop => {
            println!("g4f sandbox desktop");
            println!("  container: {}", opts.name);
            println!("  image:     {}", opts.image);
            println!("  desktop:   {}", mode_url(opts));
            println!("  api:       http://{}:{}/", display_host(&opts.bind), opts.port);
            println!("  vnc:       {}:{}", display_host(&opts.bind), opts.vnc_port);
            println!("  data:      {}", opts.data_dir.display());
            println!("  tools:     g4f-sandbox --desktop install <tool>  (installed on demand)");
            if opts.block_local && !opts.no_firewall {
                println!("  egress:    private/link-local networks blocked");
            } else {
                println!("  egress:    local networks allowed");
            }
        }
        Mode::Api => {
            println!("g4f sandbox (API only)");
            println!("  container: {}", opts.name);
            println!("  image:     {}", opts.image);
            println!("  api:       {}", mode_url(opts));
            println!("  data:      {}", opts.data_dir.display());
            println!("  desktop:   not downloaded; use --desktop to pull the full image on demand");
        }
    }
    if !opts.api_key.is_empty() {
        println!("  password:  G4F_API_KEY is set (any username works in the browser)");
    }
    println!();
}

// ---------------------------------------------------------------------------
// Browser
// ---------------------------------------------------------------------------

fn open_browser(url: &str) -> anyhow::Result<()> {
    if is_termux() && spawn_detached("termux-open-url", &[url]).is_ok() {
        return Ok(());
    }
    let (program, args) = browser_command(url);
    spawn_detached(program, &args)
}

fn spawn_detached(program: &str, args: &[&str]) -> anyhow::Result<()> {
    Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("starting {program}"))?;
    Ok(())
}

fn browser_command(url: &str) -> (&'static str, Vec<&str>) {
    if cfg!(windows) {
        ("rundll32", vec!["url.dll,FileProtocolHandler", url])
    } else if cfg!(target_os = "macos") {
        ("open", vec![url])
    } else {
        ("xdg-open", vec![url])
    }
}

// ---------------------------------------------------------------------------
// Environment detection and process helpers
// ---------------------------------------------------------------------------

fn is_termux() -> bool {
    if std::env::var("G4F_SANDBOX_TERMUX").as_deref() == Ok("1") {
        return true;
    }
    if std::env::var("TERMUX_VERSION").is_ok_and(|value| !value.is_empty()) {
        return true;
    }
    std::env::var("PREFIX")
        .map(|value| value.contains("com.termux"))
        .unwrap_or(false)
}

fn read_pid(path: &Path) -> Option<i64> {
    let data = std::fs::read_to_string(path).ok()?;
    let pid = data.trim().parse::<i64>().ok()?;
    (pid > 0).then_some(pid)
}

#[derive(Debug, Default, Clone)]
struct RunState {
    pid: i64,
    port: i64,
    bind: String,
    spec: String,
}

fn read_state(path: &Path) -> Option<RunState> {
    let data = std::fs::read_to_string(path).ok()?;
    let mut state = RunState::default();
    for line in data.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key {
            "pid" => state.pid = value.parse().unwrap_or(0),
            "port" => state.port = value.parse().unwrap_or(0),
            "bind" => state.bind = value.to_string(),
            "spec" => state.spec = value.to_string(),
            _ => {}
        }
    }
    (state.pid > 0).then_some(state)
}

fn write_state(path: &Path, pid: i64, opts: &Options, spec: String) -> anyhow::Result<()> {
    let data = format!(
        "pid={pid}\nport={}\nbind={}\nspec={}\n",
        opts.port, opts.bind, spec
    );
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, data)?;
    Ok(())
}

fn apply_state(mut opts: Options, path: &Path) -> Options {
    if let Some(state) = read_state(path) {
        if state.port > 0 {
            opts.port = state.port;
        }
        if !state.bind.is_empty() {
            opts.bind = state.bind;
        }
    }
    opts
}

fn configure_detached(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            command.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    #[cfg(not(unix))]
    {
        let _ = command;
    }
}

fn process_alive(pid: i64) -> bool {
    if pid <= 0 {
        return false;
    }
    #[cfg(unix)]
    {
        unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn terminate_process(pid: i64) -> anyhow::Result<()> {
    signal_process(pid, false)
}

fn force_kill_process(pid: i64) -> anyhow::Result<()> {
    signal_process(pid, true)
}

fn terminate_process_group(pid: i64) -> anyhow::Result<()> {
    signal_group(pid, false)
}

fn force_kill_process_group(pid: i64) -> anyhow::Result<()> {
    signal_group(pid, true)
}

#[cfg(unix)]
fn signal_process(pid: i64, force: bool) -> anyhow::Result<()> {
    let signal = if force { libc::SIGKILL } else { libc::SIGTERM };
    let rc = unsafe { libc::kill(pid as libc::pid_t, signal) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().into())
    }
}

#[cfg(not(unix))]
fn signal_process(_pid: i64, _force: bool) -> anyhow::Result<()> {
    bail!("process signalling is not supported on this platform")
}

#[cfg(unix)]
fn signal_group(pid: i64, force: bool) -> anyhow::Result<()> {
    let signal = if force { libc::SIGKILL } else { libc::SIGTERM };
    let rc = unsafe { libc::kill(-(pid as libc::pid_t), signal) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().into())
    }
}

#[cfg(not(unix))]
fn signal_group(_pid: i64, _force: bool) -> anyhow::Result<()> {
    bail!("process signalling is not supported on this platform")
}

fn wait_for_tcp(address: &str, timeout: Duration) -> anyhow::Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Err(err) = std::net::TcpStream::connect(address) {
            if Instant::now() >= deadline {
                return Err(err).with_context(|| format!("connecting to {address}"));
            }
        } else {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn tail_file(path: &Path, max_lines: usize) -> String {
    let Ok(mut file) = File::open(path) else {
        return String::new();
    };
    const MAX_BYTES: u64 = 128 * 1024;
    if let Ok(info) = file.metadata() {
        if info.len() > MAX_BYTES {
            let _ = file.seek(SeekFrom::Start(info.len() - MAX_BYTES));
        }
    }
    let mut data = Vec::new();
    if file.read_to_end(&mut data).is_err() {
        return String::new();
    }
    let text = String::from_utf8_lossy(&data);
    let lines: Vec<&str> = text.trim_end_matches('\n').split('\n').collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

// ---------------------------------------------------------------------------
// udocker backend
// ---------------------------------------------------------------------------

fn use_udocker(opts: &Options) -> bool {
    if opts.backend == "udocker" {
        return true;
    }
    if !opts.engine.is_empty() || !opts.backend.is_empty() {
        return false;
    }
    is_termux()
}

fn use_termux(opts: &Options) -> bool {
    opts.backend == "termux"
}

fn udocker_auto_install() -> bool {
    !matches!(
        std::env::var("G4F_SANDBOX_INSTALL_UDOCKER")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "no" | "off"
    )
}

fn find_udocker_binary() -> Option<PathBuf> {
    if let Some(path) = find_in_path("udocker") {
        return Some(path);
    }
    let mut candidates = Vec::new();
    if let Ok(prefix) = std::env::var("PREFIX") {
        if !prefix.is_empty() {
            candidates.push(PathBuf::from(prefix).join("bin").join("udocker"));
        }
    }
    let home = paths::home();
    candidates.push(home.join(".local").join("bin").join("udocker"));
    candidates.push(home.join("bin").join("udocker"));
    candidates.into_iter().find(|path| path.is_file())
}

fn udocker_dir() -> String {
    std::env::var("G4F_SANDBOX_UDOCKER_DIR")
        .unwrap_or_default()
        .trim()
        .to_string()
}

fn udocker_tools_dir() -> PathBuf {
    let dir = udocker_dir();
    if !dir.is_empty() {
        return PathBuf::from(dir);
    }
    paths::home().join(".udocker")
}

fn udocker_tools_installed() -> bool {
    let dir = udocker_tools_dir().join("bin");
    std::fs::read_dir(dir)
        .map(|mut entries| entries.any(|entry| entry.map(|e| !e.path().is_dir()).unwrap_or(false)))
        .unwrap_or(false)
}

fn udocker_env(command: &mut Command) {
    if !udocker_dir().is_empty() {
        command.env("UDOCKER_DIR", udocker_dir());
    }
}

fn udocker_output(bin: &Path, args: &[&str]) -> anyhow::Result<String> {
    let mut command = Command::new(bin);
    command.args(args);
    udocker_env(&mut command);
    let output = command
        .output()
        .with_context(|| format!("running udocker {}", args.join(" ")))?;
    if !output.status.success() {
        let message = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let message = if message.is_empty() {
            output.status.to_string()
        } else {
            message
        };
        bail!("udocker {}: {message}", args.join(" "));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn udocker_run(bin: &Path, args: &[String], current_dir: Option<&Path>) -> anyhow::Result<()> {
    let mut command = Command::new(bin);
    command
        .args(args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    udocker_env(&mut command);
    if let Some(dir) = current_dir {
        command.current_dir(dir);
    }
    let status = command
        .status()
        .with_context(|| format!("running udocker {}", args.join(" ")))?;
    if !status.success() {
        bail!("udocker {}: {status}", args.join(" "));
    }
    Ok(())
}

fn ensure_udocker_tools(bin: &Path) -> anyhow::Result<()> {
    if udocker_tools_installed() {
        return Ok(());
    }
    if !udocker_auto_install() {
        bail!("udocker tools are not installed; run: {} install (automatic install is disabled by G4F_SANDBOX_INSTALL_UDOCKER=0)", bin.display());
    }
    eprintln!("Installing udocker tools (first run only) ...");
    udocker_run(bin, &["install".to_string()], None)?;
    if !udocker_tools_installed() {
        bail!(
            "udocker install finished but {}/bin is empty; set G4F_SANDBOX_UDOCKER_DIR to a writable directory",
            udocker_tools_dir().display()
        );
    }
    Ok(())
}

fn ensure_udocker() -> anyhow::Result<PathBuf> {
    let bin = match find_udocker_binary() {
        Some(bin) => bin,
        None => {
            if !udocker_auto_install() {
                bail!("udocker not found; install it with: {UDOCKER_HINT}");
            }
            let py = ensure_termux_python()
                .map_err(|err| anyhow::anyhow!("udocker not found ({err}); install it with: {UDOCKER_HINT}"))?;
            eprintln!("Installing udocker with pip (first run only) ...");
            pip_install(&py, &["udocker"])?;
            find_udocker_binary().with_context(|| {
                format!(
                    "udocker was installed but is not on PATH; add {}/bin or ~/.local/bin to PATH",
                    std::env::var("PREFIX").unwrap_or_default()
                )
            })?
        }
    };
    ensure_udocker_tools(&bin)?;
    Ok(bin)
}

fn udocker_setup_args(opts: &Options) -> anyhow::Result<Vec<String>> {
    let mode = std::env::var("G4F_SANDBOX_UDOCKER_EXECMODE")
        .unwrap_or_default()
        .trim()
        .to_ascii_uppercase();
    match mode.as_str() {
        "" => Ok(Vec::new()),
        "P1" | "P2" | "F1" | "F2" | "F3" | "F4" | "R1" | "R2" | "R3" | "S1" => Ok(vec![
            "setup".to_string(),
            format!("--execmode={mode}"),
            opts.name.clone(),
        ]),
        _ => bail!("invalid G4F_SANDBOX_UDOCKER_EXECMODE {mode:?} (use P1, P2, F1-F4, R1-R3 or S1)"),
    }
}

fn udocker_paths(opts: &Options) -> (PathBuf, PathBuf) {
    (
        opts.data_dir.join("udocker.pid"),
        opts.data_dir.join("udocker.log"),
    )
}

fn udocker_state_path(opts: &Options) -> PathBuf {
    opts.data_dir.join("udocker.state")
}

fn udocker_spec(opts: &Options) -> String {
    let mut input = udocker_run_args(opts, &[]).join("\u{0}");
    input.push('\u{0}');
    input.push_str(&opts.api_key);
    input.push('\u{0}');
    input.push_str(&udocker_dir());
    input.push('\u{0}');
    input.push_str(
        &std::env::var("G4F_SANDBOX_UDOCKER_EXECMODE")
            .unwrap_or_default()
            .trim()
            .to_ascii_uppercase(),
    );
    hex8(&Sha256::digest(input.as_bytes()))
}

fn udocker_platform() -> String {
    match std::env::consts::ARCH {
        "x86_64" => "linux/amd64".to_string(),
        "aarch64" => "linux/arm64".to_string(),
        "arm" => "linux/arm/v7".to_string(),
        _ => String::new(),
    }
}

fn udocker_image_exists(bin: &Path, image: &str) -> bool {
    udocker_output(bin, &["inspect", image]).is_ok()
}

fn udocker_container_exists(bin: &Path, name: &str) -> bool {
    udocker_output(bin, &["inspect", "-p", name]).is_ok()
}

fn udocker_remove_container(bin: &Path, name: &str) -> anyhow::Result<()> {
    if !udocker_container_exists(bin, name) {
        return Ok(());
    }
    udocker_run(bin, &["rm".to_string(), "-f".to_string(), name.to_string()], None)
}

fn udocker_pull(bin: &Path, opts: &Options, force: bool) -> anyhow::Result<()> {
    if !force && udocker_image_exists(bin, &opts.image) {
        return Ok(());
    }
    let mut args = vec!["pull".to_string()];
    let platform = udocker_platform();
    if !platform.is_empty() {
        args.push(format!("--platform={platform}"));
    }
    args.push(opts.image.clone());
    eprintln!("Pulling {} with udocker ({platform})", opts.image);
    udocker_run(bin, &args, None)
        .with_context(|| format!("udocker pull {}", opts.image))
}

fn udocker_ensure_image(bin: &Path, opts: &Options) -> anyhow::Result<()> {
    let exists = udocker_image_exists(bin, &opts.image);
    if opts.no_pull {
        if !exists {
            bail!("image {} is not available locally and --no-pull was set", opts.image);
        }
        return Ok(());
    }
    if exists && !opts.always_pull {
        return Ok(());
    }
    udocker_pull(bin, opts, true)
}

fn udocker_create_container(bin: &Path, opts: &Options) -> anyhow::Result<()> {
    eprintln!("Creating udocker container {} from {}", opts.name, opts.image);
    udocker_output(bin, &["create", &format!("--name={}", opts.name), &opts.image])?;
    Ok(())
}

fn udocker_run_options(opts: &Options) -> Vec<String> {
    let mut args = vec![
        "run".to_string(),
        "--nobanner".to_string(),
        format!("--publish={}:8080", opts.port),
    ];
    if opts.mode == Mode::Desktop {
        args.extend([
            format!("--publish={}:5900", opts.vnc_port),
            format!(
                "--volume={}:/home/pn/.config",
                opts.data_dir.join("config").display()
            ),
            format!(
                "--volume={}:/home/pn/.local",
                opts.data_dir.join("local").display()
            ),
            "--env=XDG_RUNTIME_DIR=/tmp/sandbox-runtime".to_string(),
            "--env=SANDBOX_DESKTOP=1".to_string(),
            format!(
                "--env=SANDBOX_BLOCK_LOCAL_NETWORK={}",
                bool_int(opts.block_local && !opts.no_firewall)
            ),
            format!(
                "--env=SANDBOX_FIREWALL_STRICT={}",
                bool_int(opts.firewall_strict && !opts.no_firewall)
            ),
            format!("--env=G4F_DOMAIN_SUFFIX={}", opts.domain_suffix),
            format!("--env=G4F_DOMAIN_ROUTER={}", bool_int(opts.domain_router)),
        ]);
        if let Some(app_dir) = &opts.app_dir {
            args.push(format!("--volume={}:/app/gpt4free", app_dir.display()));
        }
        if !opts.app.is_empty() {
            args.push(format!("--env=G4F_DESKTOP_APP={}", opts.app));
        }
    } else {
        args.extend([
            format!(
                "--volume={}:/app/har_and_cookies",
                opts.data_dir.join("har_and_cookies").display()
            ),
            format!(
                "--volume={}:/app/generated_media",
                opts.data_dir.join("generated_media").display()
            ),
        ]);
    }
    if !opts.api_key.is_empty() {
        args.push(format!("--env=G4F_API_KEY={}", opts.api_key));
    }
    args
}

fn udocker_run_args(opts: &Options, command: &[String]) -> Vec<String> {
    let mut args = udocker_run_options(opts);
    args.push(opts.name.clone());
    args.extend(command.iter().cloned());
    args
}

fn udocker_exec_args(opts: &Options, command: &[String]) -> Vec<String> {
    let mut args = udocker_run_options(opts);
    args.push("--entrypoint=".to_string());
    args.push(opts.name.clone());
    args.extend(command.iter().cloned());
    args
}

fn run_udocker(opts: &Options) -> anyhow::Result<()> {
    match opts.action.as_str() {
        "up" => udocker_up(opts),
        "down" => udocker_down(opts),
        "restart" => {
            udocker_down(opts)?;
            udocker_up(opts)
        }
        "status" => udocker_status(opts),
        "logs" => udocker_logs(opts),
        "shell" => {
            let shell = std::env::var("SHELL")
                .ok()
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| "bash".to_string());
            udocker_exec(opts, &[shell])
        }
        "exec" => udocker_exec(opts, &opts.forwarded),
        "cli" => udocker_cli(opts),
        "install" => {
            if opts.mode != Mode::Desktop {
                bail!("on-demand tools live in the desktop image; run: g4f-sandbox --desktop install <tool>");
            }
            if opts.forwarded.is_empty() {
                bail!("usage: g4f-sandbox --desktop install <tool> (see g4f-sandbox --desktop cli list)");
            }
            let mut args = vec!["install".to_string()];
            args.extend(opts.forwarded.iter().cloned());
            udocker_cli_with(opts, &args)
        }
        "pull" => {
            let bin = ensure_udocker()?;
            udocker_pull(&bin, opts, true)
        }
        "build" => bail!("udocker cannot build images; build with Docker or Podman and pass --image"),
        other => bail!("{other} is not available in the udocker backend"),
    }
}

fn udocker_up(opts: &Options) -> anyhow::Result<()> {
    if opts.build_first {
        bail!("udocker cannot build images; build with Docker or Podman and pass --image");
    }
    ensure_data_dir(opts)?;
    let bin = ensure_udocker()?;
    let (pid_path, log_path) = udocker_paths(opts);
    let state_path = udocker_state_path(opts);

    if let Some(pid) = read_pid(&pid_path) {
        if process_alive(pid) {
            let state = read_state(&state_path);
            let same = state
                .as_ref()
                .map(|state| state.spec == udocker_spec(opts))
                .unwrap_or(true);
            if same {
                let opts = if state.is_some() {
                    apply_state(opts.clone(), &state_path)
                } else {
                    opts.clone()
                };
                println!("sandbox is already running (pid {pid})");
                print_udocker_banner(&opts);
                if opts.open {
                    let _ = open_browser(&mode_url(&opts));
                }
                return Ok(());
            }
            udocker_down(opts)?;
        }
    }
    let _ = std::fs::remove_file(&pid_path);
    let _ = std::fs::remove_file(&state_path);

    udocker_ensure_image(&bin, opts)?;
    udocker_remove_container(&bin, &opts.name)?;
    udocker_create_container(&bin, opts)?;
    let setup = udocker_setup_args(opts)?;
    if !setup.is_empty() {
        eprintln!(
            "Configuring udocker execution mode {}",
            std::env::var("G4F_SANDBOX_UDOCKER_EXECMODE")
                .unwrap_or_default()
                .to_ascii_uppercase()
        );
        let refs: Vec<&str> = setup.iter().map(String::as_str).collect();
        udocker_output(&bin, &refs)?;
    }

    let args = udocker_run_args(opts, &[]);
    if !opts.detach {
        print_udocker_banner(opts);
        return udocker_run(&bin, &args, Some(&opts.data_dir));
    }

    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .with_context(|| format!("open log {}", log_path.display()))?;
    let mut command = Command::new(&bin);
    command
        .args(&args)
        .current_dir(&opts.data_dir)
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log));
    udocker_env(&mut command);
    configure_detached(&mut command);
    let child = command.spawn().context("start udocker")?;
    let pid = child.id() as i64;
    if let Err(err) = std::fs::write(&pid_path, format!("{pid}\n")) {
        let _ = terminate_process(pid);
        return Err(err).with_context(|| format!("write pid file {}", pid_path.display()));
    }
    if let Err(err) = write_state(&state_path, pid, opts, udocker_spec(opts)) {
        let _ = terminate_process(pid);
        let _ = std::fs::remove_file(&pid_path);
        return Err(err).context("write state file");
    }
    drop(child);

    let address = format!("{}:{}", display_host(&opts.bind), opts.port);
    if let Err(err) = wait_for_tcp(&address, Duration::from_secs(120)) {
        let tail = tail_file(&log_path, 30);
        let _ = terminate_process_group(pid);
        let _ = std::fs::remove_file(&pid_path);
        let _ = std::fs::remove_file(&state_path);
        if !tail.is_empty() {
            bail!("sandbox did not start: {err}\n{tail}");
        }
        bail!("sandbox did not start: {err} (see {})", log_path.display());
    }

    print_udocker_banner(opts);
    if opts.open {
        let url = mode_url(opts);
        if let Err(err) = open_browser(&url) {
            eprintln!("g4f-sandbox: could not open a browser: {err}");
            eprintln!("g4f-sandbox: open this URL manually: {url}");
        }
    }
    Ok(())
}

fn udocker_down(opts: &Options) -> anyhow::Result<()> {
    let bin = find_udocker_binary();
    let (pid_path, _) = udocker_paths(opts);
    let state_path = udocker_state_path(opts);
    let pid = read_pid(&pid_path);
    let running = pid.map(process_alive).unwrap_or(false);
    if let Some(pid) = pid {
        if running {
            if terminate_process_group(pid).is_err() {
                let _ = terminate_process(pid);
            }
            for _ in 0..50 {
                if !process_alive(pid) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            let _ = force_kill_process_group(pid);
            if process_alive(pid) {
                let _ = force_kill_process(pid);
            }
            println!("stopped {} (pid {pid})", opts.name);
        }
    }
    let _ = std::fs::remove_file(&pid_path);
    let _ = std::fs::remove_file(&state_path);

    if opts.keep {
        return Ok(());
    }
    let Some(bin) = bin else {
        if !running {
            println!("sandbox does not exist");
        }
        return Ok(());
    };
    if !udocker_container_exists(&bin, &opts.name) {
        if !running {
            println!("sandbox does not exist");
        }
        return Ok(());
    }
    udocker_remove_container(&bin, &opts.name)?;
    println!("removed {}", opts.name);
    Ok(())
}

fn udocker_status(opts: &Options) -> anyhow::Result<()> {
    let opts = apply_state(opts.clone(), &udocker_state_path(opts));
    println!("backend:   udocker (user-space containers)");
    println!("image:     {}", opts.image);
    println!("data:      {}", opts.data_dir.display());
    match find_udocker_binary() {
        Some(bin) => println!("udocker:   {}", bin.display()),
        None => println!("udocker:   not installed ({UDOCKER_HINT})"),
    }
    println!("tools:     {}", udocker_tools_dir().display());
    let mode = std::env::var("G4F_SANDBOX_UDOCKER_EXECMODE")
        .unwrap_or_default()
        .trim()
        .to_ascii_uppercase();
    if !mode.is_empty() {
        println!("execmode:  {mode}");
    }
    let (pid_path, log_path) = udocker_paths(&opts);
    match read_pid(&pid_path) {
        Some(pid) if process_alive(pid) => {
            println!("sandbox:   running (pid {pid})");
            println!("api:       {}", mode_url(&opts));
            if opts.mode == Mode::Desktop {
                println!("vnc:       {}:{}", display_host(&opts.bind), opts.vnc_port);
            }
        }
        other => {
            if other.is_some() {
                let _ = std::fs::remove_file(&pid_path);
                let _ = std::fs::remove_file(udocker_state_path(&opts));
            }
            println!("sandbox:   not running");
        }
    }
    println!("log:       {}", log_path.display());
    Ok(())
}

fn udocker_logs(opts: &Options) -> anyhow::Result<()> {
    let (_, log_path) = udocker_paths(opts);
    follow_log(&log_path, "start the sandbox first with g4f-sandbox up")
}

fn udocker_exec(opts: &Options, command: &[String]) -> anyhow::Result<()> {
    if command.is_empty() {
        bail!("no command given; usage: g4f-sandbox exec <command> [args...]");
    }
    let bin = ensure_udocker()?;
    if !udocker_container_exists(&bin, &opts.name) {
        bail!(
            "container {} does not exist; start it first with g4f-sandbox up",
            opts.name
        );
    }
    let args = udocker_exec_args(opts, command);
    udocker_run(&bin, &args, Some(&opts.data_dir))
}

fn udocker_ensure_running(opts: &Options) -> anyhow::Result<()> {
    let (pid_path, _) = udocker_paths(opts);
    if read_pid(&pid_path).map(process_alive).unwrap_or(false) {
        return Ok(());
    }
    udocker_up(opts)
}

fn udocker_cli(opts: &Options) -> anyhow::Result<()> {
    if opts.mode != Mode::Desktop {
        bail!("sandbox-cli is only available in desktop mode; run: g4f-sandbox --desktop cli <args>");
    }
    udocker_cli_with(opts, &opts.forwarded)
}

fn udocker_cli_with(opts: &Options, args: &[String]) -> anyhow::Result<()> {
    let mut opts = opts.clone();
    opts.mode = Mode::Desktop;
    udocker_ensure_running(&opts)?;
    let mut command = vec!["sandbox-cli".to_string()];
    command.extend(args.iter().cloned());
    udocker_exec(&opts, &command)
}

fn print_udocker_banner(opts: &Options) {
    println!();
    match opts.mode {
        Mode::Desktop => {
            println!("g4f sandbox desktop (Termux/udocker)");
            println!("  container: {}", opts.name);
            println!("  image:     {}", opts.image);
            println!("  desktop:   {}", mode_url(opts));
            println!("  api:       http://{}:{}/", display_host(&opts.bind), opts.port);
            println!("  vnc:       {}:{}", display_host(&opts.bind), opts.vnc_port);
            println!("  data:      {}", opts.data_dir.display());
            println!("  tools:     g4f-sandbox --desktop install <tool>");
        }
        Mode::Api => {
            println!("g4f sandbox (API only, Termux/udocker)");
            println!("  container: {}", opts.name);
            println!("  image:     {}", opts.image);
            println!("  api:       {}", mode_url(opts));
            println!("  data:      {}", opts.data_dir.display());
        }
    }
    println!("  logs:      g4f-sandbox logs");
    println!("  stop:      g4f-sandbox down");
    if !opts.api_key.is_empty() {
        println!("  password:  G4F_API_KEY is set (any username works in the browser)");
    }
    println!();
}

// ---------------------------------------------------------------------------
// Native Termux backend
// ---------------------------------------------------------------------------

fn termux_paths(opts: &Options) -> (PathBuf, PathBuf) {
    (
        opts.data_dir.join("g4f.pid"),
        opts.data_dir.join("g4f.log"),
    )
}

fn termux_state_path(opts: &Options) -> PathBuf {
    opts.data_dir.join("g4f.state")
}

fn termux_spec(opts: &Options) -> String {
    use hmac::{Hmac, KeyInit, Mac};
    type HmacSha256 = Hmac<sha2::Sha256>;
    let mut mac = HmacSha256::new_from_slice(opts.api_key.as_bytes()).expect("HMAC accepts any key");
    mac.update(termux_server_args(opts).join("\u{0}").as_bytes());
    hex8(&mac.finalize().into_bytes())
}

fn run_termux(opts: &Options) -> anyhow::Result<()> {
    match opts.action.as_str() {
        "up" => termux_up(opts),
        "down" => termux_down(opts),
        "restart" => {
            termux_down(opts)?;
            termux_up(opts)
        }
        "status" => termux_status(opts),
        "logs" => termux_logs(opts),
        "shell" => {
            let shell = std::env::var("SHELL")
                .ok()
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| "sh".to_string());
            termux_exec(opts, &[shell])
        }
        "exec" => termux_exec(opts, &opts.forwarded),
        "install" => {
            if opts.forwarded.is_empty() {
                bail!("usage: g4f-sandbox install <python-package...>");
            }
            let py = ensure_termux_python()?;
            let packages: Vec<&str> = opts.forwarded.iter().map(String::as_str).collect();
            pip_install(&py, &packages)
        }
        "cli" => bail!("sandbox-cli is only available in the Docker desktop image; on Termux use 'g4f-sandbox install <package>' or 'g4f-sandbox exec g4f ...'"),
        "pull" => {
            let py = ensure_termux_python()?;
            ensure_termux_g4f(&py)?;
            println!("Termux runtime ready: {}", py.display());
            Ok(())
        }
        "build" => bail!("building the desktop image requires Docker or Podman, not Termux"),
        other => bail!("{other} is not available in the Termux backend"),
    }
}

fn termux_up(opts: &Options) -> anyhow::Result<()> {
    if opts.mode == Mode::Desktop {
        bail!("the native Termux backend runs the API only; use --backend udocker for desktop mode");
    }
    if opts.build_first {
        bail!("--build needs Docker or Podman; the native Termux backend runs the API only");
    }

    let py = ensure_termux_python()?;
    ensure_termux_g4f(&py)?;
    std::fs::create_dir_all(&opts.data_dir)
        .with_context(|| format!("create data directory {}", opts.data_dir.display()))?;

    let (pid_path, log_path) = termux_paths(opts);
    let state_path = termux_state_path(opts);
    if let Some(pid) = read_pid(&pid_path) {
        if process_alive(pid) {
            let state = read_state(&state_path);
            let same = state
                .as_ref()
                .map(|state| state.spec == termux_spec(opts))
                .unwrap_or(true);
            if same {
                let opts = if state.is_some() {
                    apply_state(opts.clone(), &state_path)
                } else {
                    opts.clone()
                };
                println!("g4f is already running (pid {pid})");
                print_termux_banner(&opts, &py);
                if opts.open {
                    let _ = open_browser(&mode_url(&opts));
                }
                return Ok(());
            }
            termux_down(opts)?;
        }
    }
    let _ = std::fs::remove_file(&pid_path);
    let _ = std::fs::remove_file(&state_path);

    let args = termux_server_args(opts);
    if !opts.detach {
        print_termux_banner(opts, &py);
        return termux_foreground(opts, &py, &args);
    }

    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .with_context(|| format!("open log {}", log_path.display()))?;
    let mut command = Command::new(&py);
    command
        .args(&args)
        .current_dir(&opts.data_dir)
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log));
    termux_env(&mut command, opts);
    configure_detached(&mut command);
    let child = command.spawn().context("start g4f")?;
    let pid = child.id() as i64;
    if let Err(err) = std::fs::write(&pid_path, format!("{pid}\n")) {
        let _ = terminate_process(pid);
        return Err(err).with_context(|| format!("write pid file {}", pid_path.display()));
    }
    if let Err(err) = write_state(&state_path, pid, opts, termux_spec(opts)) {
        let _ = terminate_process(pid);
        let _ = std::fs::remove_file(&pid_path);
        return Err(err).context("write state file");
    }
    drop(child);

    let address = format!("{}:{}", display_host(&opts.bind), opts.port);
    if let Err(err) = wait_for_tcp(&address, Duration::from_secs(60)) {
        let tail = tail_file(&log_path, 30);
        let _ = terminate_process(pid);
        let _ = std::fs::remove_file(&pid_path);
        let _ = std::fs::remove_file(&state_path);
        if !tail.is_empty() {
            bail!("g4f did not start: {err}\n{tail}");
        }
        bail!("g4f did not start: {err} (see {})", log_path.display());
    }

    print_termux_banner(opts, &py);
    if opts.open {
        let url = mode_url(opts);
        if let Err(err) = open_browser(&url) {
            eprintln!("g4f-sandbox: could not open a browser: {err}");
            eprintln!("g4f-sandbox: open this URL manually: {url}");
        }
    }
    Ok(())
}

fn termux_foreground(opts: &Options, py: &Path, args: &[String]) -> anyhow::Result<()> {
    let mut command = Command::new(py);
    command
        .args(args)
        .current_dir(&opts.data_dir)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    termux_env(&mut command, opts);
    let status = command.status().context("running the Termux g4f server")?;
    if !status.success() {
        bail!("g4f exited with {status}");
    }
    Ok(())
}

fn termux_down(opts: &Options) -> anyhow::Result<()> {
    let (pid_path, _) = termux_paths(opts);
    let state_path = termux_state_path(opts);
    let Some(pid) = read_pid(&pid_path) else {
        println!("g4f is not running");
        return Ok(());
    };
    if !process_alive(pid) {
        let _ = std::fs::remove_file(&pid_path);
        let _ = std::fs::remove_file(&state_path);
        println!("g4f is not running (removed stale pid file)");
        return Ok(());
    }
    terminate_process(pid).with_context(|| format!("stop pid {pid}"))?;
    for _ in 0..50 {
        if !process_alive(pid) {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    if process_alive(pid) {
        let _ = force_kill_process(pid);
    }
    let _ = std::fs::remove_file(&pid_path);
    let _ = std::fs::remove_file(&state_path);
    println!("stopped g4f (pid {pid})");
    Ok(())
}

fn termux_status(opts: &Options) -> anyhow::Result<()> {
    let opts = apply_state(opts.clone(), &termux_state_path(opts));
    let py = find_termux_python();
    println!("backend:   termux (native API only)");
    println!("data:      {}", opts.data_dir.display());
    match &py {
        Some(py) => println!("python:    {}", py.display()),
        None => println!("python:    not installed ({TERMUX_PYTHON_HINT})"),
    }
    let (pid_path, log_path) = termux_paths(&opts);
    match read_pid(&pid_path) {
        Some(pid) if process_alive(pid) => {
            println!("g4f:       running (pid {pid})");
            println!("api:       {}", mode_url(&opts));
        }
        other => {
            if other.is_some() {
                let _ = std::fs::remove_file(&pid_path);
                let _ = std::fs::remove_file(termux_state_path(&opts));
            }
            println!("g4f:       not running");
        }
    }
    println!("log:       {}", log_path.display());
    Ok(())
}

fn termux_logs(opts: &Options) -> anyhow::Result<()> {
    let (_, log_path) = termux_paths(opts);
    follow_log(&log_path, "start it first with g4f-sandbox up")
}

fn termux_exec(opts: &Options, command: &[String]) -> anyhow::Result<()> {
    if command.is_empty() {
        bail!("no command given; usage: g4f-sandbox exec <command> [args...]");
    }
    std::fs::create_dir_all(&opts.data_dir)?;
    let mut cmd = Command::new(&command[0]);
    cmd.args(&command[1..])
        .current_dir(&opts.data_dir)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    termux_env(&mut cmd, opts);
    let status = cmd
        .status()
        .with_context(|| format!("running {}", command[0]))?;
    if !status.success() {
        bail!("{} exited with {status}", command[0]);
    }
    Ok(())
}

fn termux_server_args(opts: &Options) -> Vec<String> {
    vec![
        "-m".to_string(),
        "g4f".to_string(),
        "--port".to_string(),
        opts.port.to_string(),
        "--bind".to_string(),
        format!("{}:{}", opts.bind, opts.port),
    ]
}

fn termux_env(command: &mut Command, opts: &Options) {
    command.env("PYTHONUNBUFFERED", "1");
    if !opts.api_key.is_empty() {
        command.env("G4F_API_KEY", &opts.api_key);
    }
}

fn print_termux_banner(opts: &Options, py: &Path) {
    println!();
    println!("g4f sandbox (Termux, API only)");
    println!("  api:     {}", mode_url(opts));
    println!("  python:  {}", py.display());
    println!("  data:    {}", opts.data_dir.display());
    println!("  logs:    g4f-sandbox logs");
    println!("  stop:    g4f-sandbox down");
    if !opts.api_key.is_empty() {
        println!("  password: G4F_API_KEY is set (any username works in the browser)");
    }
    println!();
}

fn find_termux_python() -> Option<PathBuf> {
    ["python", "python3"]
        .iter()
        .find_map(|name| find_in_path(name))
}

fn ensure_termux_python() -> anyhow::Result<PathBuf> {
    if let Some(py) = find_termux_python() {
        return Ok(py);
    }
    let pkg = find_in_path("pkg")
        .with_context(|| format!("Python not found; install it with: {TERMUX_PYTHON_HINT}"))?;
    eprintln!("Installing Python with pkg ...");
    let status = Command::new(pkg)
        .args(["install", "-y", "python"])
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .context("running pkg install python")?;
    if !status.success() {
        bail!("pkg install python failed: {status}");
    }
    find_termux_python()
        .with_context(|| format!("Python not found after pkg install; install it with: {TERMUX_PYTHON_HINT}"))
}

fn ensure_termux_g4f(py: &Path) -> anyhow::Result<()> {
    let check = Command::new(py)
        .args(["-c", "import g4f"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    if check.map(|status| status.success()).unwrap_or(false) {
        return Ok(());
    }
    eprintln!("Installing g4f with pip (first run only) ...");
    pip_install(py, &["g4f[slim]"])
}

fn pip_install(py: &Path, packages: &[&str]) -> anyhow::Result<()> {
    let mut args = vec!["-m".to_string(), "pip".to_string(), "install".to_string(), "--upgrade".to_string()];
    args.extend(packages.iter().map(|value| value.to_string()));
    let run = |args: &[String]| -> anyhow::Result<bool> {
        let status = Command::new(py)
            .args(args)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .with_context(|| format!("running {}", py.display()))?;
        Ok(status.success())
    };
    if run(&args)? {
        return Ok(());
    }

    let bootstrap = [
        "-m".to_string(),
        "ensurepip".to_string(),
        "--upgrade".to_string(),
    ];
    if !run(&bootstrap)? {
        bail!(
            "pip is not available in {}; run: {} -m ensurepip",
            py.display(),
            py.display()
        );
    }
    if !run(&args)? {
        bail!("pip install {} failed", packages.join(" "));
    }
    Ok(())
}

fn follow_log(path: &Path, missing: &str) -> anyhow::Result<()> {
    if !path.exists() {
        bail!("no log yet ({}); {missing}", path.display());
    }
    if let Some(tail) = find_in_path("tail") {
        let status = Command::new(tail)
            .args(["-n", "200", "-f"])
            .arg(path)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .context("running tail")?;
        if !status.success() {
            bail!("tail exited with {status}");
        }
        return Ok(());
    }
    let data = std::fs::read_to_string(path)
        .with_context(|| format!("reading {}", path.display()))?;
    print!("{data}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Engine installation
// ---------------------------------------------------------------------------

struct InstallCommand {
    name: &'static str,
    args: &'static [&'static str],
    root: bool,
}

fn podman_install_commands() -> &'static [InstallCommand] {
    if cfg!(target_os = "linux") {
        &[
            InstallCommand { name: "apt-get", args: &["update"], root: true },
            InstallCommand { name: "apt-get", args: &["install", "-y", "podman"], root: true },
            InstallCommand { name: "dnf", args: &["install", "-y", "podman"], root: true },
            InstallCommand { name: "yum", args: &["install", "-y", "podman"], root: true },
            InstallCommand { name: "pacman", args: &["-S", "--noconfirm", "podman"], root: true },
            InstallCommand { name: "zypper", args: &["--non-interactive", "install", "podman"], root: true },
            InstallCommand { name: "apk", args: &["add", "--no-cache", "podman"], root: true },
        ]
    } else if cfg!(target_os = "macos") {
        &[InstallCommand { name: "brew", args: &["install", "podman"], root: false }]
    } else if cfg!(windows) {
        &[
            InstallCommand { name: "winget", args: &["install", "--id", "RedHat.Podman", "-e", "--accept-source-agreements", "--accept-package-agreements"], root: false },
            InstallCommand { name: "choco", args: &["install", "podman-cli", "-y"], root: true },
            InstallCommand { name: "scoop", args: &["install", "podman"], root: false },
        ]
    } else {
        &[]
    }
}

fn podman_auto_install() -> bool {
    !matches!(
        std::env::var("G4F_SANDBOX_INSTALL_PODMAN")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "no" | "off"
    )
}

fn is_root() -> bool {
    #[cfg(unix)]
    {
        unsafe { libc::geteuid() == 0 }
    }
    #[cfg(not(unix))]
    {
        false
    }
}

fn run_install_command(program: &Path, args: &[&str]) -> anyhow::Result<()> {
    let status = Command::new(program)
        .args(args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .with_context(|| format!("running {}", program.display()))?;
    if !status.success() {
        bail!("{} exited with {status}", program.display());
    }
    Ok(())
}

fn install_podman() -> anyhow::Result<()> {
    if !podman_auto_install() {
        bail!("automatic Podman install is disabled (G4F_SANDBOX_INSTALL_PODMAN=0)");
    }
    let commands = podman_install_commands();
    if commands.is_empty() {
        bail!("no supported package manager for {}", std::env::consts::OS);
    }
    let mut tried = Vec::new();
    let mut last_err: Option<anyhow::Error> = None;
    for command in commands {
        let Some(program) = find_in_path(command.name) else {
            continue;
        };
        let mut name = program.clone();
        let mut args: Vec<&str> = command.args.to_vec();
        let mut sudo_args: Vec<&str>;
        if command.root && !is_root() {
            if let Some(sudo) = find_in_path("sudo") {
                sudo_args = vec![command.name];
                sudo_args.extend(command.args.iter().copied());
                args = sudo_args;
                name = sudo;
            }
        }
        eprintln!(
            "g4f-sandbox: no container engine found; installing Podman with {}",
            command.name
        );
        match run_install_command(&name, &args) {
            Ok(()) => {
                if find_podman_binary().is_ok() {
                    if cfg!(target_os = "macos") || cfg!(windows) {
                        prepare_podman_machine();
                    }
                    return Ok(());
                }
                last_err = Some(anyhow::anyhow!(
                    "{} finished but podman is not on PATH",
                    command.name
                ));
                tried.push(command.name);
            }
            Err(err) => {
                last_err = Some(anyhow::anyhow!(
                    "{} {}: {err}",
                    command.name,
                    command.args.join(" ")
                ));
                tried.push(command.name);
            }
        }
    }
    match last_err {
        Some(err) => bail!("{err} (tried {})", tried.join(", ")),
        None => bail!("no supported package manager found (tried {})", tried.join(", ")),
    }
}

fn find_podman_binary() -> anyhow::Result<PathBuf> {
    if let Some(path) = find_in_path("podman") {
        return Ok(path);
    }
    podman_fallback_paths()
        .into_iter()
        .find(|path| path.is_file())
        .with_context(|| "podman not found")
}

fn podman_fallback_paths() -> Vec<PathBuf> {
    if cfg!(windows) {
        let mut out = Vec::new();
        for key in ["ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"] {
            if let Ok(dir) = std::env::var(key) {
                if dir.is_empty() {
                    continue;
                }
                out.push(PathBuf::from(&dir).join("RedHat").join("Podman").join("podman.exe"));
                out.push(PathBuf::from(&dir).join("Programs").join("Podman").join("podman.exe"));
            }
        }
        out
    } else if cfg!(target_os = "macos") {
        vec![
            PathBuf::from("/opt/homebrew/bin/podman"),
            PathBuf::from("/usr/local/bin/podman"),
        ]
    } else {
        Vec::new()
    }
}

fn prepare_podman_machine() {
    let Ok(bin) = find_podman_binary() else {
        return;
    };
    let _ = run_install_command(&bin, &["machine", "init"]);
    let _ = run_install_command(&bin, &["machine", "start"]);
}

fn kiri_install_commands() -> &'static [InstallCommand] {
    if cfg!(target_os = "macos") {
        &[InstallCommand {
            name: "brew",
            args: &["install", "--cask", "libracoder/kiri/kiri"],
            root: false,
        }]
    } else if cfg!(windows) {
        &[
            InstallCommand { name: "winget", args: &["install", "--id", "LibraCoder.Kiri", "-e", "--accept-source-agreements", "--accept-package-agreements"], root: false },
            InstallCommand { name: "choco", args: &["install", "kiri", "-y"], root: true },
            InstallCommand { name: "scoop", args: &["install", "kiri"], root: false },
        ]
    } else {
        &[]
    }
}

fn kiri_auto_install() -> bool {
    !matches!(
        std::env::var("G4F_SANDBOX_INSTALL_KIRI")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "no" | "off"
    )
}

fn find_kiri_binary() -> anyhow::Result<PathBuf> {
    if let Some(path) = find_in_path("kiri") {
        return Ok(path);
    }
    kiri_fallback_paths()
        .into_iter()
        .find(|path| path.is_file())
        .with_context(|| "kiri not found")
}

fn kiri_fallback_paths() -> Vec<PathBuf> {
    if cfg!(target_os = "macos") {
        vec![
            PathBuf::from("/Applications/Kiri.app/Contents/MacOS/Kiri"),
            PathBuf::from("/opt/homebrew/bin/kiri"),
            PathBuf::from("/usr/local/bin/kiri"),
        ]
    } else if cfg!(windows) {
        let mut out = Vec::new();
        for key in ["ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"] {
            if let Ok(dir) = std::env::var(key) {
                if dir.is_empty() {
                    continue;
                }
                out.push(PathBuf::from(&dir).join("Kiri").join("kiri.exe"));
                out.push(PathBuf::from(&dir).join("Programs").join("Kiri").join("kiri.exe"));
            }
        }
        out
    } else {
        Vec::new()
    }
}

fn install_kiri() -> anyhow::Result<()> {
    if !kiri_auto_install() {
        bail!("automatic Kiri install is disabled (G4F_SANDBOX_INSTALL_KIRI=0)");
    }

    let mut tried = Vec::new();
    let mut last_err: Option<anyhow::Error> = None;
    for command in kiri_install_commands() {
        let Some(program) = find_in_path(command.name) else {
            continue;
        };
        let mut name = program;
        let mut args: Vec<&str> = command.args.to_vec();
        let mut sudo_args: Vec<&str>;
        if command.root && !is_root() {
            if let Some(sudo) = find_in_path("sudo") {
                sudo_args = vec![command.name];
                sudo_args.extend(command.args.iter().copied());
                args = sudo_args;
                name = sudo;
            }
        }
        eprintln!(
            "g4f-sandbox: using Kiri (default engine); installing with {}",
            command.name
        );
        match run_install_command(&name, &args) {
            Ok(()) => {
                if find_kiri_binary().is_ok() {
                    return Ok(());
                }
                last_err = Some(anyhow::anyhow!(
                    "{} finished but kiri is not on PATH",
                    command.name
                ));
                tried.push(command.name);
            }
            Err(err) => {
                last_err = Some(anyhow::anyhow!(
                    "{} {}: {err}",
                    command.name,
                    command.args.join(" ")
                ));
                tried.push(command.name);
            }
        }
    }

    if cfg!(target_os = "linux") {
        match install_kiri_from_release() {
            Ok(()) if find_kiri_binary().is_ok() => return Ok(()),
            Ok(()) => {}
            Err(err) => last_err = Some(err),
        }
    }

    match last_err {
        Some(err) => bail!(
            "{err}; install Kiri manually from https://runkiri.com/releases/ or pass --engine"
        ),
        None => bail!(
            "no supported package manager found for Kiri (tried {})",
            tried.join(", ")
        ),
    }
}

fn install_kiri_from_release() -> anyhow::Result<()> {
    let (deb_arch, rpm_arch) = match std::env::consts::ARCH {
        "x86_64" => ("amd64", "x86_64"),
        "aarch64" => ("arm64", "aarch64"),
        arch => bail!("no Kiri package for {arch}"),
    };

    let response = reqwest::blocking::Client::new()
        .get("https://api.github.com/repos/libracoder/kiri/releases/latest")
        .header("User-Agent", "g4f-launcher")
        .send()
        .context("fetch latest Kiri release")?;
    if !response.status().is_success() {
        bail!("fetch latest Kiri release: HTTP {}", response.status());
    }
    let release: serde_json::Value = response.json().context("parse latest Kiri release")?;
    let tag = release
        .get("tag_name")
        .and_then(|value| value.as_str())
        .unwrap_or("")
        .trim_start_matches('v')
        .to_string();
    if tag.is_empty() {
        bail!("latest Kiri release has no version tag");
    }

    let root = std::env::temp_dir().join(format!("g4f-sandbox-kiri-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let result = (|| -> anyhow::Result<()> {
        if find_in_path("dpkg").is_some() {
            let package = root.join("kiri.deb");
            let url = format!("https://github.com/libracoder/kiri/releases/download/{tag}/kiri-lite_{tag}_{deb_arch}.deb");
            download_file(&url, &package)?;
            return install_deb(&package);
        }
        if find_in_path("rpm").is_some() || find_in_path("dnf").is_some() {
            let package = root.join("kiri.rpm");
            let url = format!("https://github.com/libracoder/kiri/releases/download/{tag}/kiri-{tag}-1.{rpm_arch}.rpm");
            download_file(&url, &package)?;
            return install_rpm(&package);
        }
        bail!("no dpkg/rpm/dnf found to install the Kiri package")
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}

fn download_file(url: &str, destination: &Path) -> anyhow::Result<()> {
    let response = reqwest::blocking::Client::new()
        .get(url)
        .header("User-Agent", "g4f-launcher")
        .send()
        .with_context(|| format!("download {url}"))?;
    if !response.status().is_success() {
        bail!("download {url}: HTTP {}", response.status());
    }
    let mut file = File::create(destination)?;
    std::io::copy(&mut response.bytes()?.as_ref(), &mut file)?;
    Ok(())
}

fn install_deb(package: &Path) -> anyhow::Result<()> {
    let package_path = package.display().to_string();
    eprintln!("g4f-sandbox: installing Kiri package {}", package.display());
    if !is_root() {
        let sudo = find_in_path("sudo")
            .context("installing the package needs root; re-run with sudo")?;
        return run_install_command(&sudo, &["dpkg", "-i", &package_path]);
    }
    let dpkg = find_in_path("dpkg").context("dpkg not found")?;
    run_install_command(&dpkg, &["-i", &package_path])
}

fn install_rpm(package: &Path) -> anyhow::Result<()> {
    let package_path = package.display().to_string();
    if let Some(dnf) = find_in_path("dnf") {
        eprintln!("g4f-sandbox: installing Kiri package {}", package.display());
        if !is_root() {
            let sudo = find_in_path("sudo").context("installing the package needs root; re-run with sudo")?;
            return run_install_command(&sudo, &["dnf", "localinstall", "-y", &package_path]);
        }
        return run_install_command(&dnf, &["localinstall", "-y", &package_path]);
    }
    let rpm = find_in_path("rpm").context("rpm not found")?;
    eprintln!("g4f-sandbox: installing Kiri package {}", package.display());
    if !is_root() {
        let sudo = find_in_path("sudo").context("installing the package needs root; re-run with sudo")?;
        return run_install_command(&sudo, &["rpm", "-i", &package_path]);
    }
    run_install_command(&rpm, &["-i", &package_path])
}

// ---------------------------------------------------------------------------
// Help
// ---------------------------------------------------------------------------

fn print_cli_help() {
    println!("g4f sandbox-cli - run sandbox-cli in the g4f desktop container");
    println!();
    println!("The desktop container is started on demand (without opening a browser) and");
    println!("sandbox-cli runs inside it.");
    println!();
    println!("Usage:");
    println!("  g4f sandbox-cli <args...>");
    println!();
    println!("Common commands:");
    println!("  list                  list the tools the desktop menu knows about");
    println!("  install <tool>        install a menu tool");
    println!("  <tool>                install <tool> if missing, then run it");
    println!("  settings              model, API key, HOME, provider and proxy");
    println!("  reset                 clear the saved settings");
    println!("  package               show, update or pin the g4f package");
    println!("  urls                  print the public URLs served by the g4f API");
    println!("  hosts                 print the /etc/hosts entries for the app domains");
    println!("  harness               pick a coding agent and a model from the g4f API");
    println!("  polli-sandbox         create/connect/manage hosted Polli sandboxes");
    println!();
    println!("Examples:");
    println!("  g4f sandbox-cli list");
    println!("  g4f sandbox-cli install chrome");
    println!("  g4f sandbox-cli settings --show");
}

fn print_help() {
    println!("g4f-sandbox {VERSION} - launcher for the g4f sandbox image (g4f sandbox)");
    println!();
    println!("The launcher is under 1 MB compressed. It never embeds the image: Docker,");
    println!("Podman or udocker pulls only the image for the selected mode and the host");
    println!("architecture (about 400 MB for API-only, 675 MB for the desktop).");
    println!();
    println!("On Termux/Android it detects the environment and uses udocker, the user-space");
    println!("container runner, so the same sandbox images work without root. udocker is");
    println!("installed with pip on first use. The older native Termux Python backend is");
    println!("still available with --backend termux (API only).");
    println!();
    println!("Usage:");
    println!("  g4f-sandbox [COMMAND] [OPTIONS]");
    println!();
    println!("Commands:");
    println!("  up, start       Start the sandbox (default)");
    println!("  down, stop      Stop and remove the container (--keep only stops it)");
    println!("  restart         Restart the container");
    println!("  status          Show the container status");
    println!("  logs            Follow the container logs");
    println!("  shell, connect  Open a bash shell in the running container");
    println!("  exec <cmd...>   Run a command in the container");
    println!("  cli <args...>   Run sandbox-cli in a desktop container");
    println!("  install <x...>  Desktop: install a menu tool; native Termux: pip install a package");
    println!("  open            Open the web UI in a browser");
    println!("  pull            Pull the image for the selected mode");
    println!("  build           Build the desktop image from a source checkout");
    println!("  version         Print the launcher version");
    println!("  help            Show this help");
    println!();
    println!("Modes:");
    println!("  --api-only      Small API-only image (default; no desktop stack)");
    println!("  --desktop       Full Xfce + TigerVNC desktop image, pulled only when used");
    println!("  --app TOOL      Desktop: start a sandbox-cli tool instead of the live wallpaper");
    println!("  --image IMAGE   Override the image for the selected mode");
    println!();
    println!("Options:");
    println!("  -p, --port PORT        API + noVNC port (default {DEFAULT_PORT})");
    println!("      --vnc-port PORT    Direct VNC port in desktop mode (default {DEFAULT_VNC_PORT})");
    println!("      --bind ADDR        Host address to publish on (default 127.0.0.1)");
    println!("      --data-dir DIR     Persistent data directory (default ~/.g4f-sandbox)");
    println!("      --app-dir DIR      Mount DIR at /app/gpt4free (desktop mode)");
    println!("      --api-key KEY      Require KEY as the browser/API password");
    println!("      --domain-suffix S  App hostname suffix (default g4f.local)");
    println!("      --no-domain-router Disable <app>.<suffix> routing");
    println!("      --allow-local-network  Let the sandbox reach private networks");
    println!("      --no-firewall      Do not add NET_ADMIN or install the egress filter");
    println!("      --firewall-strict  Fail startup when the egress filter cannot load");
    println!("      --no-open          Do not launch a browser after start");
    println!("  -d, --detach           Run in the background (default)");
    println!("  -f, --foreground       Follow logs after start");
    println!("      --recreate         Recreate an existing container");
    println!("      --keep             With down/stop, stop without removing");
    println!("      --pull             Pull the image even when it exists locally");
    println!("      --no-pull          Never pull; fail when the image is missing");
    println!("      --engine NAME      kiri, docker, podman or udocker (default: autodetect, prefers kiri)");
    println!("                         (when no container engine is installed, Kiri is installed");
    println!("                          automatically as the default; Podman is used as fallback;");
    println!("                          opt out of Kiri with G4F_SANDBOX_INSTALL_KIRI=0 and of");
    println!("                          Podman with G4F_SANDBOX_INSTALL_PODMAN=0)");
    println!("      --backend NAME     auto, docker, podman, udocker or termux (default: auto)");
    println!("      --udocker          Force the udocker backend (user-space containers)");
    println!("      --termux           Force the native Termux Python backend (API only)");
    println!("  -b, --build            Build the desktop image before starting");
    println!("      --user-id UID      Sandbox user id for a build (default 1000)");
    println!("      --context DIR      Source checkout for build (default .)");
    println!("      --dockerfile FILE  Dockerfile for build");
    println!();
    println!("Environment:");
    println!("  G4F_SANDBOX_MODE=api|desktop   G4F_SANDBOX_IMAGE   G4F_SANDBOX_NAME");
    println!("  G4F_SANDBOX_DATA_DIR           G4F_SANDBOX_ENGINE  G4F_SANDBOX_NO_OPEN");
    println!("  G4F_SANDBOX_BACKEND=auto|docker|podman|udocker|termux  G4F_SANDBOX_TERMUX=1");
    println!("  G4F_SANDBOX_INSTALL_PODMAN=0 disables the automatic Podman install");
    println!("  G4F_SANDBOX_INSTALL_UDOCKER=0 disables the automatic udocker (pip+tools) install");
    println!("  G4F_SANDBOX_UDOCKER_DIR=/path     udocker root (default ~/.udocker)");
    println!("  G4F_SANDBOX_UDOCKER_EXECMODE=P1   udocker mode (P1, P2, F1-F4, R1-R3, S1)");
    println!("  PORT VNC_PORT SANDBOX_BIND_ADDR G4F_API_KEY G4F_APP_DIR G4F_DOMAIN_SUFFIX");
    println!("  G4F_DOMAIN_ROUTER SANDBOX_BLOCK_LOCAL_NETWORK SANDBOX_FIREWALL_STRICT");
    println!();
    println!("Examples:");
    println!("  g4f-sandbox                      # small API-only sandbox");
    println!("  g4f-sandbox --desktop            # pull + start the full desktop on demand");
    println!("  g4f-sandbox --desktop install chrome");
    println!("  g4f-sandbox --desktop cli list");
    println!("  g4f-sandbox logs");
    println!();
    println!("  # Termux: udocker is installed on demand, no root required");
    println!("  g4f-sandbox                 # auto-detects Termux and uses udocker");
    println!("  g4f-sandbox --desktop       # full desktop image under udocker");
    println!("  g4f-sandbox --backend termux  # legacy native API backend");
    println!("  g4f-sandbox down");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_ignores_api_key_and_existing_spec_label() {
        let a = vec![
            "--label".to_string(),
            "g4f.sandbox.spec=deadbeef".to_string(),
            "-e".to_string(),
            "G4F_API_KEY=one".to_string(),
            "-p".to_string(),
            "127.0.0.1:8080:8080".to_string(),
        ];
        let b = vec![
            "-e".to_string(),
            "G4F_API_KEY=two".to_string(),
            "-p".to_string(),
            "127.0.0.1:8080:8080".to_string(),
        ];
        assert_eq!(run_spec(&a), run_spec(&b));
    }

    #[test]
    fn parses_port_flags() {
        let opts = parse_args(&["--desktop".into(), "-p".into(), "9090".into()]).unwrap();
        assert_eq!(opts.mode, Mode::Desktop);
        assert_eq!(opts.port, 9090);
    }
}
