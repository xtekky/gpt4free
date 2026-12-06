//! `g4f polli-sandbox`: create and set up a hosted Polli (E2B) sandbox.
//!
//! The launcher installs the Pollinations CLI and the OpenSSH client on this
//! machine, creates a hosted sandbox, and installs the launcher plus
//! `sandbox-cli` inside it. With `--desktop` it also installs and starts the
//! Xfce/TigerVNC/noVNC desktop.
//!
//! The sandbox scripts are read from the checkout (`g4f-go/polli/assets/` or
//! `bin/`) because they are generated build artifacts, not tracked sources.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use anyhow::{bail, Context};
use flate2::write::GzEncoder;
use flate2::Compression;

use crate::paths;
use crate::python::find_in_path;
use crate::VERSION;

const POLLI_PACKAGE: &str = "@pollinations/cli";
const INSTALL_SCRIPT_URL: &str =
    "https://raw.githubusercontent.com/xtekky/gpt4free/main/bin/install.sh";

mod embedded_assets {
    include!(concat!(env!("OUT_DIR"), "/polli_assets.rs"));
}

const ASSET_NAMES: &[&str] = &[
    "sandbox-cli",
    "polli-sandbox-bootstrap.sh",
    "install-desktop.sh",
    "patch-xfce-menu.py",
    "sandbox-discover",
    "sandbox-docs",
    "start-browser",
];

#[derive(Debug, Clone, Default)]
struct SetupOptions {
    desktop: bool,
    version: String,
    force_local: bool,
    force_remote: bool,
}

impl SetupOptions {
    fn desktop_flag(&self) -> &'static str {
        if self.desktop {
            " --desktop"
        } else {
            ""
        }
    }
}

#[derive(Debug, Clone)]
struct CreateOptions {
    setup: SetupOptions,
    template: String,
    timeout: i64,
    connect: bool,
    no_setup: bool,
}

impl Default for CreateOptions {
    fn default() -> Self {
        Self {
            setup: SetupOptions::default(),
            template: "pollinations".to_string(),
            timeout: 600,
            connect: false,
            no_setup: false,
        }
    }
}

/// `g4f polli-sandbox` entry point.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let Some(first) = args.first() else {
        return Ok(create(&[]));
    };
    match first.as_str() {
        "help" | "--help" | "-h" => {
            print_help();
            Ok(0)
        }
        "install" => {
            if let Err(err) = ensure_polli().and_then(|_| ensure_ssh()) {
                eprintln!("polli-sandbox: {err}");
                return Ok(1);
            }
            println!("Polli and the OpenSSH client are installed and ready.");
            Ok(0)
        }
        "create" | "up" | "new" => Ok(create(&args[1..])),
        "install-menu" | "setup" => Ok(install_menu(&args[1..])),
        other if other.starts_with('-') => Ok(create(args)),
        _ => Ok(passthrough(args)),
    }
}

fn parse_create(args: &[String]) -> anyhow::Result<CreateOptions> {
    let mut opts = CreateOptions::default();
    let mut positional = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--desktop" | "-d" => opts.setup.desktop = true,
            "--no-desktop" => opts.setup.desktop = false,
            "--connect" => opts.connect = true,
            "--no-connect" => opts.connect = false,
            "--no-setup" => opts.no_setup = true,
            "--local" => opts.setup.force_local = true,
            "--remote" => opts.setup.force_remote = true,
            "--template" | "--image" => {
                index += 1;
                opts.template = args
                    .get(index)
                    .with_context(|| format!("{arg} requires a value"))?
                    .clone();
            }
            "--timeout" => {
                index += 1;
                let value = args.get(index).context("--timeout requires a value")?;
                opts.timeout = parse_timeout(value)?;
            }
            "--g4f-go-version" | "--version" => {
                index += 1;
                opts.setup.version = args
                    .get(index)
                    .with_context(|| format!("{arg} requires a value"))?
                    .clone();
            }
            other if other.starts_with('-') => {
                bail!("unknown option {other:?} (run: g4f polli-sandbox help)");
            }
            other => positional.push(other.to_string()),
        }
        index += 1;
    }
    if let Some(template) = positional.first() {
        opts.template = template.clone();
    }
    if let Some(timeout) = positional.get(1) {
        opts.timeout = parse_timeout(timeout)?;
    }
    if positional.len() > 2 {
        bail!("too many arguments for polli-sandbox create");
    }
    if opts.template.trim().is_empty() {
        bail!("template must not be empty");
    }
    if opts.setup.force_local && opts.setup.force_remote {
        bail!("--local and --remote cannot be combined");
    }
    Ok(opts)
}

fn parse_timeout(value: &str) -> anyhow::Result<i64> {
    let timeout = value
        .trim()
        .parse::<i64>()
        .with_context(|| format!("timeout must be a whole number of seconds: {value}"))?;
    if timeout < 0 {
        bail!("timeout must be a whole number of seconds: {value}");
    }
    Ok(timeout)
}

fn create(args: &[String]) -> i32 {
    let opts = match parse_create(args) {
        Ok(opts) => opts,
        Err(err) => {
            eprintln!("polli-sandbox: {err}");
            return 2;
        }
    };
    if let Err(err) = ensure_polli().and_then(|_| ensure_ssh()) {
        eprintln!("polli-sandbox: {err}");
        return 1;
    }
    let bin = match find_polli() {
        Some(bin) => bin,
        None => {
            eprintln!("polli-sandbox: the polli command was not found");
            return 1;
        }
    };

    let _ = run_command(&bin, &["sandbox", "ssh-config"]);

    eprintln!(
        "polli-sandbox: creating a Polli sandbox ({} (timeout {}s)",
        opts.template, opts.timeout
    );
    let id = match create_sandbox(&bin, &opts) {
        Ok(id) => id,
        Err(err) => {
            eprintln!("polli-sandbox: {err}");
            return 1;
        }
    };
    let _ = run_command(&bin, &["sandbox", "ssh-config"]);

    if !opts.no_setup {
        if let Err(err) = setup_sandbox(&id, &opts.setup) {
            eprintln!("polli-sandbox: {err}");
            eprintln!(
                "The sandbox {id} still exists; retry with:\n  g4f polli-sandbox install-menu {id}{}",
                opts.setup.desktop_flag()
            );
            return 1;
        }
    }
    print_ready(&id, opts.setup.desktop);
    if opts.connect {
        return run_interactive("ssh", &[&ssh_target(&id)]);
    }
    0
}

fn install_menu(args: &[String]) -> i32 {
    let mut setup = SetupOptions::default();
    let mut id = String::new();
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--desktop" | "-d" => setup.desktop = true,
            "--no-desktop" => setup.desktop = false,
            "--local" => setup.force_local = true,
            "--remote" => setup.force_remote = true,
            "--g4f-go-version" | "--version" => {
                index += 1;
                match args.get(index) {
                    Some(value) => setup.version = value.clone(),
                    None => {
                        eprintln!("polli-sandbox: --g4f-go-version requires a value");
                        return 2;
                    }
                }
            }
            other if other.starts_with('-') => {
                eprintln!("polli-sandbox: unknown option {other:?}");
                return 2;
            }
            other => {
                if !id.is_empty() {
                    eprintln!(
                        "polli-sandbox: usage: g4f polli-sandbox install-menu <id> [--desktop]"
                    );
                    return 2;
                }
                id = other.to_string();
            }
        }
        index += 1;
    }
    if id.is_empty() {
        eprintln!("polli-sandbox: usage: g4f polli-sandbox install-menu <id> [--desktop]");
        return 2;
    }
    if let Err(err) = ensure_polli().and_then(|_| ensure_ssh()) {
        eprintln!("polli-sandbox: {err}");
        return 1;
    }
    if let Some(bin) = find_polli() {
        let _ = run_command(&bin, &["sandbox", "ssh-config"]);
    }
    if let Err(err) = setup_sandbox(&id, &setup) {
        eprintln!("polli-sandbox: {err}");
        return 1;
    }
    print_ready(&id, setup.desktop);
    0
}

fn passthrough(args: &[String]) -> i32 {
    if let Err(err) = ensure_polli().and_then(|_| ensure_ssh()) {
        eprintln!("polli-sandbox: {err}");
        return 1;
    }
    let Some(bin) = find_polli() else {
        eprintln!("polli-sandbox: the polli command was not found");
        return 1;
    };
    let mut full = vec!["sandbox".to_string()];
    full.extend(args.iter().cloned());
    let refs: Vec<&str> = full.iter().map(String::as_str).collect();
    run_interactive(&bin.display().to_string(), &refs)
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.chars().all(|c| {
            c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-'
        })
}

fn ssh_target(id: &str) -> String {
    format!("{id}.polli")
}

fn run_command(bin: &Path, args: &[&str]) -> anyhow::Result<()> {
    let status = Command::new(bin)
        .args(args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .with_context(|| format!("running {}", bin.display()))?;
    if !status.success() {
        bail!("{} {}: {status}", bin.display(), args.join(" "));
    }
    Ok(())
}

fn run_interactive(bin: &str, args: &[&str]) -> i32 {
    match Command::new(bin)
        .args(args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
    {
        Ok(status) => status.code().unwrap_or(1),
        Err(err) => {
            eprintln!("g4f: {err}");
            1
        }
    }
}

fn tee_reader<R: Read>(
    mut reader: R,
    to_stderr: bool,
    captured: Arc<Mutex<Vec<u8>>>,
) {
    let mut buffer = [0u8; 4096];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(size) => {
                let chunk = &buffer[..size];
                if to_stderr {
                    let _ = std::io::stderr().write_all(chunk);
                    let _ = std::io::stderr().flush();
                } else {
                    let _ = std::io::stdout().write_all(chunk);
                    let _ = std::io::stdout().flush();
                }
                if let Ok(mut captured) = captured.lock() {
                    captured.extend_from_slice(chunk);
                }
            }
            Err(_) => break,
        }
    }
}

fn create_sandbox(bin: &Path, opts: &CreateOptions) -> anyhow::Result<String> {
    let mut child = Command::new(bin)
        .args([
            "sandbox",
            "create",
            "--timeout",
            &opts.timeout.to_string(),
            &opts.template,
        ])
        .stdin(Stdio::inherit())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("running {} sandbox create", bin.display()))?;
    // Echo output live, so login prompts and progress stay visible.
    let captured = Arc::new(Mutex::new(Vec::new()));
    let stdout = child.stdout.take().context("capture polli stdout")?;
    let stderr = child.stderr.take().context("capture polli stderr")?;
    let out_capture = Arc::clone(&captured);
    let out_thread = std::thread::spawn(move || tee_reader(stdout, false, out_capture));
    let err_capture = Arc::clone(&captured);
    let err_thread = std::thread::spawn(move || tee_reader(stderr, true, err_capture));
    let status = child.wait().context("waiting for polli sandbox create")?;
    let _ = out_thread.join();
    let _ = err_thread.join();
    if !status.success() {
        bail!("polli sandbox create failed: {status}");
    }
    let data = captured.lock().map(|data| data.clone()).unwrap_or_default();
    let text = String::from_utf8_lossy(&data);
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("Sandbox ") {
            if let Some(id) = rest.strip_suffix(" created") {
                let id = id.trim();
                if valid_id(id) {
                    return Ok(id.to_string());
                }
            }
        }
    }
    bail!("the sandbox was created but its id was not found in polli's output; run: polli sandbox list")
}

fn print_ready(id: &str, desktop: bool) {
    println!();
    println!("Polli sandbox {id} is ready.");
    println!("  g4f-go and sandbox-cli are installed in /usr/local/bin.");
    println!(
        "  connect:  polli sandbox connect {id}   (or: ssh {})",
        ssh_target(id)
    );
    if desktop {
        println!("  desktop:  http://127.0.0.1:8080/desktop/ after:");
        println!("            ssh -L 8080:127.0.0.1:8080 {}", ssh_target(id));
        println!("  vnc:      127.0.0.1:5900 after:");
        println!("            ssh -L 5900:127.0.0.1:5900 {}", ssh_target(id));
    } else {
        println!("  shell:    ssh {}", ssh_target(id));
        println!("  setup:    g4f polli-sandbox install-menu {id} --desktop");
    }
    println!();
}

// ---------------------------------------------------------------------------
// Remote setup over ssh
// ---------------------------------------------------------------------------

fn ssh_run(id: &str, command: &str) -> anyhow::Result<()> {
    let status = Command::new("ssh")
        .arg(ssh_target(id))
        .arg(command)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .with_context(|| format!("ssh {}", ssh_target(id)))?;
    if !status.success() {
        bail!("ssh {}: {status}", ssh_target(id));
    }
    Ok(())
}

fn ssh_output(id: &str, command: &str) -> anyhow::Result<String> {
    let output = Command::new("ssh")
        .arg(ssh_target(id))
        .arg(command)
        .output()
        .with_context(|| format!("ssh {}", ssh_target(id)))?;
    if !output.status.success() {
        let message = String::from_utf8_lossy(&output.stderr).trim().to_string();
        bail!("ssh {}: {message}", ssh_target(id));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn remote_arch(id: &str) -> String {
    match ssh_output(id, "uname -m") {
        Ok(value) => match value.to_ascii_lowercase().as_str() {
            "x86_64" | "amd64" => "amd64".to_string(),
            "aarch64" | "arm64" => "arm64".to_string(),
            _ => String::new(),
        },
        Err(_) => String::new(),
    }
}

fn host_arch() -> &'static str {
    match std::env::consts::ARCH {
        "x86_64" => "amd64",
        "aarch64" => "arm64",
        other => other,
    }
}

fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

fn setup_sandbox(id: &str, opts: &SetupOptions) -> anyhow::Result<()> {
    if !valid_id(id) {
        bail!("invalid sandbox id {id:?}");
    }
    eprintln!("polli-sandbox: preparing {}.polli", id);
    ssh_run(id, "sudo -n true").with_context(|| {
        format!(
            "{} does not allow passwordless sudo over ssh; run the setup inside it manually",
            ssh_target(id)
        )
    })?;

    let base = "sudo -n env DEBIAN_FRONTEND=noninteractive apt-get update -qq || true; \
                sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
                --no-install-recommends ca-certificates curl tar unzip python3";
    ssh_run(id, base)
        .with_context(|| format!("could not install base packages in {id}"))?;

    let arch = remote_arch(id);
    let mut use_local = !opts.force_remote
        && cfg!(target_os = "linux")
        && arch == host_arch();
    if opts.force_local {
        if !cfg!(target_os = "linux") || (!arch.is_empty() && arch != host_arch()) {
            bail!(
                "--local needs a Linux {} g4f build; this host is {}/{}",
                arch,
                std::env::consts::OS,
                std::env::consts::ARCH
            );
        }
        use_local = true;
    }

    let binary = if use_local {
        let exe = std::env::current_exe().context("locate the running g4f binary")?;
        Some(
            std::fs::read(&exe)
                .with_context(|| format!("read {}", exe.display()))?,
        )
    } else {
        None
    };

    upload_assets(id, binary.as_deref())?;

    if !use_local {
        eprintln!("polli-sandbox: installing g4f-go in {}.polli", id);
        let mut args = vec!["--prefix".to_string(), "/usr/local/bin".to_string()];
        if !opts.version.is_empty() {
            args.push("--version".to_string());
            args.push(opts.version.clone());
        }
        let quoted: Vec<String> = args.iter().map(|arg| shell_quote(arg)).collect();
        let command = format!(
            "curl -fsSL {} | sudo -n bash -s -- {}",
            shell_quote(INSTALL_SCRIPT_URL),
            quoted.join(" ")
        );
        ssh_run(id, &command)
            .with_context(|| format!("could not install g4f-go in {id}"))?;
    }

    if opts.desktop {
        eprintln!("polli-sandbox: installing the desktop in {}.polli", id);
        ssh_run(
            id,
            "sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
             --no-install-recommends novnc websockify",
        )
        .with_context(|| format!("could not install noVNC in {id}"))?;
        ssh_run(id, "sudo -n /usr/local/bin/polli-sandbox-bootstrap.sh --desktop")
            .with_context(|| format!("the desktop bootstrap failed in {id}"))?;
    }

    ssh_run(
        id,
        "test -x /usr/local/bin/g4f-go && test -x /usr/local/bin/sandbox-cli",
    )
    .with_context(|| format!("g4f-go or sandbox-cli is missing after setup in {id}"))?;
    Ok(())
}

fn upload_assets(id: &str, binary: Option<&[u8]>) -> anyhow::Result<()> {
    let assets = if std::env::var_os("G4F_POLLI_ASSETS").is_some() {
        Some(find_assets_dir()?)
    } else {
        find_assets_dir().ok()
    };

    let mut archive = Vec::new();
    {
        let encoder = GzEncoder::new(&mut archive, Compression::default());
        let mut builder = tar::Builder::new(encoder);
        for name in ASSET_NAMES {
            let data = asset_bytes(name, assets.as_deref())?;
            append_asset(&mut builder, &format!("usr/local/bin/{name}"), &data)?;
        }
        if let Some(binary) = binary {
            append_asset(&mut builder, "usr/local/bin/g4f-go", binary)?;
        }
        let encoder = builder.into_inner().context("finish tar archive")?;
        encoder.finish().context("finish gzip archive")?;
    }

    let mut child = Command::new("ssh")
        .arg(ssh_target(id))
        .arg("sudo -n tar -C / -xzf -")
        .stdin(Stdio::piped())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .with_context(|| format!("ssh {}", ssh_target(id)))?;
    {
        let mut stdin = child.stdin.take().context("open ssh stdin")?;
        stdin.write_all(&archive).context("upload sandbox assets")?;
    }
    let status = child.wait().context("wait for ssh upload")?;
    if !status.success() {
        bail!("could not copy the sandbox assets into {id}: {status}");
    }
    Ok(())
}

fn append_asset<W: Write>(
    builder: &mut tar::Builder<W>,
    name: &str,
    data: &[u8],
) -> anyhow::Result<()> {
    let mut header = tar::Header::new_gnu();
    header.set_path(name)?;
    header.set_size(data.len() as u64);
    header.set_mode(0o755);
    header.set_uid(0);
    header.set_gid(0);
    header.set_mtime(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|value| value.as_secs())
            .unwrap_or(0),
    );
    header.set_cksum();
    builder.append(&header, data)?;
    Ok(())
}

fn asset_bytes(name: &str, dir: Option<&Path>) -> anyhow::Result<Vec<u8>> {
    if let Some(dir) = dir {
        let path = dir.join(name);
        return std::fs::read(&path)
            .with_context(|| format!("read asset {}", path.display()));
    }
    if let Some((_, data)) = embedded_assets::ASSETS.iter().find(|(asset, _)| *asset == name) {
        return Ok(data.to_vec());
    }
    bail!(
        "sandbox asset {name} is missing; set G4F_POLLI_ASSETS to g4f-go/polli/assets"
    )
}

fn find_assets_dir() -> anyhow::Result<PathBuf> {
    if let Some(dir) = std::env::var_os("G4F_POLLI_ASSETS") {
        let dir = PathBuf::from(dir);
        if dir.is_dir() {
            return Ok(dir);
        }
        bail!(
            "G4F_POLLI_ASSETS does not point to a directory: {}",
            dir.display()
        );
    }

    let mut starts = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    starts.push(paths::executable_dir());
    for start in starts {
        let mut dir: Option<&Path> = Some(&start);
        while let Some(current) = dir {
            for candidate in [
                current.join("g4f-go").join("polli").join("assets"),
                current.join("bin"),
            ] {
                if candidate.is_dir()
                    && ASSET_NAMES
                        .iter()
                        .all(|name| candidate.join(name).is_file())
                {
                    return Ok(candidate);
                }
            }
            dir = current.parent();
        }
    }
    bail!(
        "sandbox assets not found; run this from the gpt4free checkout or set G4F_POLLI_ASSETS to g4f-go/polli/assets"
    );
}

// ---------------------------------------------------------------------------
// Host tool installation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct InstallCommand {
    name: &'static str,
    args: &'static [&'static str],
    root: bool,
    optional: bool,
}

fn node_install_groups() -> Vec<Vec<InstallCommand>> {
    if cfg!(target_os = "linux") {
        vec![
            vec![
                InstallCommand {
                    name: "apt-get",
                    args: &["update"],
                    root: true,
                    optional: true,
                },
                InstallCommand {
                    name: "apt-get",
                    args: &["install", "-y", "nodejs", "npm"],
                    root: true,
                    optional: false,
                },
            ],
            vec![InstallCommand {
                name: "dnf",
                args: &["install", "-y", "nodejs", "npm"],
                root: true,
                optional: false,
            }],
            vec![InstallCommand {
                name: "yum",
                args: &["install", "-y", "nodejs", "npm"],
                root: true,
                optional: false,
            }],
            vec![InstallCommand {
                name: "pacman",
                args: &["-S", "--noconfirm", "nodejs", "npm"],
                root: true,
                optional: false,
            }],
            vec![InstallCommand {
                name: "zypper",
                args: &["--non-interactive", "install", "nodejs", "npm"],
                root: true,
                optional: false,
            }],
            vec![InstallCommand {
                name: "apk",
                args: &["add", "--no-cache", "nodejs", "npm"],
                root: true,
                optional: false,
            }],
        ]
    } else if cfg!(target_os = "macos") {
        vec![vec![InstallCommand {
            name: "brew",
            args: &["install", "node"],
            root: false,
            optional: false,
        }]]
    } else if cfg!(windows) {
        vec![
            vec![InstallCommand {
                name: "winget",
                args: &[
                    "install",
                    "--id",
                    "OpenJS.NodeJS.LTS",
                    "-e",
                    "--accept-source-agreements",
                    "--accept-package-agreements",
                ],
                root: false,
                optional: false,
            }],
            vec![InstallCommand {
                name: "choco",
                args: &["install", "nodejs-lts", "-y"],
                root: true,
                optional: false,
            }],
            vec![InstallCommand {
                name: "scoop",
                args: &["install", "nodejs"],
                root: false,
                optional: false,
            }],
        ]
    } else {
        Vec::new()
    }
}

fn ssh_install_groups() -> Vec<Vec<InstallCommand>> {
    if cfg!(target_os = "linux") {
        vec![
            vec![
                InstallCommand {
                    name: "apt-get",
                    args: &["update"],
                    root: true,
                    optional: true,
                },
                InstallCommand {
                    name: "apt-get",
                    args: &["install", "-y", "openssh-client"],
                    root: true,
                    optional: false,
                },
            ],
            vec![InstallCommand {
                name: "dnf",
                args: &["install", "-y", "openssh-clients"],
                root: true,
                optional: false,
            }],
            vec![InstallCommand {
                name: "yum",
                args: &["install", "-y", "openssh-clients"],
                root: true,
                optional: false,
            }],
            vec![InstallCommand {
                name: "pacman",
                args: &["-S", "--noconfirm", "openssh"],
                root: true,
                optional: false,
            }],
            vec![InstallCommand {
                name: "zypper",
                args: &["--non-interactive", "install", "openssh"],
                root: true,
                optional: false,
            }],
            vec![InstallCommand {
                name: "apk",
                args: &["add", "--no-cache", "openssh-client"],
                root: true,
                optional: false,
            }],
        ]
    } else if cfg!(target_os = "macos") {
        vec![vec![InstallCommand {
            name: "brew",
            args: &["install", "openssh"],
            root: false,
            optional: false,
        }]]
    } else if cfg!(windows) {
        vec![
            vec![InstallCommand {
                name: "winget",
                args: &[
                    "install",
                    "--id",
                    "Microsoft.OpenSSH.Beta",
                    "-e",
                    "--accept-source-agreements",
                    "--accept-package-agreements",
                ],
                root: false,
                optional: false,
            }],
            vec![InstallCommand {
                name: "choco",
                args: &["install", "openssh", "-y"],
                root: true,
                optional: false,
            }],
        ]
    } else {
        Vec::new()
    }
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

fn run_install_group(label: &str, group: &[InstallCommand]) -> anyhow::Result<()> {
    let Some(first) = group.first() else {
        bail!("empty install group");
    };
    if find_in_path(first.name).is_none() {
        bail!("{} not found", first.name);
    }
    for step in group {
        let mut program = match find_in_path(step.name) {
            Some(program) => program,
            None => continue,
        };
        let mut args: Vec<String> = step.args.iter().map(|value| value.to_string()).collect();
        if step.root && !is_root() {
            if let Some(sudo) = find_in_path("sudo") {
                let mut with_sudo = vec![step.name.to_string()];
                with_sudo.extend(args);
                args = with_sudo;
                program = sudo;
            }
        }
        eprintln!("polli-sandbox: {label} with {}", step.name);
        let status = Command::new(&program)
            .args(&args)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .with_context(|| format!("running {}", program.display()))?;
        if !status.success() {
            if step.optional {
                continue;
            }
            bail!("{} {}: {status}", program.display(), args.join(" "));
        }
    }
    Ok(())
}

fn run_first_group(label: &str, groups: &[Vec<InstallCommand>]) -> anyhow::Result<()> {
    if groups.is_empty() {
        bail!("no supported package manager for {}", std::env::consts::OS);
    }
    let mut last_err = None;
    for group in groups {
        let Some(first) = group.first() else {
            continue;
        };
        if find_in_path(first.name).is_none() {
            continue;
        }
        match run_install_group(label, group) {
            Ok(()) => return Ok(()),
            Err(err) => last_err = Some(err),
        }
    }
    match last_err {
        Some(err) => Err(err),
        None => bail!(
            "no supported package manager found for {}",
            std::env::consts::OS
        ),
    }
}

fn extra_node_paths() -> Vec<PathBuf> {
    if cfg!(windows) {
        let mut out = Vec::new();
        for key in ["ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"] {
            if let Ok(dir) = std::env::var(key) {
                if dir.is_empty() {
                    continue;
                }
                out.push(PathBuf::from(&dir).join("nodejs"));
                out.push(PathBuf::from(&dir).join("Programs").join("nodejs"));
            }
        }
        out
    } else if cfg!(target_os = "macos") {
        vec![
            PathBuf::from("/opt/homebrew/bin"),
            PathBuf::from("/usr/local/bin"),
        ]
    } else {
        vec![PathBuf::from("/usr/local/bin"), PathBuf::from("/usr/bin")]
    }
}

fn extra_polli_paths() -> Vec<PathBuf> {
    let mut out = extra_node_paths();
    let home = paths::home();
    out.push(home.join(".local").join("bin"));
    out.push(home.join(".npm-global").join("bin"));
    if cfg!(windows) {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.is_empty() {
                out.push(PathBuf::from(appdata).join("npm"));
            }
        }
    }
    out
}

fn npm_global_bin() -> Option<PathBuf> {
    let output = Command::new("npm")
        .args(["prefix", "-g"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let prefix = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if prefix.is_empty() {
        return None;
    }
    if cfg!(windows) {
        Some(PathBuf::from(prefix))
    } else {
        Some(PathBuf::from(prefix).join("bin"))
    }
}

fn find_polli() -> Option<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(bin) = npm_global_bin() {
        dirs.push(bin);
    }
    dirs.extend(extra_polli_paths());

    let mut names = vec!["polli"];
    if cfg!(windows) {
        names.push("polli.cmd");
        names.push("polli.exe");
    }
    for dir in &dirs {
        for name in &names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    find_in_path("polli")
}

fn find_ssh() -> Option<PathBuf> {
    if let Some(ssh) = find_in_path("ssh") {
        return Some(ssh);
    }
    if cfg!(windows) {
        let system = PathBuf::from(r"C:\Windows\System32\OpenSSH");
        for name in ["ssh.exe", "ssh"] {
            let candidate = system.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn ensure_polli() -> anyhow::Result<()> {
    if find_polli().is_some() {
        return Ok(());
    }
    if find_in_path("npm").is_none() {
        eprintln!("polli-sandbox: npm not found; installing Node.js");
        run_first_group("installing Node.js", &node_install_groups())
            .context("could not install Node.js/npm")?;
        if find_in_path("npm").is_none() {
            bail!("npm is still not available after installing Node.js");
        }
    }

    eprintln!("polli-sandbox: installing {POLLI_PACKAGE} with npm");
    let npm = find_in_path("npm").context("npm not found")?;
    let args = [
        "install",
        "-g",
        POLLI_PACKAGE,
        "--no-fund",
        "--no-audit",
    ];
    let status = Command::new(&npm)
        .args(args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .context("running npm")?;
    let mut ok = status.success();
    if !ok && !is_root() {
        if let Some(sudo) = find_in_path("sudo") {
            eprintln!("polli-sandbox: retrying the global npm install with sudo");
            let mut full = vec!["npm".to_string()];
            full.extend(args.iter().map(|value| value.to_string()));
            ok = Command::new(sudo)
                .args(&full)
                .stdin(Stdio::inherit())
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .status()
                .map(|status| status.success())
                .unwrap_or(false);
        }
    }
    if !ok {
        bail!("npm install -g {POLLI_PACKAGE} failed");
    }
    if find_polli().is_none() {
        let hint = npm_global_bin()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "the npm global bin directory".to_string());
        bail!("{POLLI_PACKAGE} was installed but the polli command was not found; add {hint} to PATH");
    }
    Ok(())
}

fn ensure_ssh() -> anyhow::Result<()> {
    if find_ssh().is_some() && find_in_path("ssh-keygen").is_some() {
        return Ok(());
    }
    eprintln!("polli-sandbox: installing the OpenSSH client");
    run_first_group("installing OpenSSH", &ssh_install_groups())
        .context("could not install OpenSSH")?;
    if find_ssh().is_none() || find_in_path("ssh-keygen").is_none() {
        bail!("ssh/ssh-keygen are still not available after installing OpenSSH");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Help
// ---------------------------------------------------------------------------

fn print_help() {
    println!(
        "g4f polli-sandbox {VERSION} - create a Polli (E2B) sandbox with g4f"
    );
    println!();
    println!("Installs the Pollinations CLI and the OpenSSH client on this machine, creates a");
    println!("hosted Polli sandbox, and installs g4f-go and sandbox-cli inside it. With");
    println!("--desktop it also installs Xfce + TigerVNC + noVNC and starts the desktop.");
    println!();
    println!("Usage:");
    println!("  g4f polli-sandbox [create] [options]   create a sandbox (default)");
    println!("  g4f polli-sandbox install              install Polli + OpenSSH only");
    println!("  g4f polli-sandbox install-menu <id>    set up an existing sandbox");
    println!("  g4f polli-sandbox list|connect|logs|pause|kill|timeout|ssh-config ...");
    println!("                                         forward to \"polli sandbox\"");
    println!();
    println!("Create options:");
    println!("      --desktop              Install the Xfce/VNC/noVNC desktop");
    println!("      --template NAME        Sandbox template (default: pollinations)");
    println!("      --timeout SECONDS      Lifetime in seconds, 0 = never expire (default: 600)");
    println!("      --connect              SSH into the sandbox after setup");
    println!("      --no-setup             Create the sandbox but do not install anything in it");
    println!("      --g4f-go-version V     Install this g4f-go release in the sandbox");
    println!("      --local                Upload this running Linux g4f binary");
    println!("      --remote               Download the latest g4f-go release in the sandbox");
    println!();
    println!("Examples:");
    println!("  g4f polli-sandbox");
    println!("  g4f polli-sandbox --desktop");
    println!("  g4f polli-sandbox --template pollinations-large --timeout 3600 --desktop");
    println!("  g4f polli-sandbox install-menu abc123 --desktop");
    println!("  g4f polli-sandbox list");
    println!("  g4f polli-sandbox connect abc123");
    println!();
    println!("Polli sandboxes are billed to the Pollinations account. Run \"polli auth login\"");
    println!("first if \"polli sandbox create\" asks you to log in.");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_assets_are_embedded_from_the_checkout() {
        if embedded_assets::ASSETS.is_empty() {
            return;
        }
        for name in ASSET_NAMES {
            let data = asset_bytes(name, None).unwrap();
            assert!(!data.is_empty(), "{name}");
        }
    }

    #[test]
    fn validates_sandbox_ids() {
        assert!(valid_id("abc123"));
        assert!(valid_id("a-b-c"));
        assert!(!valid_id(""));
        assert!(!valid_id("ABC"));
        assert!(!valid_id("a.b"));
    }
}
