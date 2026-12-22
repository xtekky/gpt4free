//! `g4f browser ...`: install and run the Lightpanda CDP browser.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{bail, Context};
use futures::StreamExt;
use sha2::{Digest, Sha256};
use tokio::process::Command;

use crate::paths;

const BROWSER_VERSION: &str = "v0.1.0";
#[cfg(target_os = "windows")]
const BROWSER_WINDOWS_VERSION: &str = "portable-v0.2.5";
const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 9222;

#[derive(Debug, Clone, Copy)]
struct LibSpec {
    name: &'static str,
    url: &'static str,
    size: u64,
    sha256: &'static str,
}

#[derive(Debug, Clone, Copy)]
struct Spec {
    key: &'static str,
    version: &'static str,
    url: &'static str,
    size: u64,
    sha256: &'static str,
    binary: &'static str,
    lib: Option<LibSpec>,
}

fn spec_for_host() -> anyhow::Result<Spec> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        return Ok(Spec {
            key: "linux-x64",
            version: BROWSER_VERSION,
            url: "https://github.com/g4f-copilot/browser/releases/download/v0.1.0/lightpanda.zip",
            size: 71_155_619,
            sha256: "d0c82aa314fa58ed9a64ef773e0c23cde79321214d0110bcdcf7e749b74e553c",
            binary: "lightpanda",
            lib: Some(LibSpec {
                name: "libc_v8.so",
                url: concat!(
                    "https://github.com/lightpanda-io/zig-v8-fork/releases/download/",
                    "v0.5.9/libc_v8_15.5.35.13_linux_x86_64.so"
                ),
                size: 80_223_768,
                sha256: "e9dd2fab029d235a945e3d0fa82e9f120e6a46961ed434672fee5cf9741bce88",
            }),
        });
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        return Ok(Spec {
            key: "linux-arm64",
            version: BROWSER_VERSION,
            url: concat!(
                "https://github.com/g4f-copilot/browser/releases/download/v0.1.0/lightpanda-arm64.zip"
            ),
            size: 56_096_169,
            sha256: "be56a5105fa275357060e588de48e76db2945f9a233b5f88b531459dfa55e7c2",
            binary: "lightpanda",
            lib: None,
        });
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        return Ok(Spec {
            key: "windows-amd64",
            version: BROWSER_WINDOWS_VERSION,
            url: concat!(
                "https://github.com/qidiai/lightpanda-windows-port/releases/download/",
                "portable-v0.2.5/lightpanda-portable-windows-x64.zip"
            ),
            size: 30_754_781,
            sha256: "7e29b7bdcc8f48290cc8138e796fccdd6fae2b8666b8f1ab30495ca7d70a3b3c",
            binary: "lightpanda.exe",
            lib: None,
        });
    }
    #[allow(unreachable_code)]
    {
        bail!(
            "no Lightpanda build for {}/{}",
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    }
}

fn stamp_path() -> PathBuf {
    paths::browser_dir().join(".version")
}

fn installed_version() -> String {
    std::fs::read_to_string(stamp_path())
        .map(|v| v.trim().to_string())
        .unwrap_or_default()
}

fn lib_installed(dir: &Path, spec: &Spec) -> bool {
    spec.lib
        .is_none_or(|lib| dir.join(lib.name).is_file())
}

pub fn installed_binary() -> anyhow::Result<PathBuf> {
    let spec = spec_for_host()?;
    let dir = paths::browser_dir();
    let exe = dir.join(spec.binary);
    if !exe.is_file() {
        bail!("browser not installed (run: g4f browser install)");
    }
    if !lib_installed(&dir, &spec) {
        bail!("browser is missing a library (run: g4f browser install)");
    }
    Ok(exe)
}

pub async fn run(args: &[String]) -> anyhow::Result<i32> {
    let Some(command) = args.first().map(String::as_str) else {
        print_help()?;
        return Ok(0);
    };
    match command {
        "help" | "--help" | "-h" => {
            print_help()?;
            Ok(0)
        }
        "install" => {
            let force = args[1..].iter().any(|a| a == "--force" || a == "-f");
            install(force).await?;
            Ok(0)
        }
        "serve" | "run" | "start" => serve(&args[1..]).await,
        "status" => {
            status()?;
            Ok(0)
        }
        "path" => {
            println!("{}", installed_binary()?.display());
            Ok(0)
        }
        "uninstall" | "remove" => {
            let dir = paths::browser_dir();
            if !dir.exists() {
                println!("browser: not installed ({})", dir.display());
            } else {
                std::fs::remove_dir_all(&dir)
                    .with_context(|| format!("removing {}", dir.display()))?;
                println!("browser: removed {}", dir.display());
            }
            Ok(0)
        }
        other => {
            eprintln!("g4f: unknown browser subcommand {other:?}");
            print_help()?;
            Ok(2)
        }
    }
}

fn print_help() -> anyhow::Result<()> {
    let spec = spec_for_host().ok();
    let version = spec.map(|s| s.version).unwrap_or(BROWSER_VERSION);
    println!("g4f browser - manage the headless browser g4f drives over CDP");
    println!();
    println!("Usage:");
    println!("  g4f browser install [--force]   download and install Lightpanda {version}");
    println!("  g4f browser serve [flags]       run the CDP server in the foreground");
    println!("  g4f browser status              show install state");
    println!("  g4f browser path                print the installed binary path");
    println!("  g4f browser uninstall           remove the installed browser");
    println!();
    println!("Serve flags (anything else is forwarded to `lightpanda serve`):");
    println!("  --host <HOST>   bind address (default {DEFAULT_HOST})");
    println!("  --port <PORT>   CDP port (default {DEFAULT_PORT}, 0 picks a free port)");
    println!();
    println!(
        "Lightpanda always runs with --block-private-networks, --load-resources iframe"
    );
    println!(
        "and an HTTP cache under {}. The g4f-copilot build already sends a Chrome user agent.",
        paths::browser_http_cache_dir().display()
    );
    println!();
    println!("Installed to: {}", paths::browser_dir().display());
    Ok(())
}

fn install_help() -> anyhow::Result<()> {
    print_help()
}

async fn download(client: &reqwest::Client, url: &str, size: u64, sha: &str) -> anyhow::Result<Vec<u8>> {
    let response = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("downloading {url}"))?;
    if !response.status().is_success() {
        bail!("download failed: HTTP {} for {url}", response.status());
    }
    let mut stream = response.bytes_stream();
    let mut data = Vec::with_capacity(size as usize);
    while let Some(chunk) = stream.next().await {
        data.extend_from_slice(&chunk.context("reading the download")?);
    }
    if size > 0 && data.len() as u64 != size {
        bail!(
            "download size mismatch for {url}: got {} bytes, want {size}",
            data.len()
        );
    }
    let digest = hex(&Sha256::digest(&data));
    if !sha.is_empty() && digest != sha {
        bail!("sha256 mismatch for {url}: got {digest}, want {sha}");
    }
    Ok(data)
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn extract_zip(data: &[u8], dir: &Path, binary: &str) -> anyhow::Result<()> {
    let reader = std::io::Cursor::new(data);
    let mut archive = zip::ZipArchive::new(reader).context("opening the browser archive")?;
    // Archives contain one top-level directory; strip it like g4f-go does.
    let mut top: Option<String> = None;
    for index in 0..archive.len() {
        let file = archive.by_index(index)?;
        let Some(name) = file.enclosed_name() else {
            continue;
        };
        if top.is_none() {
            top = name
                .components()
                .next()
                .map(|c| c.as_os_str().to_string_lossy().into_owned());
        }
    }
    let top = top.unwrap_or_default();
    let mut found = false;
    for index in 0..archive.len() {
        let mut file = archive.by_index(index)?;
        let Some(name) = file.enclosed_name() else {
            continue;
        };
        let rel: PathBuf = name
            .components()
            .skip(if top.is_empty() { 0 } else { 1 })
            .collect();
        if rel.as_os_str().is_empty() {
            continue;
        }
        let target = dir.join(&rel);
        if file.is_dir() {
            std::fs::create_dir_all(&target)?;
            continue;
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut out = std::fs::File::create(&target)?;
        std::io::copy(&mut file, &mut out)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Some(mode) = file.unix_mode() {
                let _ = out.flush();
                let _ = std::fs::set_permissions(&target, std::fs::Permissions::from_mode(mode));
            }
        }
        if rel.file_name().is_some_and(|n| n == binary) {
            found = true;
        }
    }
    if !found {
        bail!("archive does not contain {binary}");
    }
    Ok(())
}

pub async fn install(force: bool) -> anyhow::Result<()> {
    let spec = spec_for_host()?;
    let dir = paths::browser_dir();
    let exe = dir.join(spec.binary);
    let want = format!("{} {}", spec.key, spec.version);
    if !force && installed_version() == want && exe.is_file() && lib_installed(&dir, &spec) {
        println!("browser: already installed ({})", exe.display());
        return Ok(());
    }
    std::fs::create_dir_all(&dir)?;
    println!(
        "browser: installing Lightpanda {} for {}",
        spec.version, spec.key
    );
    println!("  {}", spec.url);
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .user_agent(concat!("g4f-rs/", env!("CARGO_PKG_VERSION")))
        .build()?;
    let data = download(&client, spec.url, spec.size, spec.sha256).await?;
    extract_zip(&data, &dir, spec.binary)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755));
    }
    if let Some(lib) = spec.lib {
        println!("browser: installing {}", lib.name);
        println!("  {}", lib.url);
        let data = download(&client, lib.url, lib.size, lib.sha256).await?;
        std::fs::write(dir.join(lib.name), data)?;
    }
    std::fs::write(stamp_path(), format!("{want}\n"))?;
    println!("browser: installed {}", exe.display());
    Ok(())
}

fn status() -> anyhow::Result<()> {
    let spec = spec_for_host()?;
    println!("browser:     Lightpanda {} ({})", spec.version, spec.key);
    println!("install dir: {}", paths::browser_dir().display());
    let exe = paths::browser_dir().join(spec.binary);
    if exe.is_file() {
        let size = std::fs::metadata(&exe).map(|m| m.len()).unwrap_or(0);
        println!("binary:      {} ({})", exe.display(), human_bytes(size));
        let mut cmd = std::process::Command::new(&exe);
        cmd.arg("version");
        if cfg!(target_os = "linux") {
            cmd.env("LD_LIBRARY_PATH", paths::browser_dir());
        }
        if let Ok(out) = cmd.output() {
            if out.status.success() {
                println!("version:     {}", String::from_utf8_lossy(&out.stdout).trim());
            }
        }
    } else {
        println!("binary:      not installed (run: g4f browser install)");
    }
    if let Some(lib) = spec.lib {
        let path = paths::browser_dir().join(lib.name);
        if path.is_file() {
            let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            println!("library:     {} ({})", path.display(), human_bytes(size));
        } else {
            println!(
                "library:     {} missing (run: g4f browser install)",
                lib.name
            );
        }
    }
    let stamp = installed_version();
    if !stamp.is_empty() {
        println!("stamp:       {stamp}");
    }
    Ok(())
}

fn human_bytes(bytes: u64) -> String {
    const UNITS: &[&str] = &["B", "KiB", "MiB", "GiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

pub struct ServeOptions {
    pub host: String,
    pub port: u16,
    pub forwarded: Vec<String>,
}

pub fn parse_serve_args(args: &[String]) -> anyhow::Result<ServeOptions> {
    let mut host = DEFAULT_HOST.to_string();
    let mut port = DEFAULT_PORT;
    let mut forwarded = vec![];
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--host" {
            i += 1;
            host = args.get(i).context("--host requires a value")?.clone();
        } else if let Some(value) = arg.strip_prefix("--host=") {
            host = value.to_string();
        } else if arg == "--port" {
            i += 1;
            port = args
                .get(i)
                .context("--port requires a value")?
                .parse()
                .context("invalid --port")?;
        } else if let Some(value) = arg.strip_prefix("--port=") {
            port = value.parse().context("invalid --port")?;
        } else {
            forwarded.push(arg.clone());
        }
        i += 1;
    }
    if port == 0 {
        port = free_port()?;
    }
    Ok(ServeOptions {
        host,
        port,
        forwarded,
    })
}

fn free_port() -> anyhow::Result<u16> {
    let listener = std::net::TcpListener::bind((DEFAULT_HOST, 0))?;
    Ok(listener.local_addr()?.port())
}

pub async fn serve(args: &[String]) -> anyhow::Result<i32> {
    let opts = parse_serve_args(args)?;
    let exe = installed_binary().or_else(|_| {
        // First use installs the browser, matching `browser serve` in g4f-go.
        futures::executor::block_on(install(false)).map(|_| PathBuf::new())
    })?;
    let exe = if exe.as_os_str().is_empty() {
        installed_binary()?
    } else {
        exe
    };
    let mut cmd = Command::new(&exe);
    cmd.args(browser_serve_args(&opts.host, opts.port))
        .args(&opts.forwarded)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    if cfg!(target_os = "linux") {
        cmd.env("LD_LIBRARY_PATH", paths::browser_dir());
    }
    println!(
        "browser: serving CDP at http://{}:{} (Ctrl-C to stop)",
        opts.host, opts.port
    );
    let mut child = cmd.spawn().context("starting Lightpanda")?;
    tokio::select! {
        status = child.wait() => {
            Ok(status.ok().and_then(|s| s.code()).unwrap_or(0))
        }
        _ = tokio::signal::ctrl_c() => {
            let _ = child.kill().await;
            Ok(130)
        }
    }
}

pub fn browser_serve_args(host: &str, port: u16) -> Vec<String> {
    vec![
        "serve".into(),
        "--host".into(),
        host.into(),
        "--port".into(),
        port.to_string(),
        "--block-private-networks".into(),
        "--load-resources".into(),
        "iframe".into(),
        "--http-cache-dir".into(),
        paths::browser_http_cache_dir().display().to_string(),
    ]
}

/// Environment for automatically starting Lightpanda for headless provider runs.
pub async fn autostart_env() -> Option<(Vec<(String, String)>, tokio::process::Child)> {
    if std::env::var_os("G4F_BROWSER_PORT").is_some() {
        return None;
    }
    if std::env::var("G4F_BROWSER_MODE").is_ok_and(|m| m != "cdp") {
        return None;
    }
    if std::env::var("G4F_CONTAINER").is_ok_and(|v| v == "1")
        || std::env::var_os("G4F_WEBVIEW_DEVTOOLS_SOCKET").is_some()
    {
        return None;
    }
    if std::env::var("G4F_BROWSER_HEADLESS").is_ok_and(|v| matches!(v.as_str(), "0" | "false" | "no" | "off"))
    {
        return None;
    }
    let exe = installed_binary().ok()?;
    let port = free_port().ok()?;
    let mut cmd = Command::new(exe);
    cmd.args(browser_serve_args(DEFAULT_HOST, port))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    if cfg!(target_os = "linux") {
        cmd.env("LD_LIBRARY_PATH", paths::browser_dir());
    }
    let child = cmd.spawn().ok()?;
    println!("browser: started Lightpanda on {DEFAULT_HOST}:{port} (headless)");
    Some((
        vec![
            ("G4F_BROWSER_HOST".into(), DEFAULT_HOST.into()),
            ("G4F_BROWSER_PORT".into(), port.to_string()),
        ],
        child,
    ))
}

#[allow(dead_code)]
fn unused_install_help() -> anyhow::Result<()> {
    install_help()
}
