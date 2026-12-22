//! `g4f update`: replace the launcher itself with a published release.
//!
//! The release feed is the same GitHub repository the Go launcher uses. The
//! archive is verified with the published SHA-256 digest when available.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::paths;
use crate::VERSION;

const RELEASE_REPO: &str = "xtekky/gpt4free";
const RELEASE_API_BASE: &str = "https://api.github.com/repos/";

#[derive(Debug, Default)]
struct Options {
    check: bool,
    force: bool,
    version: Option<String>,
    help: bool,
}

#[derive(Debug, Deserialize)]
struct Release {
    #[serde(default)]
    tag_name: String,
    #[serde(default)]
    assets: Vec<Asset>,
}

#[derive(Debug, Deserialize, Clone)]
struct Asset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    digest: Option<String>,
}

pub async fn run(args: &[String]) -> anyhow::Result<i32> {
    let mut opts = Options::default();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        match arg.as_str() {
            "--check" | "-c" => opts.check = true,
            "--force" | "-f" => opts.force = true,
            "--version" | "-V" => {
                index += 1;
                opts.version = Some(
                    args.get(index)
                        .context("update --version requires a release tag")?
                        .clone(),
                );
            }
            other if other.starts_with("--version=") => {
                opts.version = Some(other["--version=".len()..].to_string());
            }
            "help" | "--help" | "-h" => opts.help = true,
            other => bail!("update: unknown option {other:?}"),
        }
        index += 1;
    }
    if opts.help {
        print_help();
        return Ok(0);
    }
    self_update(opts).await?;
    Ok(0)
}

async fn self_update(opts: Options) -> anyhow::Result<()> {
    let release = match &opts.version {
        Some(tag) => {
            println!("update: checking g4f release {tag}");
            fetch_release(tag).await?
        }
        None => {
            println!("update: checking the latest g4f release");
            fetch_release("latest").await?
        }
    };
    let tag = release.tag_name.trim();
    if tag.is_empty() {
        bail!("release has no tag");
    }

    let current = normalize_version(VERSION);
    let next = normalize_version(tag);
    if !opts.force && compare_versions(&current, &next) >= 0 {
        println!("update: g4f {current} is already up to date (latest {next})");
        return Ok(());
    }
    if opts.check {
        println!("update: g4f {current} -> {next} is available");
        return Ok(());
    }

    let asset = find_asset(&release.assets, &next)?;
    let exe = paths::canonical_or_self(
        &std::env::current_exe().context("locating the running g4f executable")?,
    );
    let dir = exe
        .parent()
        .context("the executable has no parent directory")?
        .to_path_buf();

    println!(
        "update: installing g4f {next} for {}/{}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("  {}", asset.browser_download_url);

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .user_agent(format!("g4f/{VERSION}"))
        .build()?;
    let response = client
        .get(&asset.browser_download_url)
        .send()
        .await
        .with_context(|| format!("downloading {}", asset.browser_download_url))?;
    if !response.status().is_success() {
        bail!("download failed: HTTP {}", response.status());
    }
    let data = response.bytes().await.context("reading the download")?.to_vec();
    verify_digest(&data, asset.digest.as_deref())?;

    let binary = extract_binary(&data, &dir)?;
    replace_executable(&exe, &binary)?;
    println!("update: g4f updated to {next}");
    println!("  {}", exe.display());
    Ok(())
}

async fn fetch_release(tag: &str) -> anyhow::Result<Release> {
    let endpoint = if tag.is_empty() || tag == "latest" {
        format!("{RELEASE_API_BASE}{RELEASE_REPO}/releases/latest")
    } else {
        format!("{RELEASE_API_BASE}{RELEASE_REPO}/releases/tags/{tag}")
    };
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .user_agent(format!("g4f/{VERSION}"))
        .build()?;
    let response = client
        .get(&endpoint)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .context("checking releases")?;
    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        bail!("checking releases: HTTP {status}: {}", body.trim());
    }
    response.json::<Release>().await.context("decoding release")
}

fn find_asset(assets: &[Asset], version: &str) -> anyhow::Result<Asset> {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let exact = [
        format!("g4f-{version}-{os}-{arch}.zip"),
        format!("g4f-go-{version}-{os}-{arch}.zip"),
    ];
    for wanted in &exact {
        if let Some(asset) = assets.iter().find(|asset| &asset.name == wanted) {
            return Ok(asset.clone());
        }
    }
    let suffix = format!("-{os}-{arch}.zip");
    for asset in assets {
        if (asset.name.starts_with("g4f-") || asset.name.starts_with("g4f-go-"))
            && asset.name.ends_with(&suffix)
        {
            return Ok(asset.clone());
        }
    }
    let names: Vec<&str> = assets
        .iter()
        .filter(|asset| asset.name.ends_with(".zip"))
        .map(|asset| asset.name.as_str())
        .collect();
    if names.is_empty() {
        bail!("release {version} has no zip asset (no build for {os}/{arch}?)");
    }
    bail!(
        "release {version} has no build for {os}/{arch} (assets: {})",
        names.join(", ")
    )
}

fn verify_digest(data: &[u8], digest: Option<&str>) -> anyhow::Result<()> {
    let Some(digest) = digest.map(str::trim).filter(|d| !d.is_empty()) else {
        println!("update: release has no published digest; skipping sha256 check");
        return Ok(());
    };
    let digest = digest.strip_prefix("sha256:").unwrap_or(digest);
    let got = hex(&Sha256::digest(data));
    if !got.eq_ignore_ascii_case(digest) {
        bail!("sha256 mismatch: got {got}, want {digest}");
    }
    println!("update: sha256 verified");
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn binary_names() -> [&'static str; 4] {
    if cfg!(windows) {
        ["g4f.exe", "g4f-go.exe", "g4f", "g4f-go"]
    } else {
        ["g4f", "g4f-go", "g4f.exe", "g4f-go.exe"]
    }
}

/// Extract the launcher executable from a release zip into `dir`.
fn extract_binary(data: &[u8], dir: &Path) -> anyhow::Result<PathBuf> {
    let reader = std::io::Cursor::new(data);
    let mut archive = zip::ZipArchive::new(reader).context("opening the release archive")?;
    let names = binary_names();
    let mut found = None;
    for index in 0..archive.len() {
        let file = archive.by_index(index)?;
        if file.is_dir() {
            continue;
        }
        let Some(name) = file.enclosed_name() else {
            continue;
        };
        let file_name = name
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if names.contains(&file_name.as_str()) {
            found = Some(index);
            break;
        }
    }
    let Some(index) = found else {
        bail!("release archive does not contain g4f");
    };
    let mut file = archive.by_index(index)?;
    let temp = dir.join(format!(".g4f-update-bin-{}", std::process::id()));
    let mut out = std::fs::File::create(&temp)
        .with_context(|| format!("creating {}", temp.display()))?;
    std::io::copy(&mut file, &mut out)?;
    drop(out);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&temp, std::fs::Permissions::from_mode(0o755))?;
    }
    Ok(temp)
}

fn replace_executable(target: &Path, source: &Path) -> anyhow::Result<()> {
    #[cfg(windows)]
    {
        let old = target.with_extension("old");
        let _ = std::fs::remove_file(&old);
        std::fs::rename(target, &old)
            .with_context(|| format!("replacing {} (close g4f and retry)", target.display()))?;
        if let Err(err) = std::fs::rename(source, target) {
            let _ = std::fs::rename(&old, target);
            let _ = std::fs::remove_file(source);
            return Err(err.into());
        }
        let _ = std::fs::remove_file(&old);
        return Ok(());
    }
    #[cfg(not(windows))]
    {
        if let Err(err) = std::fs::rename(source, target) {
            let _ = std::fs::remove_file(source);
            return Err(err).with_context(|| format!("replacing {}", target.display()));
        }
        Ok(())
    }
}

fn normalize_version(version: &str) -> String {
    version.trim().trim_start_matches('v').to_string()
}

fn compare_versions(a: &str, b: &str) -> i32 {
    let a = version_parts(a);
    let b = version_parts(b);
    let len = a.len().max(b.len());
    for i in 0..len {
        let av = a.get(i).copied().unwrap_or(0);
        let bv = b.get(i).copied().unwrap_or(0);
        if av < bv {
            return -1;
        }
        if av > bv {
            return 1;
        }
    }
    0
}

fn version_parts(version: &str) -> Vec<u64> {
    normalize_version(version)
        .split('.')
        .map(|field| {
            field
                .chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
                .parse()
                .unwrap_or(0)
        })
        .collect()
}

pub fn print_help() {
    println!("g4f update - update the g4f launcher itself");
    println!();
    println!("Usage:");
    println!("  g4f update                 install the latest GitHub release");
    println!("  g4f update --check         only report whether an update is available");
    println!("  g4f update --force         reinstall even when already up to date");
    println!("  g4f update --version TAG   install a specific release (e.g. v0.2.0)");
    println!();
    println!("The launcher is replaced in place; the Python environment and the");
    println!("installed g4f package are left untouched. Use `g4f upgrade` to update");
    println!("the Python package instead.");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_dotted_versions() {
        assert_eq!(compare_versions("0.1.0", "0.1.0"), 0);
        assert_eq!(compare_versions("0.1.0", "0.2.0"), -1);
        assert_eq!(compare_versions("v1.10.0", "1.9.9"), 1);
        assert_eq!(compare_versions("1.2", "1.2.0"), 0);
        assert_eq!(version_parts("1.2.0-rc1"), vec![1, 2, 0]);
    }
}
