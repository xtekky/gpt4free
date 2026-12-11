use std::net::SocketAddr;
use std::path::PathBuf;

/// Runtime configuration for the server (filled by the CLI).
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind: SocketAddr,
    /// When set, /v1/* and /api/* require "Authorization: Bearer <key>".
    pub api_key: Option<String>,
    pub default_model: Option<String>,
    pub default_provider: Option<String>,
    pub default_media_provider: Option<String>,
    pub proxy: Option<String>,
    pub timeout: u64,
    pub stream_timeout: u64,
    /// Serve the web GUI under /chat/.
    pub gui: bool,
    /// Local copy of the g4f.dev dist directory (default ./g4f.dev/dist).
    pub dist_dir: PathBuf,
    pub cache_dir: PathBuf,
    /// Override for the generated media directory.
    pub media_dir: Option<PathBuf>,
    /// Providers that AnyProvider must skip.
    pub ignored_providers: Vec<String>,
    /// Do not load HAR/cookie files from the provider worker.
    pub ignore_cookie_files: bool,
    /// Custom cookie directory for the provider worker.
    pub cookies_dir: Option<PathBuf>,
    /// Forward routes that are not ported yet to this (Python) server.
    pub legacy_upstream: Option<String>,
    pub max_body_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: SocketAddr::from(([0, 0, 0, 0], g4f_core::DEFAULT_PORT)),
            api_key: std::env::var("G4F_API_KEY").ok().filter(|k| !k.is_empty()),
            default_model: None,
            default_provider: None,
            default_media_provider: None,
            proxy: std::env::var("G4F_PROXY").ok().filter(|p| !p.is_empty()),
            timeout: g4f_core::DEFAULT_TIMEOUT,
            stream_timeout: g4f_core::DEFAULT_STREAM_TIMEOUT,
            gui: true,
            dist_dir: PathBuf::from(format!("./{}/dist", g4f_core::STATIC_DOMAIN)),
            cache_dir: cache_dir(),
            media_dir: None,
            ignored_providers: vec![],
            ignore_cookie_files: false,
            cookies_dir: None,
            legacy_upstream: None,
            max_body_bytes: 64 * 1024 * 1024,
        }
    }
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Same lookup order as g4f/config.py get_config_dir().
pub fn config_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("G4F_CONFIG_DIR") {
        return PathBuf::from(dir);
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

pub fn cache_dir() -> PathBuf {
    std::env::var_os("G4F_CACHE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| config_dir().join("cache"))
}
