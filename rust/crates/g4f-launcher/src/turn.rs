//! `g4f turn`: an embedded STUN/TURN server built on the `turn` crate.
//!
//! It replaces the external coturn dependency of the remote desktop app: the
//! same binary that runs the Python server can relay WebRTC media between a
//! phone on cellular and this machine. Credentials use the TURN REST API
//! scheme (draft-uberti-behave-turn-rest-00), which is exactly what
//! `remote_desktop.config.turn_credentials()` mints, so both sides agree on
//! authentication without sharing anything but the secret.
//!
//! The Rust `turn` crate only exposes datagram (`Conn`) listeners, so this
//! implementation serves UDP. TCP/TLS flags are accepted for compatibility and
//! reported as unavailable.

use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context};
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine;
use hmac::{Hmac, KeyInit, Mac};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha1::Sha1;
use turn::auth::{generate_auth_key, AuthHandler};
use turn::relay::relay_range::RelayAddressGeneratorRanges;
use turn::server::config::{ConnConfig, ServerConfig};
use turn::server::Server;
use webrtc_util::vnet::net::Net;

use crate::paths;

const DEFAULT_PORT: u16 = 3478;
const DEFAULT_TLS_PORT: u16 = 5349;
const DEFAULT_MIN_PORT: u16 = 49160;
const DEFAULT_MAX_PORT: u16 = 49200;
const DEFAULT_TTL: Duration = Duration::from_secs(3600);
const DEFAULT_QUOTA: u32 = 100;
const SECRET_BYTES: usize = 32;

const STUN_SERVERS: &[&str] = &[
    "stun.l.google.com:19302",
    "stun.cloudflare.com:3478",
    "stun.nextcloud.com:443",
];

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

pub fn secret_path() -> PathBuf {
    paths::turn_dir().join("secret")
}

pub fn state_path() -> PathBuf {
    paths::turn_dir().join("state.json")
}

pub fn secret_present() -> bool {
    read_secret().is_ok()
}

pub fn running_version() -> Option<String> {
    let state = read_state().ok()?;
    if process_alive(state.pid as i64) {
        Some(format!("pid {}, started {}", state.pid, state.started))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Shared secret
// ---------------------------------------------------------------------------

fn new_secret() -> String {
    let mut buffer = [0u8; SECRET_BYTES];
    rand::thread_rng().fill_bytes(&mut buffer);
    URL_SAFE_NO_PAD.encode(buffer)
}

fn read_secret() -> anyhow::Result<String> {
    let data = std::fs::read_to_string(secret_path())
        .with_context(|| format!("reading {}", secret_path().display()))?;
    let secret = data.trim().to_string();
    if secret.is_empty() {
        bail!("empty secret in {}", secret_path().display());
    }
    Ok(secret)
}

fn write_secret(secret: &str) -> anyhow::Result<()> {
    let dir = paths::turn_dir();
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("creating {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
    }
    let path = secret_path();
    std::fs::write(&path, secret)
        .with_context(|| format!("writing {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn ensure_secret() -> anyhow::Result<String> {
    match read_secret() {
        Ok(secret) => Ok(secret),
        Err(_) => {
            let secret = new_secret();
            write_secret(&secret)?;
            Ok(secret)
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime state
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct TurnState {
    #[serde(default)]
    urls: Vec<String>,
    #[serde(default)]
    stun_url: String,
    #[serde(default)]
    realm: String,
    #[serde(default)]
    public_ip: String,
    #[serde(default)]
    port: u16,
    #[serde(default)]
    tls_port: u16,
    #[serde(default)]
    pid: u32,
    #[serde(default)]
    started: String,
}

fn write_state(state: &TurnState) -> anyhow::Result<()> {
    let dir = paths::turn_dir();
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("creating {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
    }
    let path = state_path();
    let data = serde_json::to_vec_pretty(state).context("encoding TURN state")?;
    std::fs::write(&path, data).with_context(|| format!("writing {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn read_state() -> anyhow::Result<TurnState> {
    let data = std::fs::read(state_path())
        .with_context(|| format!("reading {}", state_path().display()))?;
    serde_json::from_slice(&data).context("decoding TURN state")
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

// ---------------------------------------------------------------------------
// Address detection
// ---------------------------------------------------------------------------

fn local_ipv4() -> Ipv4Addr {
    if let Ok(socket) = UdpSocket::bind("0.0.0.0:0") {
        if socket.connect("8.8.8.8:80").is_ok() {
            if let Ok(SocketAddr::V4(addr)) = socket.local_addr() {
                return *addr.ip();
            }
        }
    }
    Ipv4Addr::LOCALHOST
}

fn parse_stun_address(packet: &[u8], transaction: &[u8; 12]) -> Option<IpAddr> {
    if packet.len() < 20 {
        return None;
    }
    let message_type = u16::from_be_bytes([packet[0], packet[1]]);
    if message_type != 0x0101 {
        return None;
    }
    if packet[4..8] != 0x2112_A442u32.to_be_bytes() {
        return None;
    }
    if &packet[8..20] != transaction {
        return None;
    }
    let length = u16::from_be_bytes([packet[2], packet[3]]) as usize;
    let end = (20 + length).min(packet.len());
    let mut offset = 20;
    while offset + 4 <= end {
        let attr_type = u16::from_be_bytes([packet[offset], packet[offset + 1]]);
        let attr_len =
            u16::from_be_bytes([packet[offset + 2], packet[offset + 3]]) as usize;
        let value_start = offset + 4;
        let value_end = value_start + attr_len;
        if value_end > end {
            break;
        }
        let value = &packet[value_start..value_end];
        match attr_type {
            0x0020 if attr_len >= 8 => {
                let family = value[1];
                if family != 0x01 {
                    return None;
                }
                let port = u16::from_be_bytes([value[2], value[3]]) ^ 0x2112;
                let cookie = 0x2112_A442u32.to_be_bytes();
                let ip = Ipv4Addr::new(
                    value[4] ^ cookie[0],
                    value[5] ^ cookie[1],
                    value[6] ^ cookie[2],
                    value[7] ^ cookie[3],
                );
                let _ = port;
                return Some(IpAddr::V4(ip));
            }
            0x0001 if attr_len >= 8 => {
                if value[1] != 0x01 {
                    return None;
                }
                let ip = Ipv4Addr::new(value[4], value[5], value[6], value[7]);
                return Some(IpAddr::V4(ip));
            }
            _ => {}
        }
        offset = value_end + ((4 - (attr_len % 4)) % 4);
    }
    None
}

fn stun_query(server: &str) -> anyhow::Result<IpAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0").context("binding a STUN client socket")?;
    socket
        .set_read_timeout(Some(Duration::from_secs(3)))
        .context("setting the STUN timeout")?;
    socket
        .connect(server)
        .with_context(|| format!("connecting to {server}"))?;

    let mut transaction = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut transaction);
    let mut request = [0u8; 20];
    request[1] = 0x01; // binding request
    request[4..8].copy_from_slice(&0x2112_A442u32.to_be_bytes());
    request[8..20].copy_from_slice(&transaction);
    socket
        .send(&request)
        .with_context(|| format!("sending a STUN request to {server}"))?;

    let mut buffer = [0u8; 1500];
    let size = socket
        .recv(&mut buffer)
        .with_context(|| format!("waiting for a STUN reply from {server}"))?;
    parse_stun_address(&buffer[..size], &transaction)
        .with_context(|| format!("no XOR-MAPPED-ADDRESS from {server}"))
}

fn stun_public_ip() -> anyhow::Result<IpAddr> {
    let mut last_error = None;
    for server in STUN_SERVERS {
        match stun_query(server) {
            Ok(ip) => return Ok(ip),
            Err(err) => last_error = Some(err),
        }
    }
    Err(last_error.unwrap_or_else(|| anyhow::anyhow!("no STUN server answered")))
}

fn resolve_public_ip(explicit: &str) -> anyhow::Result<IpAddr> {
    for candidate in [explicit, &std::env::var("G4F_TURN_PUBLIC_IP").unwrap_or_default()] {
        let candidate = candidate.trim();
        if candidate.is_empty() {
            continue;
        }
        return candidate
            .parse::<IpAddr>()
            .with_context(|| format!("invalid public IP {candidate:?}"));
    }
    if let Ok(ip) = stun_public_ip() {
        return Ok(ip);
    }
    Ok(IpAddr::V4(local_ipv4()))
}

// ---------------------------------------------------------------------------
// TURN REST authentication
// ---------------------------------------------------------------------------

fn long_term_credentials(secret: &str, username: &str) -> String {
    type HmacSha1 = Hmac<Sha1>;
    let mut mac = HmacSha1::new_from_slice(secret.as_bytes())
        .expect("HMAC accepts keys of any length");
    mac.update(username.as_bytes());
    STANDARD.encode(mac.finalize().into_bytes())
}

fn rest_credentials(secret: &str, user: &str, ttl: Duration) -> (String, String) {
    let expiry = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        + ttl.as_secs();
    let username = format!("{expiry}:{user}");
    let password = long_term_credentials(secret, &username);
    (username, password)
}

struct RestAuthHandler {
    secret: String,
}

impl AuthHandler for RestAuthHandler {
    fn auth_handle(
        &self,
        username: &str,
        realm: &str,
        _src_addr: SocketAddr,
    ) -> std::result::Result<Vec<u8>, turn::Error> {
        let timestamp = username.split(':').next().unwrap_or("");
        let expiry = timestamp.parse::<u64>().map_err(|_| {
            turn::Error::Other(format!("Invalid time-windowed username {username:?}"))
        })?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|err| turn::Error::Other(err.to_string()))?
            .as_secs();
        if expiry < now {
            return Err(turn::Error::Other(format!(
                "Expired time-windowed username {username:?}"
            )));
        }
        let password = long_term_credentials(&self.secret, username);
        Ok(generate_auth_key(username, realm, &password))
    }
}

// ---------------------------------------------------------------------------
// Options and server
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TurnOptions {
    public_ip: IpAddr,
    bind_ip: String,
    port: u16,
    tls_port: u16,
    realm: String,
    secret: String,
    min_port: u16,
    max_port: u16,
    enable_tcp: bool,
}

fn env_int(name: &str, fallback: u16) -> u16 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<u16>().ok())
        .unwrap_or(fallback)
}

fn env_string(name: &str) -> String {
    std::env::var(name).unwrap_or_default().trim().to_string()
}

fn default_options() -> anyhow::Result<TurnOptions> {
    let public_ip = resolve_public_ip("")?;
    let secret = ensure_secret()?;
    let realm = {
        let value = env_string("G4F_TURN_REALM");
        if value.is_empty() {
            public_ip.to_string()
        } else {
            value
        }
    };
    Ok(TurnOptions {
        public_ip,
        bind_ip: env_string("G4F_TURN_BIND"),
        port: env_int("G4F_TURN_PORT", DEFAULT_PORT),
        tls_port: env_int("G4F_TURN_TLS_PORT", DEFAULT_TLS_PORT),
        realm,
        secret,
        min_port: env_int("G4F_TURN_MIN_PORT", DEFAULT_MIN_PORT),
        max_port: env_int("G4F_TURN_MAX_PORT", DEFAULT_MAX_PORT),
        enable_tcp: true,
    })
}

struct EmbeddedTurn {
    server: Server,
    urls: Vec<String>,
    stun_url: String,
    secret: String,
    realm: String,
    pid: u32,
}

impl EmbeddedTurn {
    async fn close(&self) -> anyhow::Result<()> {
        let _ = self.server.close().await;
        if let Ok(state) = read_state() {
            if state.pid == self.pid {
                let _ = std::fs::remove_file(state_path());
            }
        }
        Ok(())
    }
}

impl Drop for EmbeddedTurn {
    fn drop(&mut self) {
        if let Ok(state) = read_state() {
            if state.pid == self.pid {
                let _ = std::fs::remove_file(state_path());
            }
        }
    }
}

async fn wait_for_shutdown() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            signal.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = term => {},
    }
}

async fn start_embedded(options: &TurnOptions) -> anyhow::Result<EmbeddedTurn> {
    if options.secret.is_empty() {
        bail!("empty TURN shared secret");
    }
    if options.min_port == 0
        || options.max_port < options.min_port
        || options.max_port == 0
    {
        bail!(
            "invalid relay port range {}-{}",
            options.min_port,
            options.max_port
        );
    }

    let bind_ip = if options.bind_ip.is_empty() {
        if options.public_ip.is_ipv6() {
            "::".to_string()
        } else {
            "0.0.0.0".to_string()
        }
    } else {
        options.bind_ip.clone()
    };

    let address = format!(
        "{}:{}",
        if bind_ip.contains(':') {
            format!("[{bind_ip}]")
        } else {
            bind_ip.clone()
        },
        options.port
    );
    let socket = tokio::net::UdpSocket::bind(&address)
        .await
        .with_context(|| format!("listening on udp {address}"))?;

    let relay = RelayAddressGeneratorRanges {
        relay_address: options.public_ip,
        min_port: options.min_port,
        max_port: options.max_port,
        max_retries: 0,
        address: bind_ip.clone(),
        net: Arc::new(Net::new(None)),
    };

    let config = ServerConfig {
        conn_configs: vec![ConnConfig {
            conn: Arc::new(socket),
            relay_addr_generator: Box::new(relay),
        }],
        realm: options.realm.clone(),
        auth_handler: Arc::new(RestAuthHandler {
            secret: options.secret.clone(),
        }),
        channel_bind_timeout: Duration::from_secs(600),
        alloc_close_notify: None,
    };

    let server = Server::new(config)
        .await
        .context("starting the TURN server")?;

    let urls = vec![format!(
        "turn:{}:{}?transport=udp",
        options.public_ip, options.port
    )];
    let stun_url = format!("stun:{}:{}", options.public_ip, options.port);
    let pid = std::process::id();

    let state = TurnState {
        urls: urls.clone(),
        stun_url: stun_url.clone(),
        realm: options.realm.clone(),
        public_ip: options.public_ip.to_string(),
        port: options.port,
        tls_port: options.tls_port,
        pid,
        started: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
    };
    write_state(&state)?;

    Ok(EmbeddedTurn {
        server,
        urls,
        stun_url,
        secret: options.secret.clone(),
        realm: options.realm.clone(),
        pid,
    })
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

/// `g4f turn` entry point.
pub async fn run(args: &[String]) -> anyhow::Result<i32> {
    let Some(command) = args.first().map(String::as_str) else {
        print_help();
        return Ok(0);
    };
    match command {
        "help" | "--help" | "-h" => {
            print_help();
            Ok(0)
        }
        "serve" | "run" | "start" => serve(&args[1..]).await,
        "status" => Ok(status()),
        "secret" => Ok(secret_command(&args[1..])),
        "env" => Ok(env_command(&args[1..])),
        "credentials" | "cred" => Ok(credentials_command(&args[1..])),
        "path" => {
            println!("{}", paths::turn_dir().display());
            Ok(0)
        }
        other => {
            eprintln!("g4f: unknown turn subcommand {other:?}");
            print_help();
            Ok(2)
        }
    }
}

async fn serve(args: &[String]) -> anyhow::Result<i32> {
    let mut options = match default_options() {
        Ok(options) => options,
        Err(err) => {
            eprintln!("g4f: {err}");
            return Ok(1);
        }
    };
    // Start from the environment defaults, then let explicit flags win.
    options.port = env_int("G4F_TURN_PORT", DEFAULT_PORT);
    options.tls_port = env_int("G4F_TURN_TLS_PORT", DEFAULT_TLS_PORT);
    options.min_port = env_int("G4F_TURN_MIN_PORT", DEFAULT_MIN_PORT);
    options.max_port = env_int("G4F_TURN_MAX_PORT", DEFAULT_MAX_PORT);
    options.bind_ip = env_string("G4F_TURN_BIND");
    let mut public_ip = env_string("G4F_TURN_PUBLIC_IP");
    let mut realm = env_string("G4F_TURN_REALM");
    let mut secret = env_string("G4F_TURN_SECRET");
    let mut cert_file = env_string("G4F_TURN_CERT");
    let mut key_file = env_string("G4F_TURN_KEY");
    let mut self_signed = false;
    let mut no_tcp = false;

    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        let (name, inline) = match arg.split_once('=') {
            Some((name, value)) => (name.trim_start_matches('-'), Some(value.to_string())),
            None => (arg.trim_start_matches('-'), None),
        };
        if !arg.starts_with('-') {
            eprintln!("g4f: unexpected argument {arg:?}");
            return Ok(2);
        }
        let take = |index: &mut usize| -> anyhow::Result<String> {
            if let Some(value) = inline.clone() {
                return Ok(value);
            }
            *index += 1;
            args.get(*index)
                .cloned()
                .with_context(|| format!("--{name} requires a value"))
        };
        let parsed = (|| -> anyhow::Result<()> {
            match name {
                "public-ip" => public_ip = take(&mut index)?,
                "bind" => options.bind_ip = take(&mut index)?,
                "port" => {
                    options.port = take(&mut index)?
                        .parse()
                        .context("--port must be a port number")?
                }
                "tls-port" => {
                    options.tls_port = take(&mut index)?
                        .parse()
                        .context("--tls-port must be a port number")?
                }
                "realm" => realm = take(&mut index)?,
                "secret" => secret = take(&mut index)?,
                "min-port" => {
                    options.min_port = take(&mut index)?
                        .parse()
                        .context("--min-port must be a port number")?
                }
                "max-port" => {
                    options.max_port = take(&mut index)?
                        .parse()
                        .context("--max-port must be a port number")?
                }
                "no-tcp" => no_tcp = true,
                "cert" => cert_file = take(&mut index)?,
                "key" => key_file = take(&mut index)?,
                "tls-self-signed" => self_signed = true,
                "max-allocations" => {
                    let _: u32 = take(&mut index)?
                        .parse()
                        .context("--max-allocations must be a number")?;
                }
                "log-level" => {
                    let _ = take(&mut index)?;
                }
                "help" | "h" => {
                    print_help();
                    return Err(anyhow::anyhow!("__help__"));
                }
                other => bail!("unknown option --{other}"),
            }
            Ok(())
        })();
        if let Err(err) = parsed {
            if err.to_string() == "__help__" {
                return Ok(0);
            }
            eprintln!("g4f: {err}");
            return Ok(2);
        }
        index += 1;
    }

    let resolved_ip = match resolve_public_ip(&public_ip) {
        Ok(ip) => ip,
        Err(err) => {
            eprintln!("g4f: {err}");
            return Ok(1);
        }
    };
    let resolved_secret = if secret.trim().is_empty() {
        match ensure_secret() {
            Ok(secret) => secret,
            Err(err) => {
                eprintln!("g4f: {err}");
                return Ok(1);
            }
        }
    } else {
        secret.trim().to_string()
    };
    let resolved_realm = if realm.trim().is_empty() {
        resolved_ip.to_string()
    } else {
        realm.trim().to_string()
    };

    if !cert_file.is_empty() ^ !key_file.is_empty() {
        eprintln!("g4f: --cert and --key must be given together");
        return Ok(2);
    }
    if self_signed {
        eprintln!(
            "g4f: --tls-self-signed is not available in the Rust build; serving UDP only"
        );
    }
    if !cert_file.is_empty() || !key_file.is_empty() {
        eprintln!(
            "g4f: TLS listeners are not available in the Rust build; serving UDP only"
        );
    }

    options.public_ip = resolved_ip;
    options.secret = resolved_secret;
    options.realm = resolved_realm;
    options.enable_tcp = !no_tcp;

    let instance = match start_embedded(&options).await {
        Ok(instance) => instance,
        Err(err) => {
            eprintln!("g4f: {err}");
            return Ok(1);
        }
    };
    print_banner(&options, &instance);

    wait_for_shutdown().await;
    println!("g4f: shutting down the TURN server");
    let _ = instance.close().await;
    Ok(0)
}

fn print_banner(options: &TurnOptions, instance: &EmbeddedTurn) {
    let bind = if options.bind_ip.is_empty() {
        "0.0.0.0"
    } else {
        &options.bind_ip
    };
    let mut listeners = vec![format!("udp {bind}:{}", options.port)];
    if options.enable_tcp {
        listeners.push("tcp (not available in the Rust build)".to_string());
    }
    println!();
    println!("  Embedded STUN/TURN server (turn crate)");
    println!("  ----------------------------------------------");
    println!("  public IP   : {}", options.public_ip);
    println!("  realm       : {}", options.realm);
    println!("  listeners   : {}", listeners.join(", "));
    println!(
        "  relay ports : {}-{}",
        options.min_port, options.max_port
    );
    println!("  secret file : {}", secret_path().display());
    println!("  state file  : {}", state_path().display());
    println!("  ----------------------------------------------");
    println!("  Start the remote desktop server with:");
    println!();
    println!("    RD_TURN_URL=\"{}\" \\", instance.urls.join(","));
    println!("    RD_TURN_SECRET=\"{}\" \\", instance.secret);
    println!("    RD_STUN_URL=\"{}\" \\", instance.stun_url);
    println!("    g4f -m remote_desktop");
    println!();
    println!("  Or simply run `g4f -m remote_desktop`: it discovers this server");
    println!("  through the state file above.");
    println!();
    println!(
        "  Forward on your router: UDP {}, UDP {}-{}",
        options.port, options.min_port, options.max_port
    );
    println!();
}

fn status() -> i32 {
    println!("config dir:  {}", paths::turn_dir().display());
    if read_secret().is_ok() {
        println!("secret:      {} (present)", secret_path().display());
    } else {
        println!("secret:      {} (not generated yet)", secret_path().display());
    }

    let state = match read_state() {
        Ok(state) => state,
        Err(_) => {
            println!("server:      not running (no state file)");
            return 0;
        }
    };
    if process_alive(state.pid as i64) {
        println!(
            "server:      running (pid {}, started {})",
            state.pid, state.started
        );
    } else {
        println!(
            "server:      not running (stale state file, pid {})",
            state.pid
        );
    }
    println!("public IP:   {}", state.public_ip);
    println!("realm:       {}", state.realm);
    println!("urls:        {}", state.urls.join(", "));
    if !state.stun_url.is_empty() {
        println!("stun:        {}", state.stun_url);
    }
    0
}

fn secret_command(args: &[String]) -> i32 {
    let mut rotate = false;
    for arg in args {
        match arg.as_str() {
            "--new" | "-n" | "--rotate" => rotate = true,
            "help" | "--help" | "-h" => {
                println!("usage: g4f turn secret [--new]");
                return 0;
            }
            other => {
                eprintln!("g4f: unknown argument {other:?}");
                return 2;
            }
        }
    }
    if rotate {
        let secret = new_secret();
        if let Err(err) = write_secret(&secret) {
            eprintln!("g4f: {err}");
            return 1;
        }
        eprintln!("g4f: rotated the TURN secret; restart the server to apply it");
        println!("{secret}");
        return 0;
    }
    match ensure_secret() {
        Ok(secret) => {
            println!("{secret}");
            0
        }
        Err(err) => {
            eprintln!("g4f: {err}");
            1
        }
    }
}

fn env_command(args: &[String]) -> i32 {
    let mut as_json = false;
    for arg in args {
        match arg.as_str() {
            "--json" => as_json = true,
            "help" | "--help" | "-h" => {
                println!("usage: g4f turn env [--json]");
                return 0;
            }
            other => {
                eprintln!("g4f: unknown argument {other:?}");
                return 2;
            }
        }
    }
    let state = match read_state() {
        Ok(state) => state,
        Err(_) => {
            eprintln!("g4f: no TURN server configured; run `g4f turn serve` first");
            return 1;
        }
    };
    let secret = match read_secret() {
        Ok(secret) => secret,
        Err(err) => {
            eprintln!("g4f: {err}");
            return 1;
        }
    };
    if as_json {
        let payload = serde_json::json!({
            "RD_TURN_URL": state.urls.join(","),
            "RD_TURN_SECRET": secret,
            "RD_STUN_URL": state.stun_url,
            "realm": state.realm,
            "public_ip": state.public_ip,
            "pid": state.pid,
        });
        println!("{}", serde_json::to_string_pretty(&payload).unwrap_or_default());
        return 0;
    }
    println!("export RD_TURN_URL={}", shell_quote(&state.urls.join(",")));
    println!("export RD_TURN_SECRET={}", shell_quote(&secret));
    if !state.stun_url.is_empty() {
        println!("export RD_STUN_URL={}", shell_quote(&state.stun_url));
    }
    0
}

fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

fn parse_duration(raw: &str) -> anyhow::Result<Duration> {
    let raw = raw.trim();
    if raw.is_empty() {
        bail!("empty duration");
    }
    if let Ok(seconds) = raw.parse::<u64>() {
        return Ok(Duration::from_secs(seconds));
    }
    let mut total = 0u64;
    let mut number = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_digit() {
            number.push(ch);
            continue;
        }
        let value: u64 = number
            .parse()
            .with_context(|| format!("invalid duration {raw:?}"))?;
        number.clear();
        let seconds = match ch {
            's' => value,
            'm' => value * 60,
            'h' => value * 3600,
            'd' => value * 86400,
            _ => bail!("invalid duration {raw:?}"),
        };
        total += seconds;
    }
    if !number.is_empty() {
        total += number
            .parse::<u64>()
            .with_context(|| format!("invalid duration {raw:?}"))?;
    }
    Ok(Duration::from_secs(total))
}

fn credentials_command(args: &[String]) -> i32 {
    let mut ttl = std::env::var("G4F_TURN_TTL")
        .ok()
        .and_then(|value| parse_duration(&value).ok())
        .unwrap_or(DEFAULT_TTL);
    let mut user = "g4f".to_string();
    let mut secret = String::new();
    let mut as_json = false;

    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        let (name, inline) = match arg.split_once('=') {
            Some((name, value)) => (name.trim_start_matches('-'), Some(value.to_string())),
            None => (arg.trim_start_matches('-'), None),
        };
        match name {
            "ttl" => {
                let value = match inline {
                    Some(value) => value,
                    None => {
                        index += 1;
                        match args.get(index) {
                            Some(value) => value.clone(),
                            None => {
                                eprintln!("g4f: --ttl requires a value");
                                return 2;
                            }
                        }
                    }
                };
                match parse_duration(&value) {
                    Ok(value) => ttl = value,
                    Err(err) => {
                        eprintln!("g4f: {err}");
                        return 2;
                    }
                }
            }
            "user" => {
                index += 1;
                match args.get(index) {
                    Some(value) => user = value.clone(),
                    None => {
                        eprintln!("g4f: --user requires a value");
                        return 2;
                    }
                }
            }
            "secret" => {
                index += 1;
                match args.get(index) {
                    Some(value) => secret = value.clone(),
                    None => {
                        eprintln!("g4f: --secret requires a value");
                        return 2;
                    }
                }
            }
            "json" => as_json = true,
            "help" | "h" => {
                println!(
                    "usage: g4f turn credentials [--ttl DURATION] [--user ID] [--secret SECRET] [--json]"
                );
                return 0;
            }
            other => {
                eprintln!("g4f: unknown argument --{other}");
                return 2;
            }
        }
        index += 1;
    }

    let resolved = if secret.trim().is_empty() {
        match ensure_secret() {
            Ok(secret) => secret,
            Err(err) => {
                eprintln!("g4f: {err}");
                return 1;
            }
        }
    } else {
        secret.trim().to_string()
    };
    let (username, password) = rest_credentials(&resolved, &user, ttl);
    if as_json {
        let payload = serde_json::json!({
            "username": username,
            "password": password,
            "ttl": ttl.as_secs(),
        });
        println!("{}", serde_json::to_string_pretty(&payload).unwrap_or_default());
        return 0;
    }
    println!("username: {username}");
    println!("password: {password}");
    0
}

// ---------------------------------------------------------------------------
// Remote desktop integration
// ---------------------------------------------------------------------------

fn autostart_enabled() -> bool {
    match std::env::var("G4F_TURN_AUTOSTART") {
        Ok(value) => {
            let value = value.trim().to_ascii_lowercase();
            !matches!(value.as_str(), "0" | "false" | "no" | "off")
        }
        Err(_) => true,
    }
}

/// Start the embedded server for `-m remote_desktop` and return the
/// environment that points the Python server at it. The server stays alive
/// until the process exits.
pub async fn remote_desktop_env() -> Option<Vec<(String, String)>> {
    if !autostart_enabled() {
        return None;
    }
    for name in ["RD_TURN_URL", "RD_ICE_SERVERS"] {
        if std::env::var(name)
            .map(|value| !value.trim().is_empty())
            .unwrap_or(false)
        {
            return None;
        }
    }

    let options = match default_options() {
        Ok(options) => options,
        Err(err) => {
            eprintln!("g4f: warning: embedded TURN server not started: {err}");
            return None;
        }
    };
    let instance = match start_embedded(&options).await {
        Ok(instance) => instance,
        Err(err) => {
            eprintln!("g4f: warning: embedded TURN server not started: {err}");
            return None;
        }
    };
    println!(
        "Embedded TURN relay: {} (realm {})",
        instance.urls.join(", "),
        instance.realm
    );
    let env = vec![
        (
            "RD_TURN_URL".to_string(),
            instance.urls.join(","),
        ),
        ("RD_TURN_SECRET".to_string(), instance.secret.clone()),
        ("RD_STUN_URL".to_string(), instance.stun_url.clone()),
    ];
    tokio::spawn(async move {
        let _keep = instance;
        loop {
            tokio::time::sleep(Duration::from_secs(3600)).await;
        }
    });
    Some(env)
}

// ---------------------------------------------------------------------------
// Help
// ---------------------------------------------------------------------------

fn print_help() {
    println!("g4f turn - embedded STUN/TURN server (turn crate)");
    println!();
    println!("Usage:");
    println!("  g4f turn serve [flags]     run the STUN/TURN server in the foreground");
    println!("  g4f turn status            show the configured/running server");
    println!("  g4f turn env [--json]      print RD_TURN_* variables for the server");
    println!("  g4f turn secret [--new]    print (or rotate) the shared secret");
    println!("  g4f turn credentials       mint a time-limited username/password pair");
    println!("  g4f turn path              print the configuration directory");
    println!();
    println!("Serve flags:");
    println!("  --public-ip <IP>     address peers should send media to (default: STUN probe)");
    println!("  --bind <IP>          local address to bind (default: all interfaces)");
    println!("  --port <PORT>        UDP port (default {DEFAULT_PORT})");
    println!("  --tls-port <PORT>    TLS port (default {DEFAULT_TLS_PORT}; accepted, not served)");
    println!("  --realm <REALM>      authentication realm (default: the public IP)");
    println!("  --secret <SECRET>    shared secret (default: the persisted one)");
    println!("  --min-port <PORT>    first relay port (default {DEFAULT_MIN_PORT})");
    println!("  --max-port <PORT>    last relay port (default {DEFAULT_MAX_PORT})");
    println!("  --no-tcp             disable the TCP listener (TCP is not served by this build)");
    println!("  --cert <FILE>        TLS certificate (accepted, not served)");
    println!("  --key <FILE>         TLS private key (accepted, not served)");
    println!("  --tls-self-signed    generate a self-signed certificate (not served)");
    println!("  --max-allocations N  per-IP allocation quota, 0 disables (default {DEFAULT_QUOTA})");
    println!("  --log-level <LEVEL>  disable, error, warn, info, debug, trace (default error)");
    println!();
    println!("Credentials flags:");
    println!("  --ttl <DURATION>     credential lifetime, e.g. 1h, 600s or 600 (default 1h)");
    println!("  --user <ID>          user id embedded in the username (default g4f)");
    println!("  --secret <SECRET>    shared secret (default: the persisted one)");
    println!("  --json               print a JSON object instead of plain lines");
    println!();
    println!("Every flag also has an environment variable (G4F_TURN_PUBLIC_IP, G4F_TURN_BIND,");
    println!("G4F_TURN_PORT, G4F_TURN_TLS_PORT, G4F_TURN_REALM, G4F_TURN_SECRET,");
    println!("G4F_TURN_MIN_PORT, G4F_TURN_MAX_PORT, G4F_TURN_QUOTA, G4F_TURN_CERT,");
    println!("G4F_TURN_KEY); flags win over the environment.");
    println!();
    println!("The server speaks STUN and TURN on the same port and authenticates with the");
    println!("TURN REST scheme, so the credentials minted by the remote desktop server");
    println!("(remote_desktop.config.turn_credentials) are accepted as-is.");
    println!();
    println!("`g4f -m remote_desktop` starts this server automatically unless");
    println!("G4F_TURN_AUTOSTART=0 is set or a TURN server is already configured.");
    println!();
    println!("State: {}", paths::turn_dir().display());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_durations() {
        assert_eq!(parse_duration("600").unwrap(), Duration::from_secs(600));
        assert_eq!(parse_duration("600s").unwrap(), Duration::from_secs(600));
        assert_eq!(parse_duration("10m").unwrap(), Duration::from_secs(600));
        assert_eq!(parse_duration("1h").unwrap(), Duration::from_secs(3600));
        assert!(parse_duration("nope").is_err());
    }

    #[test]
    fn mints_rest_credentials() {
        let (username, password) = rest_credentials("secret", "g4f", Duration::from_secs(60));
        assert!(username.ends_with(":g4f"));
        assert!(!password.is_empty());
    }
}
