//! g4f - Rust command line for gpt4free.
//!
//!   g4f api                 start the OpenAI-compatible API + web GUI
//!   g4f chat [prompt]       chat in the terminal (streams; REPL without prompt)
//!   g4f models | providers  list models / providers

use std::io::{BufRead, Write};
use std::net::SocketAddr;
use std::path::PathBuf;

use anyhow::Context;
use clap::{Args, Parser, Subcommand};
use futures::StreamExt;
use g4f_bridge::{Bridge, BridgeConfig};
use g4f_client::{ChatRequest, Client, Delta, Message};
use g4f_server::ServerConfig;

#[cfg(not(any(target_os = "android", target_env = "musl")))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(name = "g4f", version, about = "gpt4free - Rust edition")]
struct Cli {
    /// Verbose logging (also enables Python tracebacks in the provider worker).
    #[arg(long, short, global = true)]
    debug: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Args, Clone)]
struct BridgeArgs {
    /// Python interpreter used for the providers.
    #[arg(long, env = "G4F_PYTHON")]
    python: Option<String>,
    /// Directory containing the g4f Python package (auto-detected).
    #[arg(long, env = "G4F_PATH")]
    g4f_path: Option<PathBuf>,
}

impl BridgeArgs {
    fn build(&self, debug: bool) -> Bridge {
        let mut cfg = BridgeConfig::default();
        if self.python.is_some() {
            cfg.python = self.python.clone();
        }
        if self.g4f_path.is_some() {
            cfg.g4f_path = self.g4f_path.clone();
        }
        cfg.debug = debug;
        Bridge::new(cfg)
    }
}

#[derive(Subcommand)]
enum Command {
    /// Start the API server (with the web GUI at /chat/).
    Api {
        /// Address to bind.
        #[arg(long, default_value = "0.0.0.0:1337", env = "G4F_BIND")]
        bind: SocketAddr,
        /// Port shorthand (the Python CLI's `--port`/`-p`).
        #[arg(long, short = 'p')]
        port: Option<u16>,
        /// Show the version and exit.
        #[arg(long, short = 'v')]
        version: bool,
        /// Require this API key for /v1 and /api routes.
        #[arg(long, visible_alias = "g4f-api-key", env = "G4F_API_KEY")]
        api_key: Option<String>,
        #[arg(long, env = "G4F_MODEL")]
        model: Option<String>,
        #[arg(long, env = "G4F_PROVIDER")]
        provider: Option<String>,
        /// Default provider for image/media generation.
        #[arg(long, env = "G4F_MEDIA_PROVIDER")]
        media_provider: Option<String>,
        #[arg(long, env = "G4F_PROXY")]
        proxy: Option<String>,
        /// Request timeout (seconds).
        #[arg(long, default_value_t = g4f_core::DEFAULT_TIMEOUT)]
        timeout: u64,
        /// Idle timeout between streamed chunks (seconds).
        #[arg(long, default_value_t = g4f_core::DEFAULT_STREAM_TIMEOUT)]
        stream_timeout: u64,
        /// Disable the web GUI.
        #[arg(long)]
        no_gui: bool,
        /// Providers that AnyProvider must skip.
        #[arg(long, value_delimiter = ',')]
        ignored_providers: Vec<String>,
        /// Do not read HAR/cookie files.
        #[arg(long)]
        ignore_cookie_files: bool,
        /// Custom directory for cookies/HAR files.
        #[arg(long)]
        cookies_dir: Option<PathBuf>,
        /// Accepted for CLI compatibility; the Python worker discovers browsers.
        #[arg(long, value_delimiter = ',')]
        cookie_browsers: Vec<String>,
        /// Accepted for CLI compatibility (the axum server manages its own pool).
        #[arg(long)]
        workers: Option<u32>,
        /// Disable colorized output.
        #[arg(long)]
        disable_colors: bool,
        /// Enable demo mode in the provider worker.
        #[arg(long)]
        demo: bool,
        /// Accepted for CLI compatibility; hot reload is not supported.
        #[arg(long)]
        reload: bool,
        /// Accepted for CLI compatibility.
        #[arg(long)]
        no_reload: bool,
        /// Forward routes that are not ported yet to a running Python g4f API.
        #[arg(long, env = "G4F_LEGACY_UPSTREAM")]
        legacy_upstream: Option<String>,
        #[command(flatten)]
        bridge: BridgeArgs,
    },
    /// Chat in the terminal. Without a prompt, starts an interactive session.
    Chat {
        prompt: Vec<String>,
        #[arg(long, short)]
        model: Option<String>,
        #[arg(long, short)]
        provider: Option<String>,
        /// Use a running server instead of starting one in-process.
        #[arg(long, env = "G4F_BASE_URL")]
        base_url: Option<String>,
        #[arg(long, env = "G4F_API_KEY")]
        api_key: Option<String>,
        /// Hide the model's reasoning.
        #[arg(long)]
        no_reasoning: bool,
        #[command(flatten)]
        bridge: BridgeArgs,
    },
    /// List models.
    Models {
        #[arg(long, env = "G4F_BASE_URL")]
        base_url: Option<String>,
        #[command(flatten)]
        bridge: BridgeArgs,
    },
    /// List providers.
    Providers {
        #[arg(long, env = "G4F_BASE_URL")]
        base_url: Option<String>,
        #[command(flatten)]
        bridge: BridgeArgs,
    },
}

/// Start an in-process server on a random local port and return its URL.
async fn local_server(bridge: &BridgeArgs, debug: bool) -> anyhow::Result<String> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    drop(listener);
    let cfg = ServerConfig {
        bind: addr,
        gui: false,
        api_key: None,
        ..Default::default()
    };
    let b = bridge.build(debug);
    b.start()
        .await
        .context("starting the Python provider worker")?;
    tokio::spawn(async move {
        if let Err(e) = g4f_server::serve(cfg, b).await {
            eprintln!("server error: {e}");
        }
    });
    let url = format!("http://{addr}");
    for _ in 0..50 {
        if tokio::net::TcpStream::connect(addr).await.is_ok() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    Ok(url)
}

async fn client_for(
    base_url: Option<String>,
    api_key: Option<String>,
    bridge: &BridgeArgs,
    debug: bool,
) -> anyhow::Result<Client> {
    let url = match base_url {
        Some(u) => u,
        None => local_server(bridge, debug).await?,
    };
    Ok(Client::new(url, api_key))
}

const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";
const CYAN: &str = "\x1b[36m";

async fn ask(client: &Client, req: &ChatRequest, show_reasoning: bool) -> anyhow::Result<String> {
    let mut stream = client.stream(req).await?;
    let mut out = String::new();
    let mut in_reasoning = false;
    let mut stdout = std::io::stdout();
    while let Some(delta) = stream.next().await {
        match delta? {
            Delta::Reasoning(r) if show_reasoning => {
                if !in_reasoning {
                    write!(stdout, "{DIM}")?;
                    in_reasoning = true;
                }
                write!(stdout, "{r}")?;
            }
            Delta::Content(c) => {
                if in_reasoning {
                    write!(stdout, "{RESET}\n\n")?;
                    in_reasoning = false;
                }
                write!(stdout, "{c}")?;
                out.push_str(&c);
            }
            _ => {}
        }
        stdout.flush()?;
    }
    if in_reasoning {
        write!(stdout, "{RESET}")?;
    }
    writeln!(stdout)?;
    Ok(out)
}

/// Accept the Python/Go `--port`/`--host` spelling for the Rust `api` command.
fn normalize_api_args(args: &mut Vec<String>) {
    let mut start = 0;
    while start < args.len() && matches!(args[start].as_str(), "--debug" | "-d") {
        start += 1;
    }
    if args.get(start).map(String::as_str) != Some("api") {
        return;
    }
    for arg in args.iter_mut() {
        if arg == "-ng" {
            *arg = "--no-gui".to_string();
        }
    }
    if args
        .iter()
        .any(|arg| arg == "--bind" || arg.starts_with("--bind="))
    {
        return;
    }
    let mut port = None;
    let mut host = None;
    let mut index = start + 1;
    while index < args.len() {
        let arg = &args[index];
        if let Some(value) = arg.strip_prefix("--port=") {
            port = Some(value.to_string());
        } else if arg == "--port" {
            if let Some(value) = args.get(index + 1) {
                port = Some(value.clone());
            }
            index += 1;
        } else if let Some(value) = arg.strip_prefix("--host=") {
            host = Some(value.to_string());
        } else if arg == "--host" {
            if let Some(value) = args.get(index + 1) {
                host = Some(value.clone());
            }
            index += 1;
        }
        index += 1;
    }
    let Some(port) = port else {
        return;
    };
    let host = host.unwrap_or_else(|| "0.0.0.0".to_string());
    let mut cleaned = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if arg == "--port" || arg == "--host" {
            index += 2;
            continue;
        }
        if arg.starts_with("--port=") || arg.starts_with("--host=") {
            index += 1;
            continue;
        }
        cleaned.push(arg.clone());
        index += 1;
    }
    cleaned.push("--bind".to_string());
    cleaned.push(format!("{host}:{port}"));
    *args = cleaned;
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut raw: Vec<String> = std::env::args().skip(1).collect();
    // `g4f-sandbox` is a symlink-style alias for `g4f sandbox`; Docker images
    // and Termux wrappers invoke the binary under that name.
    let invoked_as = std::env::args()
        .next()
        .and_then(|arg| {
            std::path::Path::new(&arg)
                .file_stem()
                .map(|stem| stem.to_string_lossy().to_ascii_lowercase())
        })
        .unwrap_or_default();
    if matches!(invoked_as.as_str(), "g4f-sandbox" | "g4f_sandbox") {
        let insert_at = raw
            .iter()
            .position(|arg| arg != "--debug" && arg != "-d")
            .unwrap_or(raw.len());
        raw.insert(insert_at, "sandbox".to_string());
    }
    // `g4f gui` starts the same server as `g4f api`; the Rust server serves
    // the web GUI under /chat/.
    let mut command_index = 0;
    while command_index < raw.len() && matches!(raw[command_index].as_str(), "--debug" | "-d") {
        command_index += 1;
    }
    if raw.get(command_index).map(String::as_str) == Some("gui") {
        raw[command_index] = "api".to_string();
    }
    let debug = raw
        .iter()
        .take_while(|arg| arg.as_str() != "--")
        .any(|arg| arg == "--debug" || arg == "-d");
    let default_level = if debug { "debug" } else { "info" };
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| default_level.into()),
        )
        .with_target(false)
        .init();

    // Launcher commands mirror g4f-go and must see their raw arguments. Only
    // the Rust-native api/chat/models/providers commands go through clap.
    if g4f_launcher::dispatch::handles(&raw) {
        while raw
            .first()
            .is_some_and(|arg| arg == "--debug" || arg == "-d")
        {
            raw.remove(0);
        }
        let code = g4f_launcher::dispatch::run(raw).await?;
        std::process::exit(code);
    }

    g4f_launcher::dispatch::strip_version_pin(&mut raw);
    normalize_api_args(&mut raw);
    let cli = Cli::parse_from(std::iter::once("g4f".to_string()).chain(raw));

    match cli.command {
        Command::Api {
            bind,
            port,
            version,
            api_key,
            model,
            provider,
            media_provider,
            proxy,
            timeout,
            stream_timeout,
            no_gui,
            ignored_providers,
            ignore_cookie_files,
            cookies_dir,
            cookie_browsers: _,
            workers: _,
            disable_colors: _,
            demo: _,
            reload: _,
            no_reload: _,
            legacy_upstream,
            bridge,
        } => {
            if version {
                println!("g4f {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            let bind = match port {
                Some(port) => SocketAddr::from(([0, 0, 0, 0], port)),
                None => bind,
            };
            let cfg = ServerConfig {
                bind,
                api_key: api_key.filter(|k| !k.is_empty()),
                default_model: model,
                default_provider: provider,
                default_media_provider: media_provider,
                proxy,
                timeout,
                stream_timeout,
                gui: !no_gui,
                ignored_providers,
                ignore_cookie_files,
                cookies_dir,
                legacy_upstream,
                ..Default::default()
            };
            g4f_server::serve(cfg, bridge.build(cli.debug)).await?;
        }
        Command::Chat {
            prompt,
            model,
            provider,
            base_url,
            api_key,
            no_reasoning,
            bridge,
        } => {
            let client = client_for(base_url, api_key, &bridge, cli.debug).await?;
            let mut req = ChatRequest {
                model,
                provider,
                ..Default::default()
            };
            if !prompt.is_empty() {
                req.messages.push(Message::new("user", prompt.join(" ")));
                ask(&client, &req, !no_reasoning).await?;
                return Ok(());
            }
            println!("{CYAN}g4f chat{RESET} - type /exit to quit, /clear to reset.");
            let stdin = std::io::stdin();
            loop {
                print!("{CYAN}> {RESET}");
                std::io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 {
                    break;
                }
                let line = line.trim();
                match line {
                    "" => continue,
                    "/exit" | "/quit" => break,
                    "/clear" => {
                        req.messages.clear();
                        println!("{DIM}(conversation cleared){RESET}");
                        continue;
                    }
                    _ => {}
                }
                req.messages.push(Message::new("user", line));
                match ask(&client, &req, !no_reasoning).await {
                    Ok(answer) => req.messages.push(Message::new("assistant", answer)),
                    Err(e) => {
                        req.messages.pop();
                        eprintln!("\x1b[31merror:{RESET} {e}");
                    }
                }
            }
        }
        Command::Models { base_url, bridge } => {
            let client = client_for(base_url, None, &bridge, cli.debug).await?;
            for m in client.models().await? {
                println!("{m}");
            }
        }
        Command::Providers { base_url, bridge } => {
            let client = client_for(base_url, None, &bridge, cli.debug).await?;
            for p in client.providers().await? {
                println!(
                    "{:<28} {}",
                    p["id"].as_str().unwrap_or_default(),
                    p["url"].as_str().unwrap_or_default()
                );
            }
        }
    }
    Ok(())
}
