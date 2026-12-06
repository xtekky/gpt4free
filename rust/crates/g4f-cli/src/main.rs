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
        /// Require this API key for /v1 and /api routes.
        #[arg(long, env = "G4F_API_KEY")]
        api_key: Option<String>,
        #[arg(long, env = "G4F_MODEL")]
        model: Option<String>,
        #[arg(long, env = "G4F_PROVIDER")]
        provider: Option<String>,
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

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let default_level = if cli.debug { "debug" } else { "info" };
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| default_level.into()),
        )
        .with_target(false)
        .init();

    match cli.command {
        Command::Api {
            bind,
            api_key,
            model,
            provider,
            proxy,
            timeout,
            stream_timeout,
            no_gui,
            ignored_providers,
            legacy_upstream,
            bridge,
        } => {
            let cfg = ServerConfig {
                bind,
                api_key: api_key.filter(|k| !k.is_empty()),
                default_model: model,
                default_provider: provider,
                proxy,
                timeout,
                stream_timeout,
                gui: !no_gui,
                ignored_providers,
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
