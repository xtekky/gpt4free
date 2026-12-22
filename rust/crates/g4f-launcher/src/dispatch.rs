//! Command dispatch shared by the `g4f` binary.
//!
//! The order mirrors `g4f-go/main.go`: commands that do not need the Python
//! package (browser, TURN, sandbox, Polli, freeflow, install/update/uninstall)
//! run first; everything else is forwarded to the interpreter as
//! `-m g4f ...`, with `-m <module>` and `*.py` handled explicitly.

use std::path::Path;

use anyhow::Context;

use crate::pin;
use crate::python;
use crate::{browser, cache, freeflow, install, logo, polli, sandbox, status, turn, uninstall, update, VERSION};

/// Whether the raw CLI arguments belong to the launcher instead of the Rust
/// `api`/`chat`/`models`/`providers` clap commands.
pub fn handles(args: &[String]) -> bool {
    let mut index = 0;
    while index < args.len() && matches!(args[index].as_str(), "--debug" | "-d") {
        index += 1;
    }
    if args.get(index).map(String::as_str) == Some("-v")
        && args
            .get(index + 1)
            .is_some_and(|value| pin::looks_like_version(value))
    {
        index += 2;
    }
    let Some(first) = args.get(index).map(String::as_str) else {
        return true;
    };
    !matches!(first, "api" | "chat" | "models" | "providers")
}

/// Strip a leading `-v <version>` so the clap commands (`api`, `chat`, ...)
/// keep working when a pin is present. The Rust server and client do not use
/// the Python package, so the pin only affects the launcher's Python runs.
pub fn strip_version_pin(args: &mut Vec<String>) {
    let mut index = 0;
    while index < args.len() && matches!(args[index].as_str(), "--debug" | "-d") {
        index += 1;
    }
    if args.get(index).map(String::as_str) == Some("-v")
        && args
            .get(index + 1)
            .is_some_and(|value| pin::looks_like_version(value))
    {
        args.drain(index..index + 2);
    }
}

/// Run the launcher command line and return the process exit code.
pub async fn run(args: Vec<String>) -> anyhow::Result<i32> {
    let (pin, pin_explicit, rest) = pin::resolve(&args);
    if rest.is_empty() {
        if pin_explicit {
            return pin_only(pin).await;
        }
        print_help();
        return Ok(0);
    }
    let first = rest[0].as_str();
    let tail = &rest[1..];

    match first {
        "help" | "--help" | "-h" => {
            print_help();
            Ok(0)
        }
        "logo" => {
            logo::print();
            Ok(0)
        }
        "--version" => {
            println!("g4f {VERSION}");
            Ok(0)
        }
        "-v" => {
            // A bare `-v` is the version query; a versioned `-v X` was
            // stripped by pin::resolve above.
            println!("g4f {VERSION}");
            Ok(0)
        }
        "browser" => browser::run(tail).await,
        "turn" => turn::run(tail).await,
        "sandbox" | "g4f-sandbox" => sandbox::run(tail),
        "start-desktop-sandbox" => sandbox::run(&sandbox::desktop_args(tail)),
        "sandbox-cli" => sandbox::run_cli(tail),
        "polli-sandbox" | "polli" | "sandbox-polli" => polli::run(tail),
        "freeflow" | "pi-freeflow" => freeflow::run(tail),
        "install" if install::is_self_install(tail) => install::run(tail),
        "update" => update::run(tail).await,
        "uninstall"
            if tail.is_empty()
                || tail[0] == "help"
                || tail[0] == "--help"
                || tail[0] == "-h"
                || tail[0].starts_with('-') =>
        {
            uninstall::run(tail)
        }
        "cache" => cache::run(tail),
        "status" => status::run(tail),
        "upgrade" => upgrade(pin).await,
        "bootstrap" => bootstrap(pin).await,
        "install" | "uninstall" => pip_passthrough(&rest).await,
        "-m" | "--module" => module_command(tail, pin).await,
        other if other.starts_with("-m") && other.len() > 2 => {
            let module = &other[2..];
            module_command(&prepend(module, tail), pin).await
        }
        other if other.ends_with(".py") => script_command(&rest, pin).await,
        _ => default_g4f(&rest, pin).await,
    }
}

fn prepend(value: &str, rest: &[String]) -> Vec<String> {
    let mut out = vec![value.to_string()];
    out.extend(rest.iter().cloned());
    out
}

async fn pin_only(pin: Option<String>) -> anyhow::Result<i32> {
    let interpreter = python::interpreter()?;
    python::ensure_g4f(&interpreter, pin.as_deref())?;
    match pin {
        Some(pin) => println!("g4f pinned to {pin}"),
        None => println!("g4f version pin cleared (tracking the latest release)"),
    }
    Ok(0)
}

async fn upgrade(pin: Option<String>) -> anyhow::Result<i32> {
    let interpreter = python::interpreter()?;
    if let Err(err) = python::install_g4f(&interpreter, pin.as_deref(), true) {
        eprintln!("g4f: {err}");
        return Ok(1);
    }
    println!("g4f: upgraded {}", pin::spec(pin.as_deref()));
    Ok(0)
}

async fn bootstrap(pin: Option<String>) -> anyhow::Result<i32> {
    let interpreter = python::interpreter()?;
    if let Err(err) = python::ensure_pip(&interpreter) {
        eprintln!("g4f: {err}");
        return Ok(1);
    }
    let args = vec![
        "install".to_string(),
        "--no-input".to_string(),
        pin::spec(pin.as_deref()),
    ];
    let code = python::run_pip(&interpreter, &args)?;
    if code == 0 {
        pin::clear_builtin();
    }
    Ok(code)
}

async fn pip_passthrough(args: &[String]) -> anyhow::Result<i32> {
    let interpreter = python::interpreter()?;
    if args.first().map(String::as_str) == Some("install") {
        if let Err(err) = python::ensure_pip(&interpreter) {
            eprintln!("g4f: {err}");
            return Ok(1);
        }
    }
    let mut full = vec!["-m".to_string(), "pip".to_string()];
    full.extend(args.iter().cloned());
    let code = python::run(&interpreter, &full, &[])?;
    if code == 0 && args.first().map(String::as_str) == Some("install") {
        pin::sync_with_pip_args(args);
        if pin::is_editable_install(args) {
            if let Err(err) = pin::mark_builtin() {
                eprintln!("g4f: recording builtin g4f: {err}");
            }
        }
    }
    Ok(code)
}

/// Locate the Python modules that `g4f-go` embeds in its binary
/// (`g4f-go/bundle/<module>`), and return a PYTHONPATH value for them.
fn bundled_python_path(module: &str) -> Option<String> {
    let mut starts = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            starts.push(dir.to_path_buf());
        }
    }
    let mut bundle = None;
    for start in starts {
        let mut dir: Option<&std::path::Path> = Some(&start);
        while let Some(current) = dir {
            for candidate in [
                current.join("g4f-go").join("bundle"),
                current.join("bundle"),
            ] {
                if candidate.join(module).join("__init__.py").is_file() {
                    bundle = Some(candidate);
                    break;
                }
            }
            if bundle.is_some() {
                break;
            }
            dir = current.parent();
        }
        if bundle.is_some() {
            break;
        }
    }
    let bundle = bundle?;
    let mut paths = vec![bundle];
    if let Ok(existing) = std::env::var("PYTHONPATH") {
        paths.extend(std::env::split_paths(&existing));
    }
    std::env::join_paths(paths)
        .ok()
        .map(|value| value.to_string_lossy().to_string())
}

async fn module_command(args: &[String], pin: Option<String>) -> anyhow::Result<i32> {
    let Some(module) = args.first() else {
        eprintln!("g4f: -m/--module requires a module name");
        return Ok(2);
    };
    let rest = &args[1..];
    let interpreter = python::interpreter()?;
    if module == "g4f" || module.starts_with("g4f.") {
        python::ensure_g4f(&interpreter, pin.as_deref())?;
    }
    let mut env = Vec::new();
    if module == "remote_desktop" {
        if let Some(bundle) = bundled_python_path("remote_desktop") {
            env.push(("PYTHONPATH".to_string(), bundle));
        }
        if let Some(turn_env) = turn::remote_desktop_env().await {
            env.extend(turn_env);
        }
    }
    let mut full = vec!["-m".to_string(), module.clone()];
    full.extend(rest.iter().cloned());
    let code = run_blocking(&interpreter, full, env).await?;
    Ok(code)
}

async fn script_command(args: &[String], pin: Option<String>) -> anyhow::Result<i32> {
    let script = Path::new(&args[0]);
    if !script.exists() {
        eprintln!("g4f: {}: no such file", script.display());
        return Ok(1);
    }
    let interpreter = python::interpreter()?;
    python::ensure_g4f(&interpreter, pin.as_deref())?;
    let (env, _browser) = match browser::autostart_env().await {
        Some((env, child)) => (env, Some(child)),
        None => (Vec::new(), None),
    };
    run_blocking(&interpreter, args.to_vec(), env).await
}

async fn default_g4f(args: &[String], pin: Option<String>) -> anyhow::Result<i32> {
    let interpreter = python::interpreter()?;

    if std::env::var("G4F_PYTHON_ONLY").as_deref() == Ok("1") {
        println!("{}", interpreter.display());
        return Ok(0);
    }

    python::ensure_g4f(&interpreter, pin.as_deref())?;

    let (env, _browser) = match browser::autostart_env().await {
        Some((env, child)) => (env, Some(child)),
        None => (Vec::new(), None),
    };
    let mut full = vec!["-m".to_string(), "g4f".to_string()];
    full.extend(args.iter().cloned());
    run_blocking(&interpreter, full, env).await
}

async fn run_blocking(
    interpreter: &python::Interpreter,
    args: Vec<String>,
    env: Vec<(String, String)>,
) -> anyhow::Result<i32> {
    let interpreter = interpreter.clone();
    tokio::task::spawn_blocking(move || python::run(&interpreter, &args, &env))
        .await
        .context("joining the Python process")?
}

// ---------------------------------------------------------------------------
// Help
// ---------------------------------------------------------------------------

fn print_help() {
    logo::print();
    println!(
        "g4f {VERSION} - gpt4free with the Python interpreter already on this machine"
    );
    println!();
    println!("Usage:");
    println!("  g4f <g4f args...>        run gpt4free (e.g. g4f client \"hello\")");
    println!("  g4f -m <module> [args...] run a bundled Python module");
    println!("  g4f script.py [args...]  run a .py file with the launcher's Python");
    println!("  g4f api --port 8080      start the OpenAI-compatible API server");
    println!("  g4f gui                  launch the web GUI");
    println!("  g4f status               show runtime download/install status");
    println!("  g4f logo                 display the g4f banner art");
    println!("  g4f browser install      install the headless browser (Lightpanda) for this OS");
    println!("  g4f browser serve        run the browser's CDP server in the foreground");
    println!("  g4f sandbox [command]    run the g4f sandbox container (g4f-sandbox)");
    println!("  g4f start-desktop-sandbox [--app TOOL] [options]  start the desktop sandbox");
    println!("  g4f sandbox --desktop connect        open a shell in the desktop sandbox");
    println!("  g4f sandbox --desktop exec <cmd...>  run a command in the desktop sandbox");
    println!("  g4f sandbox-cli [args]   run sandbox-cli in the desktop container");
    println!("  g4f polli-sandbox        create a Polli cloud sandbox with g4f + sandbox-cli");
    println!("  g4f freeflow             run the pi-freeflow proxy without Pi/OMP");
    println!("  g4f freeflow status      show the standalone freeflow endpoint and API key");
    println!("  g4f freeflow install     install/update the pi-freeflow npm package");
    println!("  g4f turn serve           run the embedded STUN/TURN relay");
    println!("  g4f turn status          show the embedded STUN/TURN relay");
    println!("  g4f turn credentials     mint TURN REST credentials for a client");
    println!("  g4f cache clear          remove all cached g4f data (model lists, scrape caches)");
    println!("  g4f install g4f         (re)install the g4f package (network)");
    println!("  g4f install             install the g4f launcher into a bin on PATH");
    println!("  g4f install --prefix DIR  install the launcher into DIR");
    println!("  g4f upgrade              upgrade the g4f package to the latest release");
    println!("  g4f update               update the g4f launcher itself");
    println!("  g4f uninstall            remove the launcher, its runtime, browser and caches");
    println!("  g4f bootstrap            refresh the g4f package installation");
    println!("  g4f -v <version> <cmd>   pin the g4f package version (e.g. g4f -v 1.5.0 api)");
    println!("  g4f -v latest            stop pinning (track the latest g4f release)");
    println!("  g4f --version            print version");
    println!("  g4f help                 show this help");
    println!();
    println!("Bundled modules (g4f -m <module>):");
    println!("  remote_desktop              remote desktop server (web UI, QR pairing)");
    println!();
    println!("  g4f -m remote_desktop --port 8000");
    println!();
    println!(
        "The launcher uses G4F_PYTHON, an existing launcher-managed runtime, or the"
    );
    println!(
        "system Python. Set G4F_PYTHON_ONLY=1 to print the interpreter path and exit."
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_clap_commands_in_the_rust_cli() {
        for command in ["api", "chat", "models", "providers"] {
            assert!(!handles(&[command.to_string()]));
        }
        assert!(handles(&["status".to_string()]));
        assert!(handles(&["--debug".to_string()]));
        assert!(!handles(&[
            "-v".to_string(),
            "1.5.0".to_string(),
            "api".to_string()
        ]));
        assert!(handles(&[
            "-v".to_string(),
            "1.5.0".to_string(),
            "status".to_string()
        ]));
    }
}
