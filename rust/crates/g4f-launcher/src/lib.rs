//! Launcher functionality shared by the `g4f` CLI.
//!
//! `g4f-go` bundles a CPython runtime together with a set of orchestration
//! commands (browser, sandbox, freeflow, polli, TURN, cache/update/pin). The
//! Rust CLI keeps the same command surface, but it uses the interpreter that is
//! already on the machine (or `G4F_PYTHON`) instead of downloading CPython.
//!
//! Everything that needs Docker/Podman/udocker, npm/Bun or the Pollinations
//! CLI shells out to those tools, exactly like the Go launcher does. The TURN
//! relay is embedded in Rust instead of being delegated to coturn.

pub mod browser;
pub mod cache;
pub mod dispatch;
pub mod freeflow;
pub mod install;
pub mod logo;
pub mod paths;
pub mod pin;
pub mod polli;
pub mod python;
pub mod sandbox;
pub mod status;
pub mod turn;
pub mod uninstall;
pub mod update;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
