//! Core building blocks of the Rust port of gpt4free.
//!
//! * [chunk] - the typed description of a provider chunk produced by the bridge.
//! * [completion] - OpenAI-compatible chat completion formatting (port of
//!   g4f/client/__init__.py async_iter_response with several bug fixes).
//! * [gui] - mapping of provider chunks to the event stream the web GUI expects
//!   (port of g4f/gui/server/api.py _create_response_stream).
//! * [error] - provider error classification and HTTP status mapping.
//! * [util] - small helpers (markdown/json filtering, token estimate, ids).

pub mod chunk;
pub mod completion;
pub mod error;
pub mod gui;
pub mod util;

pub use chunk::RawChunk;
pub use completion::{CompletionBuilder, CompletionOptions};
pub use error::BridgeError;

/// Default HTTP port used by gpt4free.
pub const DEFAULT_PORT: u16 = 1337;
/// Default request timeout in seconds.
pub const DEFAULT_TIMEOUT: u64 = 600;
/// Default stream (idle) timeout in seconds.
pub const DEFAULT_STREAM_TIMEOUT: u64 = 600;
pub const STATIC_DOMAIN: &str = "g4f.dev";
pub const STATIC_URL: &str = "https://g4f.dev/";
pub const GITHUB_URL: &str = "https://raw.githubusercontent.com/gpt4free/g4f.dev/refs/heads/main/";
pub const DOWNLOAD_URL: &str = "https://cdn.jsdelivr.net/gh/gpt4free/g4f.dev/";
