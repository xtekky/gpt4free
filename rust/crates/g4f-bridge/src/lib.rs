//! Async bridge to the Python provider runtime.
//!
//! The providers (g4f/Provider, g4f/providers) are kept in Python. This crate
//! spawns one long-lived worker process (python/g4f_bridge_worker.py, embedded
//! in the binary) and multiplexes any number of concurrent requests over its
//! stdin/stdout using newline-delimited JSON. The worker is restarted on
//! demand if it dies, and in-flight requests get a clean error instead of
//! hanging forever.
//!
//! Performance notes:
//!
//! * Writes go through a dedicated writer task. Callers only push bytes into a
//!   channel (no lock is held across I/O), and the writer coalesces everything
//!   queued into one `write` + `flush`, so N concurrent requests cost far
//!   fewer syscalls than N.
//! * The current writer handle is cached behind a plain mutex, so the hot path
//!   (`request`, `cancel`) never touches the async start-up lock.
//! * The reader uses a large buffer, reuses one line buffer and parses the
//!   envelope straight from bytes without an intermediate `String`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use g4f_core::{BridgeError, RawChunk};
use serde::Deserialize;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, BufWriter};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, Mutex};

/// The worker script, embedded so the binary is self-contained.
pub const WORKER_SOURCE: &str = include_str!("../python/g4f_bridge_worker.py");

#[derive(Debug, Clone)]
pub struct BridgeConfig {
    /// Python interpreter (default: $G4F_PYTHON, python3, python).
    pub python: Option<String>,
    /// Directory that contains the g4f package (added to PYTHONPATH).
    pub g4f_path: Option<PathBuf>,
    /// Extra environment variables for the worker.
    pub env: Vec<(String, String)>,
    /// How long to wait for the worker to import g4f.
    pub startup_timeout: Duration,
    pub debug: bool,
}

impl Default for BridgeConfig {
    fn default() -> Self {
        Self {
            python: std::env::var("G4F_PYTHON").ok(),
            g4f_path: std::env::var("G4F_PATH")
                .ok()
                .map(PathBuf::from)
                .or_else(find_g4f_path),
            env: vec![],
            startup_timeout: Duration::from_secs(120),
            debug: false,
        }
    }
}

/// Look for a directory containing g4f/__init__.py next to the current dir
/// or the executable (walking up), so a checkout works out of the box.
pub fn find_g4f_path() -> Option<PathBuf> {
    let mut starts: Vec<PathBuf> = vec![];
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            starts.push(dir.to_path_buf());
        }
    }
    for start in starts {
        let mut dir: Option<&Path> = Some(&start);
        while let Some(d) = dir {
            if d.join("g4f").join("__init__.py").is_file() {
                return Some(d.to_path_buf());
            }
            dir = d.parent();
        }
    }
    None
}

#[derive(Debug, thiserror::Error)]
pub enum StartError {
    #[error("could not start python ({0}); install Python 3.10+ and the g4f requirements, or set G4F_PYTHON")]
    Spawn(String),
    #[error("python worker did not become ready: {0}")]
    NotReady(String),
}

/// Events delivered for one request.
#[derive(Debug, Clone)]
pub enum Event {
    Chunk(RawChunk),
    Result(Value),
    Error(BridgeError),
    End,
}

#[derive(Deserialize)]
struct Incoming<'a> {
    id: u64,
    #[serde(rename = "type", borrow)]
    kind: Cow<'a, str>,
    #[serde(default)]
    chunk: Option<RawChunk>,
    #[serde(default)]
    data: Option<Value>,
    #[serde(default)]
    error: Option<BridgeError>,
}

type Pending = Arc<StdMutex<HashMap<u64, mpsc::UnboundedSender<Event>>>>;
type LineSender = mpsc::UnboundedSender<Vec<u8>>;

/// Read buffer for the worker's protocol pipe. Streams of many small chunks
/// and large single results (base64 media) both benefit from a big buffer.
const READ_BUFFER: usize = 256 * 1024;
const WRITE_BUFFER: usize = 64 * 1024;

struct Worker {
    _child: Child,
    generation: u64,
}

struct Inner {
    cfg: BridgeConfig,
    /// Serialises worker (re)starts. Never held while sending requests.
    worker: Mutex<Option<Worker>>,
    /// (generation, writer) for the running worker: the lock-free-ish fast path.
    sender: StdMutex<Option<(u64, LineSender)>>,
    pending: Pending,
    next_id: AtomicU64,
    generation: Arc<AtomicU64>,
    info: StdMutex<Option<Value>>,
}

/// Cheap to clone handle to the provider bridge.
#[derive(Clone)]
pub struct Bridge {
    inner: Arc<Inner>,
}

fn lock<T>(m: &StdMutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Writer task: owns the worker's stdin and coalesces queued lines.
async fn write_loop(stdin: ChildStdin, mut rx: mpsc::UnboundedReceiver<Vec<u8>>) {
    let mut out = BufWriter::with_capacity(WRITE_BUFFER, stdin);
    while let Some(line) = rx.recv().await {
        if out.write_all(&line).await.is_err() {
            return;
        }
        // Batch everything that is already queued into the same flush.
        while let Ok(line) = rx.try_recv() {
            if out.write_all(&line).await.is_err() {
                return;
            }
        }
        if out.flush().await.is_err() {
            return;
        }
    }
}

/// Read one protocol line into `buf` (without the trailing newline).
/// Returns false on EOF or error.
async fn read_line(reader: &mut BufReader<ChildStdout>, buf: &mut Vec<u8>) -> bool {
    buf.clear();
    match reader.read_until(b'\n', buf).await {
        Ok(0) | Err(_) => false,
        Ok(_) => {
            if buf.last() == Some(&b'\n') {
                buf.pop();
            }
            true
        }
    }
}

/// Serialise a request envelope directly, without building an intermediate
/// `Value` around (possibly large) params.
fn encode_request(id: u64, op: &str, params: Option<&Value>) -> Result<Vec<u8>, BridgeError> {
    let mut line = Vec::with_capacity(64);
    line.extend_from_slice(b"{\"id\":");
    line.extend_from_slice(id.to_string().as_bytes());
    line.extend_from_slice(b",\"op\":");
    serde_json::to_writer(&mut line, op)
        .map_err(|e| BridgeError::new("SerializationError", e.to_string()))?;
    if let Some(params) = params {
        line.extend_from_slice(b",\"params\":");
        serde_json::to_writer(&mut line, params)
            .map_err(|e| BridgeError::new("SerializationError", e.to_string()))?;
    }
    line.extend_from_slice(b"}\n");
    Ok(line)
}

impl Bridge {
    pub fn new(cfg: BridgeConfig) -> Self {
        Self {
            inner: Arc::new(Inner {
                cfg,
                worker: Mutex::new(None),
                sender: StdMutex::new(None),
                pending: Arc::new(StdMutex::new(HashMap::new())),
                next_id: AtomicU64::new(1),
                generation: Arc::new(AtomicU64::new(0)),
                info: StdMutex::new(None),
            }),
        }
    }

    /// Information sent by the worker on start-up (g4f version, python version).
    pub fn info(&self) -> Option<Value> {
        lock(&self.inner.info).clone()
    }

    /// Start the worker now (otherwise it starts on the first request).
    pub async fn start(&self) -> Result<(), StartError> {
        let mut guard = self.inner.worker.lock().await;
        self.ensure_worker(&mut guard).await
    }

    pub async fn is_alive(&self) -> bool {
        self.current_sender().is_some()
    }

    /// Writer of the running worker, if it is still the current generation.
    fn current_sender(&self) -> Option<LineSender> {
        let current = self.inner.generation.load(Ordering::SeqCst);
        lock(&self.inner.sender)
            .as_ref()
            .filter(|(generation, tx)| *generation == current && !tx.is_closed())
            .map(|(_, tx)| tx.clone())
    }

    fn worker_path(&self) -> std::io::Result<PathBuf> {
        let dir = std::env::temp_dir().join("g4f-rs");
        std::fs::create_dir_all(&dir)?;
        let hash = WORKER_SOURCE.bytes().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100000001b3)
        });
        let path = dir.join(format!("g4f_bridge_worker_{hash:016x}.py"));
        if !path.is_file() {
            let tmp = dir.join(format!(".worker-{}.tmp", std::process::id()));
            std::fs::write(&tmp, WORKER_SOURCE)?;
            std::fs::rename(&tmp, &path)?;
        }
        Ok(path)
    }

    async fn ensure_worker(&self, guard: &mut Option<Worker>) -> Result<(), StartError> {
        let current = self.inner.generation.load(Ordering::SeqCst);
        if guard.as_ref().is_some_and(|w| w.generation == current)
            && self.current_sender().is_some()
        {
            return Ok(());
        }
        let script = self
            .worker_path()
            .map_err(|e| StartError::Spawn(e.to_string()))?;
        let candidates: Vec<String> = match &self.inner.cfg.python {
            Some(p) => vec![p.clone()],
            None if cfg!(windows) => vec!["python".into(), "py".into()],
            None => vec!["python3".into(), "python".into()],
        };
        let mut last_err = String::from("no interpreter found");
        let mut spawned = None;
        for python in &candidates {
            let mut cmd = Command::new(python);
            cmd.arg("-u")
                .arg(&script)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .env("PYTHONUNBUFFERED", "1")
                .env("PYTHONIOENCODING", "utf-8")
                .kill_on_drop(true);
            if let Some(path) = &self.inner.cfg.g4f_path {
                let sep = if cfg!(windows) { ";" } else { ":" };
                let joined = match std::env::var("PYTHONPATH") {
                    Ok(old) if !old.is_empty() => format!("{}{sep}{old}", path.display()),
                    _ => path.display().to_string(),
                };
                cmd.env("PYTHONPATH", joined).current_dir(path);
            }
            if self.inner.cfg.debug {
                cmd.env("G4F_DEBUG", "1");
            }
            for (k, v) in &self.inner.cfg.env {
                cmd.env(k, v);
            }
            match cmd.spawn() {
                Ok(child) => {
                    spawned = Some(child);
                    break;
                }
                Err(e) => last_err = format!("{python}: {e}"),
            }
        }
        let mut child = spawned.ok_or(StartError::Spawn(last_err))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| StartError::Spawn("no stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| StartError::Spawn("no stdout".into()))?;
        let mut reader = BufReader::with_capacity(READ_BUFFER, stdout);
        let mut buf: Vec<u8> = Vec::with_capacity(8 * 1024);

        // Wait for the ready message.
        let ready = tokio::time::timeout(self.inner.cfg.startup_timeout, async {
            while read_line(&mut reader, &mut buf).await {
                if let Ok(msg) = serde_json::from_slice::<Incoming>(&buf) {
                    if msg.kind == "ready" {
                        return Ok(msg.data.unwrap_or(Value::Null));
                    }
                }
            }
            Err("worker exited during start-up (see stderr above)".to_string())
        })
        .await
        .map_err(|_| StartError::NotReady("timeout".into()))?
        .map_err(StartError::NotReady)?;
        *lock(&self.inner.info) = Some(ready);

        let generation = current + 1;
        self.inner.generation.store(generation, Ordering::SeqCst);

        let (tx, rx) = mpsc::unbounded_channel::<Vec<u8>>();
        tokio::spawn(write_loop(stdin, rx));
        *lock(&self.inner.sender) = Some((generation, tx));

        let pending = self.inner.pending.clone();
        let gen_counter = self.inner.generation.clone();
        tokio::spawn(async move {
            while read_line(&mut reader, &mut buf).await {
                let Ok(msg) = serde_json::from_slice::<Incoming>(&buf) else {
                    tracing::debug!("bridge: ignoring non-protocol line");
                    continue;
                };
                let event = match &*msg.kind {
                    "chunk" => msg.chunk.map(Event::Chunk),
                    "result" => Some(Event::Result(msg.data.unwrap_or(Value::Null))),
                    "error" => {
                        Some(Event::Error(msg.error.unwrap_or_else(|| {
                            BridgeError::new("Error", "unknown error")
                        })))
                    }
                    "end" => Some(Event::End),
                    _ => None,
                };
                let Some(event) = event else { continue };
                let mut map = lock(&pending);
                if matches!(event, Event::End) {
                    if let Some(tx) = map.remove(&msg.id) {
                        let _ = tx.send(event);
                    }
                } else if let Some(tx) = map.get(&msg.id) {
                    let _ = tx.send(event);
                }
            }
            // Worker died: fail everything in flight and force a restart.
            tracing::warn!(
                "provider bridge worker exited; it will be restarted on the next request"
            );
            let _ = gen_counter.compare_exchange(
                generation,
                generation + 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            );
            let mut map = lock(&pending);
            for (_, tx) in map.drain() {
                let _ = tx.send(Event::Error(BridgeError::new(
                    "WorkerCrashed",
                    "the Python provider worker exited unexpectedly",
                )));
                let _ = tx.send(Event::End);
            }
        });
        *guard = Some(Worker {
            _child: child,
            generation,
        });
        Ok(())
    }

    /// Writer for the running worker, starting (or restarting) it if needed.
    async fn sender(&self) -> Result<LineSender, BridgeError> {
        if let Some(tx) = self.current_sender() {
            return Ok(tx);
        }
        let mut guard = self.inner.worker.lock().await;
        self.ensure_worker(&mut guard)
            .await
            .map_err(|e| BridgeError::new("BridgeUnavailable", e.to_string()))?;
        self.current_sender()
            .ok_or_else(|| BridgeError::new("BridgeUnavailable", "worker is not running"))
    }

    fn mark_dead(&self, tx: &LineSender) {
        let mut slot = lock(&self.inner.sender);
        if let Some((generation, current)) = slot.as_ref() {
            if current.same_channel(tx) {
                let _ = self.inner.generation.compare_exchange(
                    *generation,
                    generation + 1,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                );
                *slot = None;
            }
        }
    }

    async fn send_line(&self, line: Vec<u8>) -> Result<(), BridgeError> {
        let tx = self.sender().await?;
        if tx.send(line).is_err() {
            self.mark_dead(&tx);
            return Err(BridgeError::new(
                "BridgeUnavailable",
                "the Python provider worker is not accepting requests",
            ));
        }
        Ok(())
    }

    /// Start a request and get a stream of events for it. Dropping the
    /// returned handle before it ended cancels the request in Python.
    pub async fn request(&self, op: &str, params: Value) -> Result<RequestHandle, BridgeError> {
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let line = encode_request(id, op, Some(&params))?;
        drop(params);
        let (tx, rx) = mpsc::unbounded_channel();
        lock(&self.inner.pending).insert(id, tx);
        if let Err(e) = self.send_line(line).await {
            lock(&self.inner.pending).remove(&id);
            return Err(e);
        }
        Ok(RequestHandle {
            id,
            rx,
            bridge: self.clone(),
            ended: false,
        })
    }

    /// Run a non-streaming op and return its result.
    pub async fn call(&self, op: &str, params: Value) -> Result<Value, BridgeError> {
        let mut handle = self.request(op, params).await?;
        let mut result = Value::Null;
        while let Some(event) = handle.next().await {
            match event {
                Event::Result(v) => result = v,
                Event::Error(e) => return Err(e),
                Event::End => break,
                Event::Chunk(_) => {}
            }
        }
        Ok(result)
    }

    fn cancel(&self, id: u64) {
        // Only an in-flight request on the running worker can be cancelled; if
        // the worker is gone there is nothing left to stop. This is a plain
        // channel send, so dropping a handle never spawns a task.
        if lock(&self.inner.pending).remove(&id).is_none() {
            return;
        }
        if let Some(tx) = self.current_sender() {
            if let Ok(line) = encode_request(id, "cancel", None) {
                let _ = tx.send(line);
            }
        }
    }
}

/// Stream of events for one request.
pub struct RequestHandle {
    id: u64,
    rx: mpsc::UnboundedReceiver<Event>,
    bridge: Bridge,
    ended: bool,
}

impl RequestHandle {
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Next event; None after End.
    pub async fn next(&mut self) -> Option<Event> {
        if self.ended {
            return None;
        }
        let event = self.rx.recv().await;
        match &event {
            None => {
                self.ended = true;
                Some(Event::End)
            }
            Some(Event::End) => {
                self.ended = true;
                event
            }
            _ => event,
        }
    }
}

impl Drop for RequestHandle {
    fn drop(&mut self) {
        if !self.ended {
            self.bridge.cancel(self.id);
        }
    }
}
