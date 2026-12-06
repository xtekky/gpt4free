//! Async bridge to the Python provider runtime.
//!
//! The providers (g4f/Provider, g4f/providers) are kept in Python. This crate
//! spawns one long-lived worker process (python/g4f_bridge_worker.py, embedded
//! in the binary) and multiplexes any number of concurrent requests over its
//! stdin/stdout using newline-delimited JSON. The worker is restarted on
//! demand if it dies, and in-flight requests get a clean error instead of
//! hanging forever.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use g4f_core::{BridgeError, RawChunk};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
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
struct Incoming {
    id: u64,
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    chunk: Option<RawChunk>,
    #[serde(default)]
    data: Option<Value>,
    #[serde(default)]
    error: Option<BridgeError>,
}

type Pending = Arc<StdMutex<HashMap<u64, mpsc::UnboundedSender<Event>>>>;

struct Worker {
    stdin: ChildStdin,
    _child: Child,
    generation: u64,
}

struct Inner {
    cfg: BridgeConfig,
    worker: Mutex<Option<Worker>>,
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

impl Bridge {
    pub fn new(cfg: BridgeConfig) -> Self {
        Self {
            inner: Arc::new(Inner {
                cfg,
                worker: Mutex::new(None),
                pending: Arc::new(StdMutex::new(HashMap::new())),
                next_id: AtomicU64::new(1),
                generation: Arc::new(AtomicU64::new(0)),
                info: StdMutex::new(None),
            }),
        }
    }

    /// Information sent by the worker on start-up (g4f version, python version).
    pub fn info(&self) -> Option<Value> {
        self.inner.info.lock().ok().and_then(|g| g.clone())
    }

    /// Start the worker now (otherwise it starts on the first request).
    pub async fn start(&self) -> Result<(), StartError> {
        let mut guard = self.inner.worker.lock().await;
        self.ensure_worker(&mut guard).await
    }

    pub async fn is_alive(&self) -> bool {
        let guard = self.inner.worker.lock().await;
        guard
            .as_ref()
            .is_some_and(|w| w.generation == self.inner.generation.load(Ordering::SeqCst))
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
        if guard.as_ref().is_some_and(|w| w.generation == current) {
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
        let mut lines = BufReader::new(stdout).lines();

        // Wait for the ready message.
        let ready = tokio::time::timeout(self.inner.cfg.startup_timeout, async {
            while let Some(line) = lines.next_line().await.map_err(|e| e.to_string())? {
                if let Ok(msg) = serde_json::from_str::<Incoming>(&line) {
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
        if let Ok(mut info) = self.inner.info.lock() {
            *info = Some(ready);
        }

        let generation = current + 1;
        self.inner.generation.store(generation, Ordering::SeqCst);
        let pending = self.inner.pending.clone();
        let gen_counter = self.inner.generation.clone();
        tokio::spawn(async move {
            while let Ok(Some(line)) = lines.next_line().await {
                let Ok(msg) = serde_json::from_str::<Incoming>(&line) else {
                    tracing::debug!("bridge: ignoring non-protocol line");
                    continue;
                };
                let event = match msg.kind.as_str() {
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
                let mut map = pending.lock().unwrap_or_else(|p| p.into_inner());
                let is_end = matches!(event, Event::End);
                if let Some(tx) = map.get(&msg.id) {
                    let _ = tx.send(event);
                }
                if is_end {
                    map.remove(&msg.id);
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
            let mut map = pending.lock().unwrap_or_else(|p| p.into_inner());
            for (_, tx) in map.drain() {
                let _ = tx.send(Event::Error(BridgeError::new(
                    "WorkerCrashed",
                    "the Python provider worker exited unexpectedly",
                )));
                let _ = tx.send(Event::End);
            }
        });
        // Bump again if the reader already marked a crash; store worker.
        *guard = Some(Worker {
            stdin,
            _child: child,
            generation,
        });
        Ok(())
    }

    async fn send_line(&self, msg: &Value) -> Result<(), BridgeError> {
        let mut guard = self.inner.worker.lock().await;
        self.ensure_worker(&mut guard)
            .await
            .map_err(|e| BridgeError::new("BridgeUnavailable", e.to_string()))?;
        let worker = guard.as_mut().expect("worker started");
        let mut line = serde_json::to_vec(msg)
            .map_err(|e| BridgeError::new("SerializationError", e.to_string()))?;
        line.push(b'\n');
        if let Err(e) = worker.stdin.write_all(&line).await {
            *guard = None;
            self.inner.generation.fetch_add(1, Ordering::SeqCst);
            return Err(BridgeError::new("BridgeUnavailable", e.to_string()));
        }
        let _ = worker.stdin.flush().await;
        Ok(())
    }

    /// Start a request and get a stream of events for it. Dropping the
    /// returned handle before it ended cancels the request in Python.
    pub async fn request(&self, op: &str, params: Value) -> Result<RequestHandle, BridgeError> {
        let id = self.inner.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::unbounded_channel();
        self.inner
            .pending
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id, tx);
        if let Err(e) = self
            .send_line(&json!({"id": id, "op": op, "params": params}))
            .await
        {
            self.inner
                .pending
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&id);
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
        self.inner
            .pending
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&id);
        let this = self.clone();
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn(async move {
                let _ = this.send_line(&json!({"id": id, "op": "cancel"})).await;
            });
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
