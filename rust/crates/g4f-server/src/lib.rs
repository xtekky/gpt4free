//! gpt4free HTTP server in Rust.
//!
//! Routes ported from g4f/api (FastAPI) and g4f/gui/server (Flask):
//!
//! | Route | Notes |
//! | --- | --- |
//! | GET /v1/models, /api/{provider}/models | cached for 5 minutes |
//! | GET /v1/providers, /v1/providers/{id} | |
//! | POST /v1/chat/completions (+ /api/{provider}/..., /raw/..., /custom/...) | SSE streaming |
//! | POST /v1/images/generations (+ /v1/images/generate, /v1/media/generate) | |
//! | GET/POST /backend-api/v2/* (models, providers, version, conversation) | web GUI backend |
//! | GET /media/*, /thumbnail/* | generated media |
//! | GET /, /chat/*, /dist/*, /*.html | web GUI (site itself is not rewritten) |
//! | everything else | optional proxy to a legacy Python server (--legacy-upstream) |

pub mod config;
pub mod error;
mod routes;
mod web;

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex as StdMutex, MutexGuard};
use std::time::{Duration, Instant};

use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use g4f_bridge::Bridge;
use serde_json::{json, Value};
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

pub use config::ServerConfig;

/// Lock a std mutex, ignoring poisoning (the data is always left consistent).
pub(crate) fn lock<T>(m: &StdMutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Small TTL cache for expensive provider calls.
///
/// * Values are shared (`Arc`), so a hit never deep-copies large model lists.
/// * Finished JSON responses can be cached as bytes next to the value they were
///   built from, so hot list endpoints skip both the transform and serde.
/// * Misses are single-flight: concurrent requests for the same cold key wait
///   for one provider call instead of all hitting the Python worker.
///
/// All locks are plain mutexes held for a few instructions (never across
/// `.await`), which is cheaper than an async mutex on the request path.
#[derive(Default)]
pub(crate) struct TtlCache {
    entries: StdMutex<HashMap<String, (Instant, Arc<Value>)>>,
    responses: StdMutex<HashMap<String, (Instant, Bytes)>>,
    inflight: StdMutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl TtlCache {
    const MAX_ENTRIES: usize = 512;

    pub fn get(&self, key: &str, ttl: Duration) -> Option<(Instant, Arc<Value>)> {
        lock(&self.entries)
            .get(key)
            .filter(|(at, _)| at.elapsed() < ttl)
            .map(|(at, v)| (*at, v.clone()))
    }

    pub fn put(&self, key: &str, value: Arc<Value>) -> Instant {
        let now = Instant::now();
        let mut map = lock(&self.entries);
        if map.len() > Self::MAX_ENTRIES {
            map.retain(|_, (at, _)| at.elapsed() < Duration::from_secs(600));
        }
        map.insert(key.to_string(), (now, value));
        now
    }

    /// Cached response bytes; valid only while the value they were built from
    /// (inserted at the same instant) is fresh.
    pub fn response(&self, key: &str, ttl: Duration) -> Option<Bytes> {
        let source = lock(&self.entries).get(key).map(|(at, _)| *at)?;
        lock(&self.responses)
            .get(key)
            .filter(|(at, _)| *at == source && at.elapsed() < ttl)
            .map(|(_, b)| b.clone())
    }

    pub fn put_response(&self, key: &str, source: Instant, body: Bytes) {
        let mut map = lock(&self.responses);
        if map.len() > Self::MAX_ENTRIES {
            map.retain(|_, (at, _)| at.elapsed() < Duration::from_secs(600));
        }
        map.insert(key.to_string(), (source, body));
    }

    /// Per-key lock used to make cache fills single-flight.
    pub fn fill_lock(&self, key: &str) -> Arc<tokio::sync::Mutex<()>> {
        lock(&self.inflight)
            .entry(key.to_string())
            .or_default()
            .clone()
    }

    /// Forget the fill lock once nobody else is waiting on it, so keys taken
    /// from request paths cannot grow the map without bound.
    pub fn release_fill_lock(&self, key: &str, held: &Arc<tokio::sync::Mutex<()>>) {
        let mut map = lock(&self.inflight);
        if Arc::strong_count(held) <= 2 {
            map.remove(key);
        }
    }
}

/// Conversation state kept for clients that send conversation_id instead of
/// the full conversation object (bounded, oldest entries are evicted).
type ConversationMap = HashMap<String, HashMap<String, Value>>;

#[derive(Default)]
pub(crate) struct ConversationStore {
    inner: StdMutex<(ConversationMap, std::collections::VecDeque<String>)>,
}

impl ConversationStore {
    const MAX: usize = 2048;

    pub async fn get(&self, id: &str, provider: &str) -> Option<Value> {
        lock(&self.inner)
            .0
            .get(id)
            .and_then(|m| m.get(provider))
            .cloned()
    }

    pub async fn put(&self, id: &str, provider: &str, value: Value) {
        let mut guard = lock(&self.inner);
        let (map, order) = &mut *guard;
        if !map.contains_key(id) {
            order.push_back(id.to_string());
            while order.len() > Self::MAX {
                if let Some(old) = order.pop_front() {
                    map.remove(&old);
                }
            }
        }
        map.entry(id.to_string())
            .or_default()
            .insert(provider.to_string(), value);
    }
}

/// Bounded incoming/outgoing request log for `GET /api/logs`.
#[derive(Default)]
pub(crate) struct RequestLog {
    inner: StdMutex<(VecDeque<Value>, u64)>,
}

impl RequestLog {
    const MAX: usize = 250;

    pub async fn push(&self, mut entry: Value) {
        let mut guard = lock(&self.inner);
        guard.1 += 1;
        entry["id"] = json!(guard.1);
        guard.0.push_back(entry);
        while guard.0.len() > Self::MAX {
            guard.0.pop_front();
        }
    }

    pub async fn snapshot(&self, limit: usize, offset: usize) -> (u64, Vec<Value>) {
        let guard = lock(&self.inner);
        let total = guard.0.len();
        let start = total.saturating_sub(limit.saturating_add(offset));
        let end = total.saturating_sub(offset);
        let entries = guard
            .0
            .iter()
            .skip(start)
            .take(end.saturating_sub(start))
            .rev()
            .cloned()
            .collect();
        (total as u64, entries)
    }

    pub async fn body(&self, id: u64) -> Option<Value> {
        let guard = lock(&self.inner);
        guard
            .0
            .iter()
            .rev()
            .find(|entry| entry.get("id").and_then(Value::as_u64) == Some(id))
            .and_then(|entry| entry.get("request_body").cloned())
    }

    pub async fn clear(&self) {
        let mut guard = lock(&self.inner);
        guard.0.clear();
    }
}

pub struct AppState {
    pub cfg: ServerConfig,
    pub bridge: Bridge,
    pub http: reqwest::Client,
    pub(crate) cache: TtlCache,
    pub(crate) conversations: ConversationStore,
    pub(crate) media_dir: tokio::sync::OnceCell<std::path::PathBuf>,
    pub(crate) logs: RequestLog,
}

pub type SharedState = Arc<AppState>;

impl AppState {
    pub fn new(cfg: ServerConfig, bridge: Bridge) -> SharedState {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(120))
            .user_agent(concat!("g4f-rs/", env!("CARGO_PKG_VERSION")))
            .build()
            .expect("http client");
        Arc::new(Self {
            cfg,
            bridge,
            http,
            cache: TtlCache::default(),
            conversations: ConversationStore::default(),
            media_dir: tokio::sync::OnceCell::new(),
            logs: RequestLog::default(),
        })
    }

    /// Directory with generated media (asks the Python side once).
    pub(crate) async fn media_dir(&self) -> std::path::PathBuf {
        if let Some(dir) = &self.cfg.media_dir {
            return dir.clone();
        }
        self.media_dir
            .get_or_init(|| async {
                match self.bridge.call("media_dir", Value::Null).await {
                    Ok(v) => v["media_dir"]
                        .as_str()
                        .map(std::path::PathBuf::from)
                        .unwrap_or_else(|| config::config_dir().join("media")),
                    Err(_) => config::config_dir().join("media"),
                }
            })
            .await
            .clone()
    }
}

/// Constant-time string comparison for API keys.
fn secure_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut diff = (a.len() ^ b.len()) as u8;
    for i in 0..a.len().max(b.len()) {
        diff |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0);
    }
    diff == 0
}

/// Bearer token from Authorization or x-api-key / g4f-api-key headers.
pub(crate) fn request_token(headers: &HeaderMap) -> Option<String> {
    if let Some(v) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        let v = v.trim();
        let token = v
            .strip_prefix("Bearer ")
            .or_else(|| v.strip_prefix("bearer "))
            .unwrap_or(v)
            .trim();
        if !token.is_empty() {
            return Some(token.to_string());
        }
    }
    ["x-api-key", "g4f-api-key"]
        .iter()
        .find_map(|h| {
            headers
                .get(*h)
                .and_then(|v| v.to_str().ok())
                .map(|s| s.trim().to_string())
        })
        .filter(|s| !s.is_empty())
}

async fn auth(State(st): State<SharedState>, req: Request, next: Next) -> Response {
    if let Some(key) = &st.cfg.api_key {
        let path = req.uri().path();
        let protected = path.starts_with("/v1/")
            || path.starts_with("/api/")
            || path.starts_with("/raw/")
            || path.starts_with("/custom/");
        if protected && req.method() != axum::http::Method::OPTIONS {
            match request_token(req.headers()) {
                Some(token) if secure_eq(&token, key) => {}
                Some(_) => return error::ApiError::new(403, "Invalid G4F API key").into_response(),
                None => return error::ApiError::new(401, "G4F API key required").into_response(),
            }
        }
    }
    next.run(req).await
}

async fn log_requests(State(st): State<SharedState>, req: Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    // The log viewer itself and static assets would drown out real requests.
    if path.starts_with("/media/")
        || path.starts_with("/thumbnail/")
        || path.starts_with("/images/")
        || path == "/api/logs"
        || path.starts_with("/api/logs/")
        || path == "/logs"
        || path.starts_with("/dist/")
        || path.starts_with("/chat/")
    {
        return next.run(req).await;
    }
    let method = req.method().as_str().to_string();
    let query = req.uri().query().map(String::from);
    let user = req
        .headers()
        .get("x-user")
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty())
        .map(String::from);
    let started = Instant::now();
    let response = next.run(req).await;
    let duration_ms = started.elapsed().as_millis() as u64;
    let status = response.status().as_u16();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let streaming = content_type.contains("text/event-stream");
    let entry = serde_json::json!({
        "timestamp": chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        "method": method,
        "path": path,
        "query": query,
        "status": status,
        "duration_ms": duration_ms,
        "user": user,
        "direction": "incoming",
        "streaming": streaming,
        "request_body": Value::Null,
        "response_body": Value::Null,
    });
    st.logs.push(entry).await;
    response
}

async fn health(State(st): State<SharedState>) -> impl IntoResponse {
    let alive = st.bridge.is_alive().await;
    axum::Json(serde_json::json!({
        "status": "ok",
        "server": concat!("g4f-rs/", env!("CARGO_PKG_VERSION")),
        "provider_worker": if alive { "running" } else { "idle" },
        "worker": st.bridge.info(),
    }))
}

/// Build the full router.
pub fn router(st: SharedState) -> Router {
    let api = Router::new()
        .route("/v1", get(routes::v1_landing))
        .route("/v1/models", get(routes::models))
        .route(
            "/v1/models/{model}",
            get(routes::model_info).post(routes::model_info),
        )
        .route("/api/{provider}/models", get(routes::provider_models))
        .route("/api/{provider}/quota", get(routes::provider_quota))
        .route("/api/{provider}/health", get(routes::provider_health))
        .route("/v1/providers", get(routes::providers))
        .route("/v1/providers/{provider}", get(routes::provider_detail))
        .route("/v1/chat/completions", post(routes::chat))
        .route("/v1/responses", post(routes::responses))
        .route(
            "/api/{provider}/responses",
            post(routes::responses_provider),
        )
        .route("/v1/messages", post(routes::messages))
        .route("/api/{provider}/messages", post(routes::messages_provider))
        .route(
            "/v1/audio/transcriptions",
            post(routes::audio_transcriptions),
        )
        .route(
            "/api/{provider}/audio/transcriptions",
            post(routes::audio_transcriptions_provider),
        )
        .route("/api/markitdown", post(routes::markitdown_upload))
        .route("/v1/audio/speech", post(routes::audio_speech))
        .route(
            "/api/{provider}/audio/speech",
            post(routes::audio_speech_provider),
        )
        .route("/v1/upload_cookies", post(routes::upload_cookies))
        .route("/screenshot", get(routes::screenshot))
        .route("/screenshot/{*name}", get(routes::screenshot_named))
        .route("/images/{*name}", get(routes::media))
        .route("/text/{*url}", get(routes::text_url))
        .route("/markitdown/{*url}", get(routes::markitdown_url))
        .route("/logs", get(routes::logs_html))
        .route(
            "/api/logs",
            get(routes::logs_get).delete(routes::logs_clear),
        )
        .route("/api/logs/{id}/request-body", get(routes::logs_body))
        .route("/mcp", get(routes::mcp_info).post(routes::mcp_handle))
        .route("/pa/providers", get(routes::pa_providers))
        .route("/pa/providers/{id}", get(routes::pa_provider))
        .route("/pa/files/{*path}", get(routes::pa_file))
        .route(
            "/v1/secret/conversations",
            get(routes::secret_list).post(routes::secret_save),
        )
        .route("/v1/secret/conversations/sync", post(routes::secret_sync))
        .route(
            "/v1/secret/conversations/{id}",
            get(routes::secret_get).delete(routes::secret_delete),
        )
        .route("/v1/secret/request", post(routes::secret_request_create))
        .route("/v1/secret/requests", get(routes::secret_requests))
        .route(
            "/v1/secret/request/confirm",
            post(routes::secret_request_confirm),
        )
        .route(
            "/v1/secret/request/{id}",
            get(routes::secret_request_poll).delete(routes::secret_request_delete),
        )
        .route(
            "/api/{provider}/chat/completions",
            post(routes::chat_provider),
        )
        .route(
            "/api/{provider}/{model}/chat/completions",
            post(routes::chat_provider_model),
        )
        .route("/raw/{provider}/chat/completions", post(routes::chat_raw))
        .route(
            "/custom/{provider}/chat/completions",
            post(routes::chat_custom),
        )
        .route("/v1/images/generations", post(routes::images))
        .route("/v1/images/generate", post(routes::images))
        .route("/v1/media/generate", post(routes::images))
        .route(
            "/api/{provider}/images/generations",
            post(routes::images_provider),
        )
        .route("/backend-api/v2/version", get(routes::gui_version))
        .route("/backend-api/v2/models", get(routes::gui_models))
        .route(
            "/backend-api/v2/models/{provider}",
            get(routes::gui_provider_models),
        )
        .route("/backend-api/v2/providers", get(routes::gui_providers))
        .route(
            "/backend-api/v2/conversation",
            post(routes::gui_conversation),
        )
        .route("/media/{*name}", get(routes::media))
        .route("/thumbnail/{*name}", get(routes::media))
        .route("/health", get(health))
        .route("/healthz", get(health))
        .route("/openapi.json", get(routes::openapi))
        .route("/docs", get(routes::docs))
        .route("/api-docs", get(routes::docs))
        .route("/redoc", get(routes::redoc));

    let api = if st.cfg.gui {
        api.merge(web::router())
    } else {
        api.route("/", get(routes::v1_landing))
    };

    api.fallback(routes::fallback)
        .layer(middleware::from_fn_with_state(st.clone(), auth))
        .layer(middleware::from_fn_with_state(st.clone(), log_requests))
        .layer(DefaultBodyLimit::max(st.cfg.max_body_bytes))
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(st)
}

/// Run the server until Ctrl-C / SIGTERM.
pub async fn serve(cfg: ServerConfig, bridge: Bridge) -> anyhow::Result<()> {
    let bind = cfg.bind;
    let st = AppState::new(cfg, bridge.clone());
    // Warm up the Python worker in the background so the first request is fast.
    let worker_cfg = st.cfg.clone();
    tokio::spawn(async move {
        if let Err(e) = bridge.start().await {
            tracing::error!("provider worker failed to start: {e}");
            return;
        }
        let params = json!({
            "ignore_cookie_files": worker_cfg.ignore_cookie_files,
            "cookies_dir": worker_cfg.cookies_dir.as_ref().map(|p| p.display().to_string()),
            "media_provider": worker_cfg.default_media_provider,
        });
        if let Err(e) = bridge.call("configure", params).await {
            tracing::warn!("provider worker configuration failed: {e}");
        }
    });
    let app = router(st);
    let listener = tokio::net::TcpListener::bind(bind).await?;
    tracing::info!("g4f-rs listening on http://{}", listener.local_addr()?);
    // Streamed tokens are tiny writes: disable Nagle so they are sent at once
    // instead of waiting for the previous segment's ACK (up to ~40 ms each).
    let listener = axum::serve::ListenerExt::tap_io(listener, |tcp| {
        let _ = tcp.set_nodelay(true);
    });
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown_signal())
    .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            s.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! { _ = ctrl_c => {}, _ = term => {} }
}

pub(crate) fn status(code: u16) -> StatusCode {
    StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_eq() {
        assert!(secure_eq("abc", "abc"));
        assert!(!secure_eq("abc", "abd"));
        assert!(!secure_eq("abc", "abcd"));
        assert!(!secure_eq("", "a"));
    }

    #[test]
    fn ttl_cache_values_and_responses() {
        let cache = TtlCache::default();
        let ttl = Duration::from_secs(60);
        assert!(cache.get("k", ttl).is_none());
        assert!(cache.response("k", ttl).is_none());
        let at = cache.put("k", Arc::new(json!({"a": 1})));
        let (hit_at, v) = cache.get("k", ttl).unwrap();
        assert_eq!(hit_at, at);
        assert_eq!(v["a"], 1);
        cache.put_response("k", at, Bytes::from_static(b"{}"));
        assert_eq!(cache.response("k", ttl).as_deref(), Some(&b"{}"[..]));
        // A refreshed value invalidates responses built from the old one.
        cache.put("k", Arc::new(json!({"a": 2})));
        assert!(cache.response("k", ttl).is_none());
        // Expired entries are not returned.
        assert!(cache.get("k", Duration::ZERO).is_none());
    }

    #[tokio::test]
    async fn fill_locks_are_released() {
        let cache = TtlCache::default();
        let fill = cache.fill_lock("x");
        {
            let _g = fill.lock().await;
        }
        cache.release_fill_lock("x", &fill);
        assert!(lock(&cache.inflight).is_empty());
        // Kept while someone else still waits on it.
        let a = cache.fill_lock("y");
        let b = cache.fill_lock("y");
        cache.release_fill_lock("y", &a);
        assert_eq!(lock(&cache.inflight).len(), 1);
        drop(a);
        cache.release_fill_lock("y", &b);
        assert!(lock(&cache.inflight).is_empty());
    }

    #[test]
    fn token_extraction() {
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, "Bearer  secret ".parse().unwrap());
        assert_eq!(request_token(&h).as_deref(), Some("secret"));
        let mut h = HeaderMap::new();
        h.insert("x-api-key", "k".parse().unwrap());
        assert_eq!(request_token(&h).as_deref(), Some("k"));
    }
}
