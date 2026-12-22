//! Request handlers.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Multipart, Path, Query, Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::Json;
use base64::Engine;
use g4f_bridge::Event;
use g4f_core::gui::{sse_frame, GuiOut, GuiStream};
use g4f_core::{BridgeError, CompletionBuilder, CompletionOptions};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::error::{ApiError, ApiResult};
use crate::{request_token, status, SharedState};

const MODELS_TTL: Duration = Duration::from_secs(300);
const PROVIDERS_TTL: Duration = Duration::from_secs(30);

pub const V1_LANDING: &str = r#"<!doctype html><html><head><meta charset="utf-8"><title>g4f-rs API</title>
<style>body{font-family:system-ui;background:#0b0d12;color:#e6e6e6;display:grid;place-items:center;min-height:100vh;margin:0}
a{color:#7aa2ff}main{max-width:640px;padding:32px}code{background:#1a1e29;padding:2px 6px;border-radius:6px}</style></head>
<body><main><h1>gpt4free API (Rust)</h1><p>OpenAI-compatible endpoints:</p><ul>
<li><code>GET /v1/models</code></li><li><code>GET /v1/providers</code></li>
<li><code>POST /v1/chat/completions</code></li><li><code>POST /v1/images/generations</code></li></ul>
<p><a href="/chat/">Open the chat GUI</a></p></main></body></html>"#;

pub async fn v1_landing() -> Html<&'static str> {
    Html(V1_LANDING)
}

pub async fn openapi() -> Json<Value> {
    let mut paths = Map::new();
    for (path, method) in [
        ("/v1/models", "get"),
        ("/api/{provider}/models", "get"),
        ("/v1/providers", "get"),
        ("/v1/providers/{provider}", "get"),
        ("/v1/chat/completions", "post"),
        ("/api/{provider}/chat/completions", "post"),
        ("/v1/responses", "post"),
        ("/v1/messages", "post"),
        ("/v1/images/generations", "post"),
        ("/v1/audio/transcriptions", "post"),
        ("/v1/audio/speech", "post"),
        ("/v1/upload_cookies", "post"),
        ("/mcp", "post"),
        ("/api/logs", "get"),
        ("/health", "get"),
    ] {
        let entry = paths.entry(path.to_string()).or_insert_with(|| json!({}));
        if let Some(object) = entry.as_object_mut() {
            object.insert(
                method.to_string(),
                json!({"responses": {"200": {"description": "OK"}}}),
            );
        }
    }
    Json(json!({
        "openapi": "3.1.0",
        "info": {
            "title": "gpt4free",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "OpenAI-compatible, Responses, Anthropic Messages and media API",
        },
        "paths": paths,
    }))
}

pub async fn docs() -> Html<&'static str> {
    Html(
        r#"<!doctype html><html><head><meta charset="utf-8"><title>g4f API docs</title>
<link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css">
</head><body><div id="swagger-ui"></div>
<script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
<script>SwaggerUIBundle({url:'/openapi.json',dom_id:'#swagger-ui'});</script>
</body></html>"#,
    )
}

pub async fn redoc() -> Html<&'static str> {
    Html(
        r#"<!doctype html><html><head><meta charset="utf-8"><title>g4f API docs</title>
</head><body><redoc spec-url="/openapi.json"></redoc>
<script src="https://cdn.redoc.ly/redoc/latest/bundles/redoc.standalone.js"></script>
</body></html>"#,
    )
}

fn bridge_err(e: BridgeError) -> ApiError {
    ApiError::from_bridge(&e, None, None)
}

// --------------------------------------------------------------------------
// Models & providers
// --------------------------------------------------------------------------

/// Cached bridge call (single-flight on misses). Returns the value and the
/// instant it was stored, which keys derived response caches.
async fn cached_entry(
    st: &SharedState,
    key: &str,
    ttl: Duration,
    op: &str,
    params: Value,
) -> Result<(std::time::Instant, Arc<Value>), BridgeError> {
    if let Some(hit) = st.cache.get(key, ttl) {
        return Ok(hit);
    }
    let fill = st.cache.fill_lock(key);
    let result = {
        let _guard = fill.lock().await;
        match st.cache.get(key, ttl) {
            Some(hit) => Ok(hit),
            None => match st.bridge.call(op, params).await {
                Ok(v) => {
                    let v = Arc::new(v);
                    Ok((st.cache.put(key, v.clone()), v))
                }
                Err(e) => Err(e),
            },
        }
    };
    st.cache.release_fill_lock(key, &fill);
    result
}

async fn cached(
    st: &SharedState,
    key: &str,
    ttl: Duration,
    op: &str,
    params: Value,
) -> ApiResult<Arc<Value>> {
    cached_entry(st, key, ttl, op, params)
        .await
        .map(|(_, v)| v)
        .map_err(bridge_err)
}

/// JSON response from pre-serialised bytes.
fn json_bytes(body: Bytes) -> Response {
    (
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        )],
        body,
    )
        .into_response()
}

/// Serialise a JSON value straight to `Bytes`.
fn to_bytes(value: &Value) -> Bytes {
    Bytes::from(serde_json::to_vec(value).unwrap_or_else(|_| b"null".to_vec()))
}

/// A cached list endpoint: the transformed and serialised response is cached
/// next to the provider data, so hits are a map lookup and a refcount bump.
async fn cached_response(
    st: &SharedState,
    key: &str,
    response_key: &str,
    ttl: Duration,
    op: &str,
    build: impl FnOnce(&Value) -> Value,
) -> ApiResult<Response> {
    if let Some(body) = st.cache.response(response_key, ttl) {
        return Ok(json_bytes(body));
    }
    let (at, v) = cached_entry(st, key, ttl, op, json!({}))
        .await
        .map_err(bridge_err)?;
    let body = to_bytes(&build(&v));
    st.cache.put_response(response_key, at, body.clone());
    Ok(json_bytes(body))
}

fn model_id(m: &Value) -> Option<String> {
    match m {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => o.get("id").and_then(Value::as_str).map(String::from),
        _ => None,
    }
}

pub async fn models(State(st): State<SharedState>) -> ApiResult<Response> {
    cached_response(&st, "models", "models", MODELS_TTL, "models", build_models).await
}

fn build_models(v: &Value) -> Value {
    let data: Vec<Value> = v["models"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|m| {
                    let id = model_id(m)?;
                    let tags = m.get("tags").cloned().unwrap_or(json!([]));
                    Some(json!({"id": id, "object": "model", "created": 0, "owned_by": "", "tags": tags}))
                })
                .collect()
        })
        .unwrap_or_default();
    json!({"object": "list", "data": data})
}

pub async fn provider_models(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let api_key = if st.cfg.api_key.is_none() {
        request_token(&headers).filter(|k| k.len() > 8)
    } else {
        None
    };
    let v = st
        .bridge
        .call(
            "models",
            json!({"provider": provider, "api_key": api_key, "refresh": true}),
        )
        .await
        .map_err(bridge_err)?;
    let owner = v["provider"].as_str().unwrap_or(&provider).to_string();
    let data: Vec<Value> = v["models"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|m| {
                    let id = model_id(m)?;
                    let mut out = m.as_object().cloned().unwrap_or_default();
                    let tags = out.get("tags").cloned().unwrap_or(json!([]));
                    let is_image = tags
                        .as_array()
                        .is_some_and(|t| t.iter().any(|x| x == "image"));
                    out.insert("id".into(), Value::String(id));
                    out.insert("object".into(), json!("model"));
                    out.insert("created".into(), json!(0));
                    out.insert("owned_by".into(), Value::String(owner.clone()));
                    out.insert(
                        "type".into(),
                        json!(if is_image { "image" } else { "chat" }),
                    );
                    out.insert(
                        "count".into(),
                        out.get("count")
                            .cloned()
                            .filter(|c| !c.is_null())
                            .unwrap_or(json!(0)),
                    );
                    out.remove("default");
                    Some(Value::Object(out))
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(Json(json!({"object": "list", "data": data})))
}

pub async fn providers(State(st): State<SharedState>) -> ApiResult<Response> {
    cached_response(
        &st,
        "providers",
        "providers:v1",
        PROVIDERS_TTL,
        "providers",
        build_providers,
    )
    .await
}

fn build_providers(v: &Value) -> Value {
    let list: Vec<Value> = v
        .as_array()
        .map(|a| {
            a.iter()
                .filter(|p| p["name"] != "AnyProvider")
                .map(|p| json!({"id": p["name"], "object": "provider", "created": 0, "url": p["url"], "label": p["label"]}))
                .collect()
        })
        .unwrap_or_default();
    Value::Array(list)
}

pub async fn provider_detail(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
) -> ApiResult<Json<Value>> {
    let v = st
        .bridge
        .call("provider_detail", json!({"provider": provider}))
        .await
        .map_err(|e| {
            if e.is("ProviderNotFoundError") {
                ApiError::new(404, format!("Provider not found: {provider}"))
            } else {
                bridge_err(e)
            }
        })?;
    Ok(Json(v))
}

// --------------------------------------------------------------------------
// Chat completions
// --------------------------------------------------------------------------

#[derive(Default)]
struct Route {
    provider: Option<String>,
    model: Option<String>,
    raw: bool,
}

pub async fn chat(State(st): State<SharedState>, headers: HeaderMap, body: Bytes) -> Response {
    chat_impl(st, headers, body, Route::default()).await
}

pub async fn chat_provider(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    chat_impl(
        st,
        headers,
        body,
        Route {
            provider: Some(provider),
            ..Default::default()
        },
    )
    .await
}

pub async fn chat_provider_model(
    State(st): State<SharedState>,
    Path((provider, model)): Path<(String, String)>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    chat_impl(
        st,
        headers,
        body,
        Route {
            provider: Some(provider),
            model: Some(model),
            raw: false,
        },
    )
    .await
}

pub async fn chat_raw(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    chat_impl(
        st,
        headers,
        body,
        Route {
            provider: Some(provider),
            raw: true,
            ..Default::default()
        },
    )
    .await
}

pub async fn chat_custom(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    chat_impl(
        st,
        headers,
        body,
        Route {
            provider: Some(format!("custom:{provider}")),
            ..Default::default()
        },
    )
    .await
}

fn parse_object(body: &[u8]) -> ApiResult<Map<String, Value>> {
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(m)) => Ok(m),
        Ok(_) => Err(ApiError::new(422, "Request body must be a JSON object")),
        Err(e) => Err(ApiError::new(422, format!("Invalid JSON: {e}"))),
    }
}

fn is_media_source(v: &Value) -> bool {
    v.as_str().is_some_and(|s| {
        s.starts_with("data:") || s.starts_with("https://") || s.starts_with("http://")
    })
}

/// Validate and normalise a chat request into bridge parameters.
async fn prepare_chat(
    st: &SharedState,
    headers: &HeaderMap,
    mut body: Map<String, Value>,
    route: &Route,
) -> ApiResult<(
    Map<String, Value>,
    CompletionOptions,
    Option<String>,
    String,
)> {
    match body.get("messages") {
        Some(Value::Array(a)) if !a.is_empty() => {}
        Some(Value::String(s)) if !s.is_empty() => {
            let s = s.clone();
            body.insert("messages".into(), json!([{"role": "user", "content": s}]));
        }
        _ => return Err(ApiError::new(422, "\"messages\" must be a non-empty array")),
    }
    if let Some(p) = &route.provider {
        body.insert("provider".into(), Value::String(p.clone()));
    }
    if let Some(m) = &route.model {
        body.insert("model".into(), Value::String(m.clone()));
    }
    if body
        .get("provider")
        .is_none_or(|p| p.as_str().is_none_or(|p| p.is_empty()))
    {
        match &st.cfg.default_provider {
            Some(p) => body.insert("provider".into(), Value::String(p.clone())),
            None => body.remove("provider"),
        };
    }
    if body
        .get("model")
        .is_none_or(|m| m.as_str().is_none_or(|m| m.is_empty()))
    {
        if let Some(m) = &st.cfg.default_model {
            body.insert("model".into(), Value::String(m.clone()));
        }
    }
    // image / images -> media (data URIs or URLs only)
    if let Some(image) = body.remove("image").filter(|v| !v.is_null()) {
        if !is_media_source(&image) {
            return Err(ApiError::new(
                422,
                "The image you send must be a data URI. Example: data:image/jpeg;base64,...",
            ));
        }
        let name = body.remove("image_name").unwrap_or(Value::Null);
        body.insert("media".into(), json!([[image, name]]));
    }
    if let Some(images) = body.remove("images").filter(|v| !v.is_null()) {
        body.entry("media").or_insert(images);
    }
    if let Some(media) = body.get("media") {
        let ok = media.as_array().is_some_and(|items| {
            items.iter().all(|item| match item {
                Value::Array(pair) => pair.first().is_some_and(is_media_source),
                other => is_media_source(other),
            })
        });
        if !ok {
            return Err(ApiError::new(
                422,
                r#"The media you send must be a data URIs. Example: {"media": [["data:image/jpeg;base64,...", "filename.jpg"]]}"#,
            ));
        }
        let normalised: Vec<Value> = media
            .as_array()
            .into_iter()
            .flatten()
            .map(|item| {
                if item.is_array() {
                    item.clone()
                } else {
                    json!([item, null])
                }
            })
            .collect();
        body.insert("media".into(), Value::Array(normalised));
    }
    // Provider API key from the Authorization header when the server itself is open.
    if st.cfg.api_key.is_none() && !body.contains_key("api_key") {
        if let Some(token) = request_token(headers).filter(|t| t.len() > 8) {
            body.insert("api_key".into(), Value::String(token));
        }
    }
    if let Some(user) = headers.get("x-user").and_then(|v| v.to_str().ok()) {
        body.insert("user".into(), Value::String(user.into()));
    }
    if !body.contains_key("proxy") {
        if let Some(p) = &st.cfg.proxy {
            body.insert("proxy".into(), Value::String(p.clone()));
        }
    }
    body.entry("timeout").or_insert(json!(st.cfg.timeout));
    if !st.cfg.ignored_providers.is_empty() {
        body.entry("ignored")
            .or_insert(json!(st.cfg.ignored_providers));
    }
    let conversation_id = body
        .remove("conversation_id")
        .and_then(|v| v.as_str().map(String::from));
    let provider_key = body
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or("AnyProvider")
        .to_string();
    if body.get("conversation").is_none_or(Value::is_null) {
        body.remove("conversation");
        if let Some(id) = &conversation_id {
            if let Some(c) = st.conversations.get(id, &provider_key).await {
                body.insert("conversation".into(), c);
            }
        }
    }
    if route.raw {
        body.insert("raw".into(), json!(true));
    }
    let opts = CompletionOptions::from_map(&body);
    Ok((body, opts, conversation_id, provider_key))
}

fn sse(data: &Value) -> Bytes {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"data: ");
    if serde_json::to_writer(&mut out, data).is_err() {
        out.extend_from_slice(b"null");
    }
    out.extend_from_slice(b"\n\n");
    Bytes::from(out)
}

fn apply_headers(resp: &mut Response, extra: &[(String, String)]) {
    const SKIP: &[&str] = &[
        "content-length",
        "content-type",
        "content-encoding",
        "transfer-encoding",
        "connection",
        "set-cookie",
        "keep-alive",
    ];
    for (k, v) in extra {
        if SKIP.contains(&k.to_ascii_lowercase().as_str()) {
            continue;
        }
        if let (Ok(name), Ok(value)) = (HeaderName::try_from(k.as_str()), HeaderValue::from_str(v))
        {
            resp.headers_mut().insert(name, value);
        }
    }
}

async fn chat_impl(st: SharedState, headers: HeaderMap, body: Bytes, route: Route) -> Response {
    let body = match parse_object(&body) {
        Ok(b) => b,
        Err(e) => return e.into_response(),
    };
    let (params, opts, conversation_id, provider_key) =
        match prepare_chat(&st, &headers, body, &route).await {
            Ok(v) => v,
            Err(e) => return e.into_response(),
        };
    let model = opts.model.clone();
    let stream = opts.stream;
    let idle = Duration::from_secs(
        params
            .get("stream_timeout")
            .and_then(Value::as_u64)
            .filter(|t| *t > 0)
            .unwrap_or(st.cfg.stream_timeout),
    );
    let total = Duration::from_secs(
        params
            .get("timeout")
            .and_then(Value::as_u64)
            .filter(|t| *t > 0)
            .unwrap_or(st.cfg.timeout),
    );
    let mut builder = CompletionBuilder::new(opts);
    let mut handle = match st.bridge.request("chat", Value::Object(params)).await {
        Ok(h) => h,
        Err(e) => {
            return ApiError::from_bridge(&e, Some(&model), Some(&provider_key)).into_response()
        }
    };
    let started = tokio::time::Instant::now();
    let raw = route.raw;

    // Phase 1: wait for the first visible output (so errors get a real HTTP status).
    let mut first: Vec<Value> = Vec::new();
    let mut ended = false;
    loop {
        let wait = if stream {
            idle
        } else {
            total.saturating_sub(started.elapsed())
        };
        let event = match tokio::time::timeout(wait, handle.next()).await {
            Ok(Some(ev)) => ev,
            Ok(None) => {
                ended = true;
                break;
            }
            Err(_) => {
                return ApiError::new(504, "TimeoutError: the provider did not respond in time")
                    .into_response()
            }
        };
        match event {
            Event::Chunk(chunk) => {
                if raw && chunk.is("JsonResponse") {
                    first.push(chunk.data().clone());
                    if stream {
                        break;
                    }
                    continue;
                }
                let out = builder.push(chunk);
                if stream && !out.is_empty() {
                    first = out;
                    break;
                }
                if builder.is_done() {
                    break;
                }
            }
            Event::Error(e) => {
                return ApiError::from_bridge(
                    &e,
                    Some(&model),
                    Some(builder.provider().unwrap_or(&provider_key)),
                )
                .into_response();
            }
            Event::End => {
                ended = true;
                break;
            }
            Event::Result(_) => {}
        }
    }

    if !stream {
        drop(handle);
        if let (Some(id), Some(c)) = (&conversation_id, builder.conversation()) {
            st.conversations.put(id, &provider_key, c.clone()).await;
        }
        if raw {
            if let Some(first) = first.into_iter().next() {
                return Json(first).into_response();
            }
        }
        let mut resp = Json(builder.finish().remove(0)).into_response();
        apply_headers(&mut resp, builder.headers());
        return resp;
    }

    // Phase 2: stream the rest.
    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(64);
    let resp_headers = builder.headers().to_vec();
    tokio::spawn(async move {
        let send = |v: &Value| tx.send(Ok(sse(v)));
        for chunk in &first {
            if send(chunk).await.is_err() {
                return;
            }
        }
        let mut finished_ok = true;
        if !ended && !builder.is_done() {
            loop {
                let event = match tokio::time::timeout(idle, handle.next()).await {
                    Ok(Some(ev)) => ev,
                    Ok(None) => break,
                    Err(_) => {
                        let _ = send(&json!({"error": {"message": "TimeoutError: stream timed out"}, "model": model})).await;
                        finished_ok = false;
                        break;
                    }
                };
                match event {
                    Event::Chunk(chunk) => {
                        if raw && chunk.is("JsonResponse") {
                            if send(chunk.data()).await.is_err() {
                                return; // client went away; dropping handle cancels the request
                            }
                            continue;
                        }
                        for out in builder.push(chunk) {
                            if send(&out).await.is_err() {
                                return;
                            }
                        }
                        if builder.is_done() {
                            break;
                        }
                    }
                    Event::Error(e) => {
                        let err = ApiError::from_bridge(&e, Some(&model), builder.provider());
                        let _ = send(&err.body).await;
                        finished_ok = false;
                        break;
                    }
                    Event::End => break,
                    Event::Result(_) => {}
                }
            }
        }
        drop(handle);
        if let (Some(id), Some(c)) = (&conversation_id, builder.conversation()) {
            st.conversations.put(id, &provider_key, c.clone()).await;
        }
        if finished_ok {
            for out in builder.finish() {
                if send(&out).await.is_err() {
                    return;
                }
            }
        }
        let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
    });

    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    apply_headers(&mut resp, &resp_headers);
    resp
}

// --------------------------------------------------------------------------
// Images
// --------------------------------------------------------------------------

pub async fn images(State(st): State<SharedState>, body: Bytes) -> Response {
    images_impl(st, body, None).await
}

pub async fn images_provider(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    body: Bytes,
) -> Response {
    images_impl(st, body, Some(provider)).await
}

async fn images_impl(st: SharedState, body: Bytes, provider: Option<String>) -> Response {
    let mut body = match parse_object(&body) {
        Ok(b) => b,
        Err(e) => return e.into_response(),
    };
    if body
        .get("prompt")
        .is_none_or(|p| p.as_str().is_none_or(|p| p.trim().is_empty()))
    {
        return ApiError::new(422, "\"prompt\" is required").into_response();
    }
    if let Some(p) = provider.or_else(|| st.cfg.default_media_provider.clone()) {
        body.insert("provider".into(), Value::String(p));
    }
    if !body.contains_key("proxy") {
        if let Some(p) = &st.cfg.proxy {
            body.insert("proxy".into(), Value::String(p.clone()));
        }
    }
    let model = body.get("model").and_then(Value::as_str).map(String::from);
    let provider = body
        .get("provider")
        .and_then(Value::as_str)
        .map(String::from);
    match st.bridge.call("images", Value::Object(body)).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => ApiError::from_bridge(&e, model.as_deref(), provider.as_deref()).into_response(),
    }
}

// --------------------------------------------------------------------------
// Web GUI backend (/backend-api/v2)
// --------------------------------------------------------------------------

pub async fn gui_version(State(st): State<SharedState>) -> Json<Value> {
    let current = st
        .bridge
        .info()
        .and_then(|i| {
            i["version"]
                .as_str()
                .map(|v| v.trim_start_matches('v').to_string())
        })
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
    Json(json!({"version": current, "latest_version": current, "server": "g4f-rs"}))
}

pub async fn gui_providers(State(st): State<SharedState>) -> ApiResult<Response> {
    cached_response(
        &st,
        "providers",
        "providers:gui",
        PROVIDERS_TTL,
        "providers",
        Value::clone,
    )
    .await
}

pub async fn gui_models(State(st): State<SharedState>) -> ApiResult<Response> {
    cached_response(
        &st,
        "models",
        "models:gui",
        MODELS_TTL,
        "models",
        build_gui_models,
    )
    .await
}

fn build_gui_models(v: &Value) -> Value {
    let list: Vec<Value> = v["models"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|m| {
                    let id = model_id(m)?;
                    Some(json!({"name": id, "label": id, "default": false, "tags": m.get("tags").cloned().unwrap_or(json!([]))}))
                })
                .collect()
        })
        .unwrap_or_default();
    Value::Array(list)
}

pub async fn gui_provider_models(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let api_key = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(String::from);
    let key = format!("models:{provider}:{}", api_key.is_some());
    let v = if api_key.is_some() {
        st.bridge
            .call("models", json!({"provider": provider, "api_key": api_key}))
            .await
            .map(Arc::new)
    } else {
        cached_entry(
            &st,
            &key,
            MODELS_TTL,
            "models",
            json!({"provider": provider}),
        )
        .await
        .map(|(_, v)| v)
    };
    match v {
        Ok(v) => {
            let list: Vec<Value> = v["models"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|m| {
                            let id = model_id(m)?;
                            let mut out = m.as_object().cloned().unwrap_or_default();
                            out.insert("id".into(), Value::String(id.clone()));
                            out.entry("label").or_insert(Value::String(id));
                            out.entry("default").or_insert(json!(false));
                            out.entry("tags").or_insert(json!([]));
                            if out.get("count").is_none_or(Value::is_null) {
                                out.insert("count".into(), json!(false));
                            }
                            Some(Value::Object(out))
                        })
                        .collect()
                })
                .unwrap_or_default();
            Ok(Json(Value::Array(list)))
        }
        Err(e) if e.is("MissingAuthError") => Err(ApiError::new(401, "Authentication required")),
        Err(e) if e.is("ProviderNotFoundError") => Err(ApiError::new(404, "Provider not found")),
        Err(e) => {
            tracing::warn!("provider models failed: {e}");
            Err(ApiError::new(500, "Failed to get provider models"))
        }
    }
}

/// Uploaded files removed when the request finishes.
struct TempFiles(Vec<std::path::PathBuf>);

impl Drop for TempFiles {
    fn drop(&mut self) {
        for f in &self.0 {
            let _ = std::fs::remove_file(f);
        }
    }
}

const ALLOWED_UPLOAD_EXT: &[&str] = &[
    "png", "jpg", "jpeg", "gif", "webp", "bmp", "svg", "mp3", "wav", "ogg", "m4a", "flac", "webm",
    "mp4", "mov", "pdf", "txt", "md", "csv", "json", "html", "xml", "docx", "xlsx", "pptx", "odt",
    "epub", "zip",
];

pub async fn gui_conversation(State(st): State<SharedState>, req: Request) -> Response {
    let is_multipart = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|c| c.starts_with("multipart/form-data"));
    let mut temp = TempFiles(vec![]);
    let mut media: Vec<Value> = vec![];
    let json_body: Map<String, Value> = if is_multipart {
        let mut mp =
            match <Multipart as axum::extract::FromRequest<SharedState>>::from_request(req, &st)
                .await
            {
                Ok(m) => m,
                Err(e) => return ApiError::new(400, e.to_string()).into_response(),
            };
        let mut body = None;
        let upload_dir = std::env::temp_dir().join("g4f-rs-uploads");
        let _ = tokio::fs::create_dir_all(&upload_dir).await;
        loop {
            let field = match mp.next_field().await {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(e) => return ApiError::new(400, e.to_string()).into_response(),
            };
            match field.name().unwrap_or_default() {
                "json" => match field
                    .text()
                    .await
                    .map(|t| serde_json::from_str::<Value>(&t))
                {
                    Ok(Ok(Value::Object(m))) => body = Some(m),
                    _ => return ApiError::new(400, "Invalid JSON data").into_response(),
                },
                "files" => {
                    let name =
                        g4f_core::util::secure_filename(field.file_name().unwrap_or_default());
                    let ext = name
                        .rsplit('.')
                        .next()
                        .unwrap_or_default()
                        .to_ascii_lowercase();
                    if name.is_empty() || !ALLOWED_UPLOAD_EXT.contains(&ext.as_str()) {
                        continue;
                    }
                    let Ok(data) = field.bytes().await else {
                        continue;
                    };
                    let path =
                        upload_dir.join(format!("{}-{name}", g4f_core::util::completion_id()));
                    if tokio::fs::write(&path, &data).await.is_ok() {
                        media.push(json!([{"path": path.display().to_string()}, name]));
                        temp.0.push(path);
                    }
                }
                "media_url" => {
                    let Ok(url) = field.text().await else {
                        continue;
                    };
                    if !is_safe_url(&url) {
                        return ApiError::new(
                            400,
                            format!("Invalid or disallowed media_url: {url}"),
                        )
                        .into_response();
                    }
                    media.push(json!([url, null]));
                }
                _ => {}
            }
        }
        match body {
            Some(b) => b,
            None => return ApiError::new(400, "Invalid JSON data").into_response(),
        }
    } else {
        let bytes = match axum::body::to_bytes(req.into_body(), st.cfg.max_body_bytes).await {
            Ok(b) => b,
            Err(e) => return ApiError::new(413, e.to_string()).into_response(),
        };
        match parse_object(&bytes) {
            Ok(b) => b,
            Err(_) => return ApiError::new(400, "Invalid JSON data").into_response(),
        }
    };

    let mut kwargs = json_body;
    kwargs.remove("proxy");
    if kwargs.get("provider").and_then(Value::as_str) != Some("Custom") {
        kwargs.remove("base_url");
    }
    if !media.is_empty() {
        kwargs.insert("media".into(), Value::Array(media));
    }
    kwargs.insert("timeout".into(), json!(st.cfg.timeout));
    kwargs.insert("stream_timeout".into(), json!(st.cfg.stream_timeout));
    if kwargs.get("action").and_then(Value::as_str) == Some("continue") {
        let calls = kwargs.entry("tool_calls").or_insert(json!([]));
        if let Some(a) = calls.as_array_mut() {
            a.push(json!({"function": {"name": "continue_tool"}, "type": "function"}));
        }
    }
    kwargs.insert("ignore_stream".into(), json!(true));
    kwargs.insert("download_media".into(), json!(true));
    kwargs.insert("_gui".into(), json!(true));
    if let Some(p) = &st.cfg.proxy {
        kwargs.insert("proxy".into(), Value::String(p.clone()));
    }
    let model = kwargs
        .get("model")
        .and_then(Value::as_str)
        .map(String::from);
    let provider = kwargs
        .get("provider")
        .and_then(Value::as_str)
        .filter(|p| !p.is_empty())
        .map(String::from);
    let messages = kwargs.get("messages").cloned().unwrap_or(json!([]));
    let aspect_ratio = kwargs.get("aspect_ratio").cloned().unwrap_or(Value::Null);
    let resolution = kwargs.get("resolution").cloned().unwrap_or(Value::Null);

    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(64);
    let st2 = st.clone();
    tokio::spawn(async move {
        let _temp = temp; // keep uploads alive until the provider is done
        let mut gui = GuiStream::new(
            provider.clone().or(Some("AnyProvider".into())),
            model.clone(),
        );
        let send = |v: Value| {
            let tx = tx.clone();
            async move { tx.send(Ok(Bytes::from(sse_frame(&v)))).await.is_ok() }
        };
        let mut handle = match st2.bridge.request("chat", Value::Object(kwargs)).await {
            Ok(h) => h,
            Err(e) => {
                send(gui.error(&e)).await;
                return;
            }
        };
        let idle = Duration::from_secs(st2.cfg.stream_timeout.max(1));
        loop {
            let event = match tokio::time::timeout(idle, handle.next()).await {
                Ok(Some(e)) => e,
                Ok(None) => break,
                Err(_) => {
                    send(gui.error(&BridgeError::new("TimeoutError", "stream timed out"))).await;
                    break;
                }
            };
            match event {
                Event::Chunk(chunk) => {
                    for out in gui.map(&chunk) {
                        let event = match out {
                            GuiOut::Event(e) => e,
                            GuiOut::Media {
                                is_image,
                                urls,
                                alt,
                                options,
                                fallback_content,
                            } => {
                                render_media(
                                    &st2,
                                    is_image,
                                    urls,
                                    alt,
                                    options,
                                    fallback_content,
                                    &messages,
                                    &gui,
                                    &aspect_ratio,
                                    &resolution,
                                )
                                .await
                            }
                        };
                        if !send(event).await {
                            return; // GUI closed the connection -> cancel
                        }
                    }
                }
                Event::Error(e) => {
                    send(gui.error(&e)).await;
                    break;
                }
                Event::End => break,
                Event::Result(_) => {}
            }
        }
    });
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

fn last_user_message(messages: &Value) -> String {
    messages
        .as_array()
        .and_then(|a| a.iter().rev().find(|m| m["role"] == "user"))
        .map(|m| match &m["content"] {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| p["text"].as_str())
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        })
        .unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
async fn render_media(
    st: &SharedState,
    is_image: bool,
    urls: Vec<String>,
    alt: String,
    options: Map<String, Value>,
    fallback: String,
    messages: &Value,
    gui: &GuiStream,
    aspect_ratio: &Value,
    resolution: &Value,
) -> Value {
    let alt = if alt.is_empty() {
        last_user_message(messages)
    } else {
        alt
    };
    let params = json!({
        "is_image": is_image,
        "urls": urls,
        "alt": alt,
        "cookies": options.get("cookies"),
        "headers": options.get("headers"),
        "proxy": st.cfg.proxy,
        "tags": [gui.model, aspect_ratio, resolution],
        "timeout": st.cfg.timeout,
    });
    match st.bridge.call("copy_media", params).await {
        Ok(v) => {
            json!({"type": "content", "content": v["content"], "urls": v["urls"], "alt": v["alt"]})
        }
        Err(e) => {
            tracing::warn!("copy_media failed: {e}");
            json!({"type": "content", "content": fallback, "urls": urls, "alt": alt})
        }
    }
}

/// Reject non-http(s) and private/loopback media URLs (SSRF protection).
fn is_safe_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return false;
    }
    match parsed.host() {
        Some(url::Host::Domain(d)) => {
            let d = d.to_ascii_lowercase();
            !(d == "localhost"
                || d.ends_with(".localhost")
                || d.ends_with(".local")
                || d.ends_with(".internal"))
        }
        Some(url::Host::Ipv4(ip)) => {
            !(ip.is_private()
                || ip.is_loopback()
                || ip.is_link_local()
                || ip.is_unspecified()
                || ip.is_broadcast())
        }
        Some(url::Host::Ipv6(ip)) => {
            !(ip.is_loopback()
                || ip.is_unspecified()
                || (ip.segments()[0] & 0xfe00) == 0xfc00
                || (ip.segments()[0] & 0xffc0) == 0xfe80)
        }
        None => false,
    }
}

// --------------------------------------------------------------------------
// Media files
// --------------------------------------------------------------------------

pub async fn media(State(st): State<SharedState>, Path(name): Path<String>) -> Response {
    let file = g4f_core::util::secure_filename(&name);
    if file.is_empty() {
        return (StatusCode::NOT_FOUND, "Not found").into_response();
    }
    let dir = st.media_dir().await;
    let path = dir.join(&file);
    match tokio::fs::read(&path).await {
        Ok(data) => {
            let mime = mime_guess::from_path(&path).first_or_octet_stream();
            (
                [
                    (header::CONTENT_TYPE, mime.to_string()),
                    (
                        header::CACHE_CONTROL,
                        "public, max-age=31536000".to_string(),
                    ),
                ],
                data,
            )
                .into_response()
        }
        Err(_) => (StatusCode::NOT_FOUND, "Not found").into_response(),
    }
}

// --------------------------------------------------------------------------
// Responses and Anthropic Messages APIs
// --------------------------------------------------------------------------

fn content_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| match item {
                Value::String(s) => Some(s.clone()),
                Value::Object(o) => o
                    .get("text")
                    .and_then(Value::as_str)
                    .map(String::from)
                    .or_else(|| o.get("content").map(content_text)),
                _ => None,
            })
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Object(o) => o
            .get("text")
            .and_then(Value::as_str)
            .map(String::from)
            .unwrap_or_default(),
        _ => String::new(),
    }
}

fn message_text(completion: &Value) -> String {
    let message = &completion["choices"][0]["message"]["content"];
    if let Some(s) = message.as_str() {
        return s.to_string();
    }
    if message.is_array() {
        return content_text(message);
    }
    completion["choices"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

fn usage_number(completion: &Value, key: &str) -> u64 {
    completion
        .pointer(&format!("/usage/{key}"))
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

async fn collect_completion(
    st: &SharedState,
    headers: &HeaderMap,
    body: Map<String, Value>,
    route: &Route,
) -> ApiResult<Value> {
    let (params, opts, _, provider_key) = prepare_chat(st, headers, body, route).await?;
    let model = opts.model.clone();
    let total = Duration::from_secs(
        params
            .get("timeout")
            .and_then(Value::as_u64)
            .filter(|t| *t > 0)
            .unwrap_or(st.cfg.timeout),
    );
    let mut builder = CompletionBuilder::new(opts);
    let mut handle = st
        .bridge
        .request("chat", Value::Object(params))
        .await
        .map_err(|e| ApiError::from_bridge(&e, Some(&model), Some(&provider_key)))?;
    let started = tokio::time::Instant::now();
    loop {
        let wait = total
            .saturating_sub(started.elapsed())
            .max(Duration::from_secs(1));
        let event = match tokio::time::timeout(wait, handle.next()).await {
            Ok(Some(event)) => event,
            Ok(None) => break,
            Err(_) => {
                return Err(ApiError::new(
                    504,
                    "TimeoutError: the provider did not respond in time",
                ))
            }
        };
        match event {
            Event::Chunk(chunk) => {
                builder.push(chunk);
                if builder.is_done() {
                    break;
                }
            }
            Event::Error(e) => {
                return Err(ApiError::from_bridge(
                    &e,
                    Some(&model),
                    Some(builder.provider().unwrap_or(&provider_key)),
                ))
            }
            Event::End => break,
            Event::Result(_) => {}
        }
    }
    drop(handle);
    Ok(builder.finish().into_iter().next().unwrap_or(Value::Null))
}

fn responses_messages(body: &mut Map<String, Value>) -> Vec<Value> {
    let mut messages = Vec::new();
    if let Some(instructions) = body.remove("instructions") {
        let text = content_text(&instructions);
        if !text.is_empty() {
            messages.push(json!({"role": "system", "content": text}));
        }
    }
    if let Some(input) = body.remove("input") {
        match input {
            Value::String(text) => messages.push(json!({"role": "user", "content": text})),
            Value::Array(items) => {
                for item in items {
                    let role = item
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or("user")
                        .to_string();
                    let content = item.get("content").map(content_text).unwrap_or_default();
                    if !content.is_empty() {
                        messages.push(json!({"role": role, "content": content}));
                    }
                }
            }
            Value::Object(_) => {
                let role = input
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("user")
                    .to_string();
                let content = input.get("content").map(content_text).unwrap_or_default();
                messages.push(json!({"role": role, "content": content}));
            }
            _ => {}
        }
    }
    if let Some(Value::Array(items)) = body.remove("messages") {
        messages.extend(items);
    }
    if let Some(max) = body.remove("max_output_tokens") {
        body.entry("max_tokens").or_insert(max);
    }
    messages
}

async fn responses_impl(
    st: SharedState,
    headers: HeaderMap,
    body: Bytes,
    provider: Option<String>,
) -> Response {
    let mut body = match parse_object(&body) {
        Ok(body) => body,
        Err(e) => return e.into_response(),
    };
    let messages = responses_messages(&mut body);
    body.insert("messages".into(), Value::Array(messages));
    if let Some(provider) = provider {
        body.insert("provider".into(), Value::String(provider));
    }
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if stream {
        let bytes = match serde_json::to_vec(&body) {
            Ok(bytes) => Bytes::from(bytes),
            Err(e) => return ApiError::new(400, e.to_string()).into_response(),
        };
        return chat_impl(st, headers, bytes, Route::default()).await;
    }
    body.insert("stream".into(), json!(false));
    let completion = match collect_completion(&st, &headers, body, &Route::default()).await {
        Ok(completion) => completion,
        Err(e) => return e.into_response(),
    };
    let text = message_text(&completion);
    let id = completion["id"]
        .as_str()
        .map(String::from)
        .unwrap_or_else(|| format!("resp_{}", g4f_core::util::completion_id()));
    Json(json!({
        "id": id,
        "object": "response",
        "created_at": completion["created"].as_u64().unwrap_or(0),
        "model": completion["model"].clone(),
        "provider": completion["provider"].clone(),
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }],
        "output_text": text,
        "usage": completion["usage"].clone(),
    }))
    .into_response()
}

pub async fn responses(State(st): State<SharedState>, headers: HeaderMap, body: Bytes) -> Response {
    responses_impl(st, headers, body, None).await
}

pub async fn responses_provider(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    responses_impl(st, headers, body, Some(provider)).await
}

fn anthropic_messages(messages: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    let Some(items) = messages.as_array() else {
        return out;
    };
    for item in items {
        let role = item
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .to_string();
        let content = match item.get("content") {
            Some(Value::String(text)) => Value::String(text.clone()),
            Some(Value::Array(blocks)) => {
                let mut parts = Vec::new();
                for block in blocks {
                    match block.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            if let Some(text) = block.get("text").and_then(Value::as_str) {
                                parts.push(json!({"type": "text", "text": text}));
                            }
                        }
                        Some("image") => {
                            let url = block
                                .pointer("/source/url")
                                .and_then(Value::as_str)
                                .map(String::from)
                                .or_else(|| {
                                    let data =
                                        block.pointer("/source/data").and_then(Value::as_str)?;
                                    let media = block
                                        .pointer("/source/media_type")
                                        .and_then(Value::as_str)
                                        .unwrap_or("image/png");
                                    Some(format!("data:{media};base64,{data}"))
                                });
                            if let Some(url) = url {
                                parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                            }
                        }
                        _ => {}
                    }
                }
                Value::Array(parts)
            }
            Some(other) => other.clone(),
            None => Value::String(String::new()),
        };
        out.push(json!({"role": role, "content": content}));
    }
    out
}

async fn messages_impl(
    st: SharedState,
    headers: HeaderMap,
    body: Bytes,
    provider: Option<String>,
) -> Response {
    let mut body = match parse_object(&body) {
        Ok(body) => body,
        Err(e) => return e.into_response(),
    };
    let messages = body
        .remove("messages")
        .map(|value| anthropic_messages(&value))
        .unwrap_or_default();
    let mut with_system = Vec::new();
    if let Some(system) = body.remove("system") {
        let text = content_text(&system);
        if !text.is_empty() {
            with_system.push(json!({"role": "system", "content": text}));
        }
    }
    with_system.extend(messages);
    body.insert("messages".into(), Value::Array(with_system));
    if let Some(stop) = body.remove("stop_sequences") {
        body.insert("stop".into(), stop);
    }
    if let Some(provider) = provider {
        body.insert("provider".into(), Value::String(provider));
    }
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if stream {
        let bytes = match serde_json::to_vec(&body) {
            Ok(bytes) => Bytes::from(bytes),
            Err(e) => return ApiError::new(400, e.to_string()).into_response(),
        };
        return chat_impl(st, headers, bytes, Route::default()).await;
    }
    body.insert("stream".into(), json!(false));
    let completion = match collect_completion(&st, &headers, body, &Route::default()).await {
        Ok(completion) => completion,
        Err(e) => return e.into_response(),
    };
    let text = message_text(&completion);
    let id = completion["id"]
        .as_str()
        .map(String::from)
        .unwrap_or_else(|| format!("msg_{}", g4f_core::util::completion_id()));
    let finish_reason = completion["choices"][0]["finish_reason"]
        .as_str()
        .unwrap_or("stop");
    let stop_reason = match finish_reason {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        "content_filter" => "refusal",
        _ => "end_turn",
    };
    Json(json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": completion["model"].clone(),
        "provider": completion["provider"].clone(),
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": null,
        "usage": {
            "input_tokens": usage_number(&completion, "prompt_tokens"),
            "output_tokens": usage_number(&completion, "completion_tokens"),
        },
    }))
    .into_response()
}

pub async fn messages(State(st): State<SharedState>, headers: HeaderMap, body: Bytes) -> Response {
    messages_impl(st, headers, body, None).await
}

pub async fn messages_provider(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    messages_impl(st, headers, body, Some(provider)).await
}

// --------------------------------------------------------------------------
// Provider quota / health and model details
// --------------------------------------------------------------------------

pub async fn provider_quota(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    headers: HeaderMap,
) -> Response {
    let api_key = request_token(&headers);
    match st
        .bridge
        .call(
            "provider_quota",
            json!({"provider": provider, "api_key": api_key}),
        )
        .await
    {
        Ok(v) if v["unsupported"].as_bool() == Some(true) => {
            ApiError::new(500, v["error"].as_str().unwrap_or("Unsupported")).into_response()
        }
        Ok(v) => Json(v["data"].clone()).into_response(),
        Err(e) if e.is("MissingAuthError") => {
            ApiError::new(401, "MissingAuthError: Authentication required").into_response()
        }
        Err(e) => ApiError::from_bridge(&e, None, Some(&provider)).into_response(),
    }
}

pub async fn provider_health(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    headers: HeaderMap,
) -> Response {
    let api_key = request_token(&headers);
    match st
        .bridge
        .call(
            "provider_health",
            json!({"provider": provider, "api_key": api_key}),
        )
        .await
    {
        Ok(v) if v["unsupported"].as_bool() == Some(true) => {
            ApiError::new(501, v["error"].as_str().unwrap_or("Unsupported")).into_response()
        }
        Ok(v) => Json(v["data"].clone()).into_response(),
        Err(e) if e.is("MissingAuthError") => {
            ApiError::new(401, "MissingAuthError: Authentication required").into_response()
        }
        Err(e) => ApiError::from_bridge(&e, None, Some(&provider)).into_response(),
    }
}

pub async fn model_info(State(st): State<SharedState>, Path(model): Path<String>) -> Response {
    let v = match cached(&st, "models", MODELS_TTL, "models", json!({})).await {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let found = v["models"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|item| model_id(item).as_deref() == Some(model.as_str()));
    match found {
        Some(item) => Json(json!({
            "id": model,
            "object": "model",
            "created": 0,
            "owned_by": "",
            "tags": item.get("tags").cloned().unwrap_or(json!([])),
        }))
        .into_response(),
        None => ApiError::new(404, "The model does not exist.").into_response(),
    }
}

// --------------------------------------------------------------------------
// Audio and MarkItDown
// --------------------------------------------------------------------------

struct UploadedFile {
    path: std::path::PathBuf,
    filename: String,
}

impl Drop for UploadedFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

async fn receive_upload(
    mut multipart: Multipart,
) -> Result<(Option<UploadedFile>, Map<String, Value>), ApiError> {
    let upload_dir = std::env::temp_dir().join("g4f-rs-audio");
    tokio::fs::create_dir_all(&upload_dir)
        .await
        .map_err(|e| ApiError::new(500, e.to_string()))?;
    let mut file = None;
    let mut fields = Map::new();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::new(400, e.to_string()))?
    {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" {
            let filename = field.file_name().unwrap_or("upload").to_string();
            let data = field
                .bytes()
                .await
                .map_err(|e| ApiError::new(400, e.to_string()))?;
            let safe = g4f_core::util::secure_filename(&filename);
            let path = upload_dir.join(format!(
                "{}-{}",
                g4f_core::util::completion_id(),
                if safe.is_empty() { "upload" } else { &safe }
            ));
            tokio::fs::write(&path, &data)
                .await
                .map_err(|e| ApiError::new(500, e.to_string()))?;
            file = Some(UploadedFile { path, filename });
        } else {
            let value = field
                .text()
                .await
                .map_err(|e| ApiError::new(400, e.to_string()))?;
            fields.insert(name, Value::String(value));
        }
    }
    Ok((file, fields))
}

async fn transcription_impl(
    st: SharedState,
    provider_override: Option<String>,
    multipart: Multipart,
) -> Response {
    let (file, fields) = match receive_upload(multipart).await {
        Ok(value) => value,
        Err(e) => return e.into_response(),
    };
    let Some(file) = file else {
        return ApiError::new(422, "file is required").into_response();
    };
    let provider = provider_override
        .or_else(|| {
            fields
                .get("provider")
                .and_then(Value::as_str)
                .map(String::from)
        })
        .unwrap_or_else(|| "MarkItDown".to_string());
    let model = fields
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let prompt = fields
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or("Transcribe this audio")
        .to_string();

    if provider.eq_ignore_ascii_case("MarkItDown") {
        match st
            .bridge
            .call(
                "markitdown_file",
                json!({"path": file.path.display().to_string()}),
            )
            .await
        {
            Ok(v) => {
                return Json(json!({
                    "text": v["text"].clone(),
                    "model": if model.is_empty() { Value::Null } else { Value::String(model) },
                    "provider": provider,
                }))
                .into_response()
            }
            Err(e) => return ApiError::from_bridge(&e, None, Some(&provider)).into_response(),
        }
    }

    let mut body = Map::new();
    body.insert(
        "messages".into(),
        json!([{"role": "user", "content": prompt}]),
    );
    body.insert(
        "media".into(),
        json!([[{"path": file.path.display().to_string()}, file.filename]]),
    );
    body.insert("provider".into(), Value::String(provider.clone()));
    if !model.is_empty() {
        body.insert("model".into(), Value::String(model.clone()));
    }
    body.insert("stream".into(), json!(false));
    match collect_completion(&st, &HeaderMap::new(), body, &Route::default()).await {
        Ok(completion) => Json(json!({
            "text": message_text(&completion),
            "model": completion["model"].clone(),
            "provider": completion["provider"].clone(),
        }))
        .into_response(),
        Err(e) => e.into_response(),
    }
}

pub async fn audio_transcriptions(State(st): State<SharedState>, multipart: Multipart) -> Response {
    transcription_impl(st, None, multipart).await
}

pub async fn audio_transcriptions_provider(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    multipart: Multipart,
) -> Response {
    transcription_impl(st, Some(provider), multipart).await
}

pub async fn markitdown_upload(State(st): State<SharedState>, multipart: Multipart) -> Response {
    transcription_impl(st, Some("MarkItDown".into()), multipart).await
}

async fn audio_speech_impl(
    st: SharedState,
    provider_override: Option<String>,
    body: Bytes,
) -> Response {
    let body = match parse_object(&body) {
        Ok(body) => body,
        Err(e) => return e.into_response(),
    };
    let input = body
        .get("input")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let instructions = body
        .get("instructions")
        .or_else(|| body.get("instrcutions"))
        .and_then(Value::as_str)
        .unwrap_or("Speak this text")
        .to_string();
    let format = body
        .get("response_format")
        .and_then(Value::as_str)
        .unwrap_or("mp3")
        .to_string();
    let provider = provider_override.or_else(|| {
        body.get("provider")
            .and_then(Value::as_str)
            .map(String::from)
    });
    let mut params = Map::new();
    if let Some(provider) = provider {
        params.insert("provider".into(), Value::String(provider));
    }
    for key in ["model", "voice", "language"] {
        if let Some(value) = body.get(key) {
            if !value.is_null() {
                params.insert(key.into(), value.clone());
            }
        }
    }
    params.insert("format".into(), Value::String(format.clone()));
    params.insert(
        "messages".into(),
        json!([{"role": "user", "content": format!("{instructions} Text: {input}")}]),
    );
    params.insert("prompt".into(), Value::String(input));
    params.insert("download_media".into(), json!(true));
    let mut audio = Map::new();
    for key in ["voice", "language"] {
        if let Some(value) = body.get(key) {
            if !value.is_null() {
                audio.insert(key.into(), value.clone());
            }
        }
    }
    audio.insert("format".into(), Value::String(format.clone()));
    params.insert("audio".into(), Value::Object(audio));

    match st.bridge.call("audio_speech", Value::Object(params)).await {
        Ok(v) => {
            if let Some(audio) = v["audio"].as_str().filter(|a| !a.is_empty()) {
                match base64::engine::general_purpose::STANDARD.decode(audio) {
                    Ok(data) => {
                        let mime = if format == "mp3" { "mpeg" } else { &format };
                        Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, format!("audio/{mime}"))
                            .body(Body::from(data))
                            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
                    }
                    Err(e) => {
                        ApiError::new(500, format!("invalid audio data: {e}")).into_response()
                    }
                }
            } else {
                ApiError::new(500, "the provider did not return audio").into_response()
            }
        }
        Err(e) => ApiError::from_bridge(&e, None, None).into_response(),
    }
}

pub async fn audio_speech(State(st): State<SharedState>, body: Bytes) -> Response {
    audio_speech_impl(st, None, body).await
}

pub async fn audio_speech_provider(
    State(st): State<SharedState>,
    Path(provider): Path<String>,
    body: Bytes,
) -> Response {
    audio_speech_impl(st, Some(provider), body).await
}

pub async fn upload_cookies(
    State(st): State<SharedState>,
    ConnectInfo(addr): ConnectInfo<std::net::SocketAddr>,
    mut multipart: Multipart,
) -> Response {
    if st.cfg.api_key.is_none() && !addr.ip().is_loopback() {
        return ApiError::new(
            403,
            "Cookie uploads require an API key when accessed remotely",
        )
        .into_response();
    }
    let mut files = Vec::new();
    while let Some(field) = match multipart.next_field().await {
        Ok(field) => field,
        Err(e) => return ApiError::new(400, e.to_string()).into_response(),
    } {
        let filename = field.file_name().unwrap_or_default().to_string();
        if !(filename.ends_with(".json") || filename.ends_with(".har")) {
            continue;
        }
        let data = match field.bytes().await {
            Ok(data) => data,
            Err(e) => return ApiError::new(400, e.to_string()).into_response(),
        };
        files.push(json!({
            "filename": std::path::Path::new(&filename)
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or(filename),
            "data": base64::engine::general_purpose::STANDARD.encode(&data),
        }));
    }
    match st
        .bridge
        .call("upload_cookies", json!({"files": files}))
        .await
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => ApiError::from_bridge(&e, None, None).into_response(),
    }
}

pub async fn screenshot(
    State(st): State<SharedState>,
    Query(query): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let Some(url) = query.get("url").cloned() else {
        return ApiError::new(422, "url is required").into_response();
    };
    if !is_safe_url(&url) {
        return ApiError::new(400, format!("Blocked unsafe or private URL: {url}")).into_response();
    }
    let depth = if url.contains("q=") && !url.contains("q=Hello") {
        1
    } else {
        3
    };
    match st
        .bridge
        .call("screenshot", json!({"url": url, "depth": depth}))
        .await
    {
        Ok(v) => match v["image"]
            .as_str()
            .and_then(|image| base64::engine::general_purpose::STANDARD.decode(image).ok())
        {
            Some(data) => Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "image/webp")
                .header(header::CACHE_CONTROL, "max-age=604800")
                .body(Body::from(data))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response()),
            None => ApiError::new(500, "screenshot failed").into_response(),
        },
        Err(e) => ApiError::from_bridge(&e, None, None).into_response(),
    }
}

fn find_file(dir: &std::path::Path, name: &str) -> Option<std::path::PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_file(&path, name) {
                return Some(found);
            }
        } else if path.file_name().and_then(|n| n.to_str()) == Some(name) {
            return Some(path);
        }
    }
    None
}

pub async fn screenshot_named(State(st): State<SharedState>, Path(name): Path<String>) -> Response {
    let safe = g4f_core::util::secure_filename(&name);
    if safe.is_empty() {
        return ApiError::new(404, "File not found").into_response();
    }
    let dir = st.media_dir().await.join("screenshots");
    let Some(path) = find_file(&dir, &safe) else {
        return ApiError::new(404, "File not found").into_response();
    };
    match tokio::fs::read(&path).await {
        Ok(data) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "image/webp")
            .header(header::CACHE_CONTROL, "max-age=604800")
            .body(Body::from(data))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response()),
        Err(_) => ApiError::new(404, "File not found").into_response(),
    }
}

fn append_query(url: &str, query: Option<String>) -> String {
    let Some(query) = query.filter(|q| !q.is_empty()) else {
        return url.to_string();
    };
    if url.contains('?') {
        format!("{url}&{query}")
    } else {
        format!("{url}?{query}")
    }
}

pub async fn text_url(
    State(st): State<SharedState>,
    Path(url): Path<String>,
    Query(query): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let query = query
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("&");
    let url = append_query(&url, Some(query));
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return ApiError::new(422, format!("Invalid URL: {url}")).into_response();
    }
    if !is_safe_url(&url) {
        return ApiError::new(400, format!("Blocked unsafe or private URL: {url}")).into_response();
    }
    match st.bridge.call("markitdown_url", json!({"url": url})).await {
        Ok(v) => (
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            v["text"].as_str().unwrap_or_default().to_string(),
        )
            .into_response(),
        Err(e) => ApiError::from_bridge(&e, None, None).into_response(),
    }
}

pub async fn markitdown_url(
    State(st): State<SharedState>,
    Path(url): Path<String>,
    Query(query): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let query = query
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join("&");
    let url = append_query(&url, Some(query));
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return ApiError::new(422, format!("Invalid URL: {url}")).into_response();
    }
    if !is_safe_url(&url) {
        return ApiError::new(400, format!("Blocked unsafe or private URL: {url}")).into_response();
    }
    match st.bridge.call("markitdown_url", json!({"url": url})).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => ApiError::from_bridge(&e, None, None).into_response(),
    }
}

// --------------------------------------------------------------------------
// Request log
// --------------------------------------------------------------------------

pub async fn logs_get(
    State(st): State<SharedState>,
    Query(query): Query<std::collections::HashMap<String, String>>,
) -> Json<Value> {
    let limit = query
        .get("limit")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(500);
    let offset = query
        .get("offset")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let (total, entries) = st.logs.snapshot(limit, offset).await;
    Json(json!({"total": total, "entries": entries}))
}

pub async fn logs_clear(State(st): State<SharedState>) -> Json<Value> {
    st.logs.clear().await;
    Json(json!({"status": "cleared"}))
}

pub async fn logs_body(State(st): State<SharedState>, Path(id): Path<u64>) -> Response {
    match st.logs.body(id).await {
        Some(body) => Json(json!({"body": body})).into_response(),
        None => ApiError::new(404, "Log entry not found").into_response(),
    }
}

pub async fn logs_html() -> Html<&'static str> {
    Html(
        r#"<!doctype html><html><head><meta charset="utf-8"><title>g4f request log</title>
<style>body{font-family:system-ui;background:#0b0d12;color:#e6e6e6;margin:0;padding:24px}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid #232838}
th{color:#9aa4b2;font-weight:600}code{background:#1a1e29;padding:2px 6px;border-radius:6px}
button{background:#1a1e29;color:#e6e6e6;border:1px solid #30384a;border-radius:6px;padding:6px 10px}
</style></head><body><h1>g4f request log</h1><p><button onclick="load()">refresh</button>
<button onclick="fetch('/api/logs',{method:'DELETE'}).then(load)">clear</button></p>
<table><thead><tr><th>id</th><th>time</th><th>method</th><th>path</th><th>status</th><th>ms</th></tr></thead>
<tbody id="rows"></tbody></table><script>
async function load(){const r=await fetch('/api/logs');const j=await r.json();
document.getElementById('rows').innerHTML=j.entries.map(e=>`<tr><td>${e.id}</td><td>${e.timestamp}</td><td>${e.method}</td><td><code>${e.path}</code></td><td>${e.status}</td><td>${e.duration_ms}</td></tr>`).join('')}
load();setInterval(load,5000);
</script></body></html>"#,
    )
}

// --------------------------------------------------------------------------
// MCP
// --------------------------------------------------------------------------

pub async fn mcp_info(State(st): State<SharedState>) -> Response {
    match st.bridge.call("mcp_info", json!({})).await {
        Ok(v) => {
            let mut resp = Json(v).into_response();
            resp.headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            resp
        }
        Err(e) => ApiError::from_bridge(&e, None, None).into_response(),
    }
}

pub async fn mcp_handle(
    State(st): State<SharedState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let data: Value = match serde_json::from_slice(&body) {
        Ok(data) => data,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": {"code": -32700, "message": "Parse error: invalid JSON body"},
                })),
            )
                .into_response()
        }
    };
    let Some(object) = data.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": {"code": -32600, "message": "Invalid Request: expected a JSON-RPC object"},
            })),
        )
            .into_response();
    };
    let params = json!({
        "jsonrpc": object.get("jsonrpc").cloned().unwrap_or(json!("2.0")),
        "id": object.get("id").cloned().unwrap_or(Value::Null),
        "method": object.get("method").cloned().unwrap_or(Value::Null),
        "params": object.get("params").cloned().unwrap_or(Value::Null),
        "origin": headers.get("origin").and_then(|v| v.to_str().ok()),
        "user_id": headers.get("x-user-id").and_then(|v| v.to_str().ok()),
        "workspace_secret": headers.get("x-workspace-secret").and_then(|v| v.to_str().ok()),
    });
    match st.bridge.call("mcp_request", params).await {
        Ok(v) if v["notification"].as_bool() == Some(true) => StatusCode::ACCEPTED.into_response(),
        Ok(v) => {
            let mut resp = Json(json!({
                "jsonrpc": v["jsonrpc"].clone(),
                "id": v["id"].clone(),
                "result": v["result"].clone(),
                "error": v["error"].clone(),
            }))
            .into_response();
            resp.headers_mut().insert(
                header::ACCESS_CONTROL_ALLOW_ORIGIN,
                HeaderValue::from_static("*"),
            );
            resp
        }
        Err(e) => ApiError::from_bridge(&e, None, None).into_response(),
    }
}

// --------------------------------------------------------------------------
// PA workspace, secret conversations and cross-device secret requests
// --------------------------------------------------------------------------

fn header_str(headers: &HeaderMap, name: &str) -> String {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string()
}

fn require_user(headers: &HeaderMap) -> Result<String, Response> {
    let user = header_str(headers, "x-user-id");
    if user.is_empty() {
        Err(ApiError::new(401, "User ID is required (provide x-user-id header)").into_response())
    } else {
        Ok(user)
    }
}

async fn pa_call(st: &SharedState, params: Value) -> ApiResult<Value> {
    st.bridge.call("pa_call", params).await.map_err(bridge_err)
}

pub async fn pa_providers(State(st): State<SharedState>) -> Response {
    match pa_call(&st, json!({"registry_method": "list_providers"})).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

pub async fn pa_provider(State(st): State<SharedState>, Path(id): Path<String>) -> Response {
    match pa_call(&st, json!({"function": "get_provider_info", "args": [id]})).await {
        Ok(Value::Null) => {
            ApiError::new(404, format!("PA provider '{id}' not found")).into_response()
        }
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

fn workspace_mime(ext: &str) -> Option<&'static str> {
    Some(match ext {
        "html" | "htm" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "txt" => "text/plain; charset=utf-8",
        "md" => "text/markdown; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "otf" => "font/otf",
        _ => return None,
    })
}

pub async fn pa_file(
    State(st): State<SharedState>,
    Path(path): Path<String>,
    headers: HeaderMap,
) -> Response {
    let v = match st
        .bridge
        .call(
            "workspace_path",
            json!({
                "file_path": path,
                "user_id": header_str(&headers, "x-user-id"),
                "workspace_secret": header_str(&headers, "x-workspace-secret"),
            }),
        )
        .await
    {
        Ok(v) => v,
        Err(_) => return ApiError::new(403, "Path traversal is not allowed").into_response(),
    };
    let resolved = std::path::PathBuf::from(v["resolved"].as_str().unwrap_or_default());
    let workspace = std::path::PathBuf::from(v["workspace"].as_str().unwrap_or_default());
    if !resolved.starts_with(&workspace) {
        return ApiError::new(403, "Path traversal is not allowed").into_response();
    }
    if !resolved.is_file() {
        return ApiError::new(404, format!("File not found: {path}")).into_response();
    }
    let ext = resolved
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let Some(mime) = workspace_mime(&ext) else {
        return ApiError::new(
            403,
            format!("File type '.{ext}' is not allowed for browser rendering"),
        )
        .into_response();
    };
    let data = match tokio::fs::read(&resolved).await {
        Ok(data) => data,
        Err(e) => return ApiError::new(404, e.to_string()).into_response(),
    };
    let is_html = ext == "html" || ext == "htm";
    let csp = if is_html {
        "sandbox allow-scripts allow-forms allow-downloads allow-popups; default-src 'self' https://g4f.space; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'none'; object-src 'none'; base-uri 'none';"
    } else {
        "default-src 'self' https://g4f.space; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'none'; object-src 'none'; base-uri 'none';"
    };
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime)
        .header("X-Content-Type-Options", "nosniff")
        .header("X-Frame-Options", "SAMEORIGIN")
        .header("X-XSS-Protection", "1; mode=block")
        .header("Content-Security-Policy", csp)
        .header(
            "Permissions-Policy",
            "geolocation=(), camera=(), microphone=(), payment=(), usb=(), fullscreen=()",
        )
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from(data))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    resp.headers_mut().insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    resp
}

pub async fn secret_list(State(st): State<SharedState>, headers: HeaderMap) -> Response {
    let user = match require_user(&headers) {
        Ok(user) => user,
        Err(resp) => return resp,
    };
    match pa_call(
        &st,
        json!({"function": "list_secret_conversations", "args": [user]}),
    )
    .await
    {
        Ok(v) => Json(json!({"conversations": v})).into_response(),
        Err(e) => e.into_response(),
    }
}

pub async fn secret_save(
    State(st): State<SharedState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let user = match require_user(&headers) {
        Ok(user) => user,
        Err(resp) => return resp,
    };
    let body: Value = match serde_json::from_slice(&body) {
        Ok(body) => body,
        Err(_) => return ApiError::new(400, "Invalid JSON body").into_response(),
    };
    let secret = header_str(&headers, "x-workspace-secret");
    let secret = if secret.is_empty() {
        Value::Null
    } else {
        Value::String(secret)
    };
    match pa_call(
        &st,
        json!({"function": "save_secret_conversation", "args": [user, body, secret]}),
    )
    .await
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

pub async fn secret_sync(
    State(st): State<SharedState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let user = match require_user(&headers) {
        Ok(user) => user,
        Err(resp) => return resp,
    };
    let body: Value = match serde_json::from_slice(&body) {
        Ok(body) => body,
        Err(_) => return ApiError::new(400, "Invalid JSON body").into_response(),
    };
    let conversations = if let Some(items) = body.get("conversations") {
        items.clone()
    } else {
        body
    };
    let secret = {
        let value = header_str(&headers, "x-workspace-secret");
        if value.is_empty() {
            Value::Null
        } else {
            Value::String(value)
        }
    };
    let mut saved = 0u64;
    let mut errors = Vec::new();
    if let Value::Array(items) = conversations {
        for item in items {
            match pa_call(
                &st,
                json!({"function": "save_secret_conversation", "args": [user, item, secret]}),
            )
            .await
            {
                Ok(v) if v["saved"].as_bool() == Some(true) => saved += 1,
                Ok(v) => errors.push(v["error"].clone()),
                Err(e) => errors.push(json!(e.body["error"]["message"].clone())),
            }
        }
    }
    Json(json!({"saved": saved, "errors": errors})).into_response()
}

pub async fn secret_get(
    State(st): State<SharedState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let user = match require_user(&headers) {
        Ok(user) => user,
        Err(resp) => return resp,
    };
    if header_str(&headers, "x-raw-blob").eq_ignore_ascii_case("true") {
        match pa_call(
            &st,
            json!({"function": "get_secret_conversation_blob", "args": [user, id], "base64": true}),
        )
        .await
        {
            Ok(v) => {
                let Some(blob) = v["base64"].as_str() else {
                    return ApiError::new(404, format!("Conversation '{id}' not found"))
                        .into_response();
                };
                match base64::engine::general_purpose::STANDARD.decode(blob) {
                    Ok(data) => {
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "application/octet-stream")
                            .header(header::CACHE_CONTROL, "no-store")
                            .body(Body::from(data))
                            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
                    }
                    Err(e) => return ApiError::new(500, e.to_string()).into_response(),
                }
            }
            Err(e) => return e.into_response(),
        }
    }
    let secret = header_str(&headers, "x-workspace-secret");
    let secret = if secret.is_empty() {
        Value::Null
    } else {
        Value::String(secret)
    };
    match pa_call(
        &st,
        json!({"function": "get_secret_conversation", "args": [user, id, secret]}),
    )
    .await
    {
        Ok(Value::Null) => {
            ApiError::new(404, format!("Conversation '{id}' not found")).into_response()
        }
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

pub async fn secret_delete(
    State(st): State<SharedState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let user = match require_user(&headers) {
        Ok(user) => user,
        Err(resp) => return resp,
    };
    match pa_call(
        &st,
        json!({"function": "delete_secret_conversation", "args": [user, id]}),
    )
    .await
    {
        Ok(v) if v.as_bool() == Some(true) => {
            Json(json!({"deleted": true, "id": id})).into_response()
        }
        Ok(_) => ApiError::new(404, format!("Conversation '{id}' not found")).into_response(),
        Err(e) => e.into_response(),
    }
}

pub async fn secret_request_create(
    State(st): State<SharedState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let user = match require_user(&headers) {
        Ok(user) => user,
        Err(resp) => return resp,
    };
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let device = body
        .get("device_name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    match pa_call(
        &st,
        json!({"function": "create_secret_request", "args": [user, device]}),
    )
    .await
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

pub async fn secret_requests(State(st): State<SharedState>, headers: HeaderMap) -> Response {
    let user = match require_user(&headers) {
        Ok(user) => user,
        Err(resp) => return resp,
    };
    match pa_call(
        &st,
        json!({"function": "list_secret_requests", "args": [user]}),
    )
    .await
    {
        Ok(v) => Json(json!({"requests": v})).into_response(),
        Err(e) => e.into_response(),
    }
}

pub async fn secret_request_confirm(
    State(st): State<SharedState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let user = match require_user(&headers) {
        Ok(user) => user,
        Err(resp) => return resp,
    };
    let body: Value = match serde_json::from_slice(&body) {
        Ok(body) => body,
        Err(_) => return ApiError::new(400, "Invalid JSON body").into_response(),
    };
    let request_id = body
        .get("request_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let workspace_secret = body
        .get("workspace_secret")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    if request_id.is_empty() || workspace_secret.is_empty() {
        return ApiError::new(400, "request_id and workspace_secret are required").into_response();
    }
    match pa_call(
        &st,
        json!({"function": "confirm_secret_request", "args": [user, request_id, workspace_secret]}),
    )
    .await
    {
        Ok(v) if v.get("error").is_some() => {
            ApiError::new(404, v["error"].as_str().unwrap_or("Request not found")).into_response()
        }
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

pub async fn secret_request_poll(
    State(st): State<SharedState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let user = match require_user(&headers) {
        Ok(user) => user,
        Err(resp) => return resp,
    };
    match pa_call(
        &st,
        json!({"function": "poll_secret_request", "args": [user, id]}),
    )
    .await
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => e.into_response(),
    }
}

pub async fn secret_request_delete(
    State(st): State<SharedState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let user = match require_user(&headers) {
        Ok(user) => user,
        Err(resp) => return resp,
    };
    match pa_call(
        &st,
        json!({"function": "delete_secret_request", "args": [user, id]}),
    )
    .await
    {
        Ok(v) if v.as_bool() == Some(true) => {
            Json(json!({"deleted": true, "request_id": id})).into_response()
        }
        Ok(_) => ApiError::new(404, "Request not found").into_response(),
        Err(e) => e.into_response(),
    }
}

// --------------------------------------------------------------------------
// Fallback: proxy routes that are not ported yet to a legacy Python server.
// --------------------------------------------------------------------------

fn proxy_allowed_host(host: &str) -> bool {
    const DEFAULT: &[&str] = &[
        "api.kilo.ai",
        "api.openai.com",
        "generativelanguage.googleapis.com",
    ];
    if DEFAULT.contains(&host) {
        return true;
    }
    std::env::var("G4F_PROXY_ALLOWED_HOSTS")
        .map(|value| {
            value
                .split(',')
                .map(|item| item.trim().to_ascii_lowercase())
                .any(|item| {
                    !item.is_empty() && (item == host || host.ends_with(&format!(".{item}")))
                })
        })
        .unwrap_or(false)
}

async fn cors_proxy(st: SharedState, req: Request) -> Response {
    const ALLOWED: &[&str] = &["GET", "POST", "PUT", "PATCH", "OPTIONS"];
    const DROP: &[&str] = &[
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        "accept-encoding",
        "cookie",
        "origin",
        "referer",
        "x-workspace-secret",
        "g4f-api-key",
        "x-secret",
        "pragma",
        "user-agent",
        "cache-control",
        "accept",
        "accept-language",
        "sec-fetch-site",
        "sec-ch-ua",
        "sec-ch-ua-platform",
        "sec-ch-ua-mobile",
        "sec-fetch-mode",
        "sec-fetch-dest",
    ];
    let method = req.method().as_str().to_string();
    if !ALLOWED.contains(&method.as_str()) {
        return ApiError::new(403, "Method not allowed").into_response();
    }
    let path = req.uri().path().to_string();
    let Some(target) = path.strip_prefix("/api/") else {
        return ApiError::new(400, "Invalid proxy URL").into_response();
    };
    let target = if let Some(query) = req.uri().query() {
        format!("{target}?{query}")
    } else {
        target.to_string()
    };
    let host = url::Url::parse(&target)
        .ok()
        .and_then(|url| url.host_str().map(|h| h.to_ascii_lowercase()))
        .unwrap_or_default();
    if host.is_empty() || !proxy_allowed_host(&host) || !is_safe_url(&target) {
        return ApiError::new(400, "Invalid or disallowed proxy URL").into_response();
    }
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if matches!(method.as_str(), "POST" | "PUT" | "PATCH")
        && content_type != "application/json"
        && content_type != "application/problem+json"
    {
        return ApiError::new(415, "Only JSON requests are supported").into_response();
    }
    let headers = req.headers().clone();
    let body = match axum::body::to_bytes(req.into_body(), 10 * 1024 * 1024).await {
        Ok(body) => body,
        Err(e) => return ApiError::new(413, e.to_string()).into_response(),
    };
    let mut outgoing = st
        .http
        .request(
            reqwest::Method::from_bytes(method.as_bytes()).unwrap_or(reqwest::Method::GET),
            &target,
        )
        .timeout(Duration::from_secs(st.cfg.timeout));
    for (name, value) in req_headers_without(&headers, DROP) {
        outgoing = outgoing.header(name, value);
    }
    if !body.is_empty() {
        outgoing = outgoing.body(body);
    }
    let response = match outgoing.send().await {
        Ok(response) => response,
        Err(e) => return ApiError::new(502, format!("Proxy request failed: {e}")).into_response(),
    };
    let status = response.status();
    let response_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if !response_type.is_empty()
        && response_type != "application/json"
        && response_type != "application/problem+json"
    {
        return ApiError::new(415, "Only JSON responses are supported").into_response();
    }
    let mut builder = Response::builder().status(status);
    for (name, value) in response.headers() {
        let lower = name.as_str().to_ascii_lowercase();
        if lower.starts_with("access-control-")
            || matches!(
                lower.as_str(),
                "connection"
                    | "keep-alive"
                    | "proxy-authenticate"
                    | "proxy-authorization"
                    | "te"
                    | "trailer"
                    | "transfer-encoding"
                    | "upgrade"
                    | "content-length"
                    | "content-encoding"
                    | "set-cookie"
            )
        {
            continue;
        }
        builder = builder.header(name.as_str(), value.as_bytes());
    }
    builder
        .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
        .body(Body::from_stream(response.bytes_stream()))
        .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
}

fn req_headers_without<'a>(
    headers: &'a HeaderMap,
    drop: &'a [&'a str],
) -> impl Iterator<Item = (&'a str, &'a [u8])> + 'a {
    headers.iter().filter_map(move |(name, value)| {
        let lower = name.as_str().to_ascii_lowercase();
        if drop.contains(&lower.as_str()) {
            None
        } else {
            Some((name.as_str(), value.as_bytes()))
        }
    })
}

pub async fn fallback(
    State(st): State<SharedState>,
    Query(_q): Query<std::collections::HashMap<String, String>>,
    req: Request,
) -> Response {
    let path = req.uri().path();
    if path.starts_with("/api/https://") || path.starts_with("/api/http://") {
        return cors_proxy(st, req).await;
    }
    let Some(upstream) = st.cfg.legacy_upstream.clone() else {
        if req.uri().path() == "/" {
            return Redirect::temporary("/v1").into_response();
        }
        return ApiError::new(404, format!("Not found: {}", req.uri().path())).into_response();
    };
    let path_q = req
        .uri()
        .path_and_query()
        .map(|p| p.as_str().to_string())
        .unwrap_or_default();
    let url = format!("{}{}", upstream.trim_end_matches('/'), path_q);
    let method = reqwest::Method::from_bytes(req.method().as_str().as_bytes())
        .unwrap_or(reqwest::Method::GET);
    let mut out = st.http.request(method, &url);
    for (k, v) in req.headers() {
        if k != header::HOST && k != header::CONTENT_LENGTH {
            out = out.header(k.as_str(), v.as_bytes());
        }
    }
    let body = match axum::body::to_bytes(req.into_body(), st.cfg.max_body_bytes).await {
        Ok(b) => b,
        Err(e) => return ApiError::new(413, e.to_string()).into_response(),
    };
    match out.body(body).send().await {
        Ok(resp) => {
            let mut builder = Response::builder().status(status(resp.status().as_u16()));
            for (k, v) in resp.headers() {
                if k != "transfer-encoding" && k != "connection" && k != "content-length" {
                    builder = builder.header(k.as_str(), v.as_bytes());
                }
            }
            builder
                .body(Body::from_stream(resp.bytes_stream()))
                .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
        }
        Err(e) => ApiError::new(502, format!("legacy upstream error: {e}")).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_guard() {
        assert!(is_safe_url("https://example.com/a.png"));
        assert!(!is_safe_url("http://127.0.0.1/x"));
        assert!(!is_safe_url("http://10.0.0.5/x"));
        assert!(!is_safe_url("http://localhost:8080/x"));
        assert!(!is_safe_url("file:///etc/passwd"));
        assert!(!is_safe_url("http://[::1]/x"));
    }

    #[test]
    fn last_user() {
        let m = json!([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": [{"type": "text", "text": "c"}]}]);
        assert_eq!(last_user_message(&m), "c");
    }
}
