//! Request handlers.

use std::convert::Infallible;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Multipart, Path, Query, Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::Json;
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

fn bridge_err(e: BridgeError) -> ApiError {
    ApiError::from_bridge(&e, None, None)
}

// --------------------------------------------------------------------------
// Models & providers
// --------------------------------------------------------------------------

async fn cached(
    st: &SharedState,
    key: &str,
    ttl: Duration,
    op: &str,
    params: Value,
) -> ApiResult<Value> {
    if let Some(v) = st.cache.get(key, ttl).await {
        return Ok(v);
    }
    let v = st.bridge.call(op, params).await.map_err(bridge_err)?;
    st.cache.put(key, v.clone()).await;
    Ok(v)
}

fn model_id(m: &Value) -> Option<String> {
    match m {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => o.get("id").and_then(Value::as_str).map(String::from),
        _ => None,
    }
}

pub async fn models(State(st): State<SharedState>) -> ApiResult<Json<Value>> {
    let v = cached(&st, "models", MODELS_TTL, "models", json!({})).await?;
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
    Ok(Json(json!({"object": "list", "data": data})))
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

pub async fn providers(State(st): State<SharedState>) -> ApiResult<Json<Value>> {
    let v = cached(&st, "providers", PROVIDERS_TTL, "providers", json!({})).await?;
    let list: Vec<Value> = v
        .as_array()
        .map(|a| {
            a.iter()
                .filter(|p| p["name"] != "AnyProvider")
                .map(|p| json!({"id": p["name"], "object": "provider", "created": 0, "url": p["url"], "label": p["label"]}))
                .collect()
        })
        .unwrap_or_default();
    Ok(Json(Value::Array(list)))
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
    if !body
        .get("provider")
        .is_some_and(|p| p.as_str().is_some_and(|p| !p.is_empty()))
    {
        match &st.cfg.default_provider {
            Some(p) => body.insert("provider".into(), Value::String(p.clone())),
            None => body.remove("provider"),
        };
    }
    if !body
        .get("model")
        .is_some_and(|m| m.as_str().is_some_and(|m| !m.is_empty()))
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
    let opts = CompletionOptions::from_request(&Value::Object(body.clone()));
    Ok((body, opts, conversation_id, provider_key))
}

fn sse(data: &Value) -> Bytes {
    Bytes::from(format!("data: {data}\n\n"))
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
    if !body
        .get("prompt")
        .is_some_and(|p| p.as_str().is_some_and(|p| !p.trim().is_empty()))
    {
        return ApiError::new(422, "\"prompt\" is required").into_response();
    }
    if let Some(p) = provider {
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

pub async fn gui_providers(State(st): State<SharedState>) -> ApiResult<Json<Value>> {
    Ok(Json(
        cached(&st, "providers", PROVIDERS_TTL, "providers", json!({})).await?,
    ))
}

pub async fn gui_models(State(st): State<SharedState>) -> ApiResult<Json<Value>> {
    let v = cached(&st, "models", MODELS_TTL, "models", json!({})).await?;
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
    Ok(Json(Value::Array(list)))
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
    } else {
        match st.cache.get(&key, MODELS_TTL).await {
            Some(v) => Ok(v),
            None => {
                let r = st
                    .bridge
                    .call("models", json!({"provider": provider}))
                    .await;
                if let Ok(v) = &r {
                    st.cache.put(&key, v.clone()).await;
                }
                r
            }
        }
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
// Fallback: proxy routes that are not ported yet to a legacy Python server.
// --------------------------------------------------------------------------

pub async fn fallback(
    State(st): State<SharedState>,
    Query(_q): Query<std::collections::HashMap<String, String>>,
    req: Request,
) -> Response {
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
