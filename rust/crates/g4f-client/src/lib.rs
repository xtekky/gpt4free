//! Minimal async client for an OpenAI-compatible gpt4free server.

use futures::stream::BoxStream;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    #[error("network error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("server returned {status}: {message}")]
    Api { status: u16, message: String },
    #[error("invalid response: {0}")]
    Decode(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub web_search: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
}

/// One decoded streaming delta.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Content(String),
    Reasoning(String),
    Provider {
        provider: Option<String>,
        model: Option<String>,
    },
    Finish(String),
}

#[derive(Clone)]
pub struct Client {
    base_url: String,
    api_key: Option<String>,
    http: reqwest::Client,
}

impl Client {
    pub fn new(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let http = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .build()
            .expect("reqwest client");
        Self {
            base_url,
            api_key,
            http,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    fn auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.api_key {
            Some(k) if !k.is_empty() => req.bearer_auth(k),
            _ => req,
        }
    }

    async fn check(resp: reqwest::Response) -> Result<reqwest::Response, ClientError> {
        if resp.status().is_success() {
            return Ok(resp);
        }
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        let message = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| {
                v.pointer("/error/message")
                    .and_then(Value::as_str)
                    .map(String::from)
            })
            .unwrap_or(text);
        Err(ClientError::Api { status, message })
    }

    pub async fn models(&self) -> Result<Vec<String>, ClientError> {
        self.model_ids("/v1/models").await
    }

    /// Models exposed by one provider (the server refreshes this list on demand).
    pub async fn models_for(&self, provider: &str) -> Result<Vec<String>, ClientError> {
        let path = format!("/api/{}/models", provider.trim());
        self.model_ids(&path).await
    }

    async fn model_ids(&self, path: &str) -> Result<Vec<String>, ClientError> {
        let resp = Self::check(
            self.auth(self.http.get(self.url(path)))
                .send()
                .await?,
        )
        .await?;
        let v: Value = resp.json().await?;
        Ok(v["data"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|m| m["id"].as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default())
    }

    pub async fn providers(&self) -> Result<Vec<Value>, ClientError> {
        let resp = Self::check(
            self.auth(self.http.get(self.url("/v1/providers")))
                .send()
                .await?,
        )
        .await?;
        let v: Value = resp.json().await?;
        Ok(v.as_array().cloned().unwrap_or_default())
    }

    /// Non-streaming completion; returns the assistant text.
    pub async fn complete(&self, req: &ChatRequest) -> Result<Value, ClientError> {
        let mut body = serde_json::to_value(req).map_err(|e| ClientError::Decode(e.to_string()))?;
        body["stream"] = json!(false);
        let resp = Self::check(
            self.auth(self.http.post(self.url("/v1/chat/completions")).json(&body))
                .send()
                .await?,
        )
        .await?;
        Ok(resp.json().await?)
    }

    /// Streaming completion as a stream of [Delta]s.
    pub async fn stream(
        &self,
        req: &ChatRequest,
    ) -> Result<BoxStream<'static, Result<Delta, ClientError>>, ClientError> {
        let mut body = serde_json::to_value(req).map_err(|e| ClientError::Decode(e.to_string()))?;
        body["stream"] = json!(true);
        let resp = Self::check(
            self.auth(self.http.post(self.url("/v1/chat/completions")).json(&body))
                .send()
                .await?,
        )
        .await?;
        let mut parser = SseParser::default();
        let bytes = resp.bytes_stream();
        Ok(bytes
            .map(move |chunk| match chunk {
                Ok(b) => parser.feed(&b).into_iter().map(Ok).collect::<Vec<_>>(),
                Err(e) => vec![Err(ClientError::Http(e))],
            })
            .flat_map(futures::stream::iter)
            .filter_map(|item| async move {
                match item {
                    Ok(data) => decode_event(&data).transpose(),
                    Err(e) => Some(Err(e)),
                }
            })
            .flat_map(|r: Result<Vec<Delta>, ClientError>| {
                futures::stream::iter(match r {
                    Ok(v) => v.into_iter().map(Ok).collect::<Vec<_>>(),
                    Err(e) => vec![Err(e)],
                })
            })
            .boxed())
    }
}

/// Decode one SSE data payload into deltas. Returns Ok(None) for [DONE].
pub fn decode_event(data: &str) -> Result<Option<Vec<Delta>>, ClientError> {
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(None);
    }
    let v: Value = serde_json::from_str(data).map_err(|e| ClientError::Decode(e.to_string()))?;
    if let Some(msg) = v.pointer("/error/message").and_then(Value::as_str) {
        return Err(ClientError::Api {
            status: 500,
            message: msg.to_string(),
        });
    }
    let mut out = Vec::new();
    let provider = v.get("provider").and_then(Value::as_str).map(String::from);
    let model = v.get("model").and_then(Value::as_str).map(String::from);
    if provider.is_some() || model.is_some() {
        out.push(Delta::Provider { provider, model });
    }
    let choice = &v["choices"][0];
    if let Some(r) = choice.pointer("/delta/reasoning").and_then(Value::as_str) {
        if !r.is_empty() {
            out.push(Delta::Reasoning(r.to_string()));
        }
    }
    if let Some(c) = choice.pointer("/delta/content").and_then(Value::as_str) {
        if !c.is_empty() {
            out.push(Delta::Content(c.to_string()));
        }
    }
    if let Some(f) = choice.get("finish_reason").and_then(Value::as_str) {
        out.push(Delta::Finish(f.to_string()));
    }
    Ok(Some(out))
}

/// Incremental parser for text/event-stream bodies (handles frames split
/// across network chunks and multi-line data fields).
#[derive(Default)]
pub struct SseParser {
    buf: String,
}

impl SseParser {
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buf.push_str(&String::from_utf8_lossy(bytes));
        let mut events = Vec::new();
        loop {
            let normalized = self.buf.replace("\r\n", "\n");
            if normalized.len() != self.buf.len() {
                self.buf = normalized;
            }
            let Some(pos) = self.buf.find("\n\n") else {
                break;
            };
            let frame: String = self.buf.drain(..pos + 2).collect();
            let data: Vec<&str> = frame
                .lines()
                .filter_map(|l| l.strip_prefix("data:"))
                .map(|l| l.strip_prefix(' ').unwrap_or(l))
                .collect();
            if !data.is_empty() {
                events.push(data.join("\n"));
            }
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_split_frames() {
        let mut p = SseParser::default();
        assert!(p.feed(b"data: {\"a\"").is_empty());
        let ev = p.feed(b":1}\n\ndata: [DONE]\n\n");
        assert_eq!(ev, vec!["{\"a\":1}".to_string(), "[DONE]".to_string()]);
    }

    #[test]
    fn decode() {
        let d = decode_event(r#"{"provider":"P","model":"m","choices":[{"delta":{"content":"hi"},"finish_reason":null}]}"#).unwrap().unwrap();
        assert_eq!(d[1], Delta::Content("hi".into()));
        assert!(decode_event("[DONE]").unwrap().is_none());
        assert!(decode_event(r#"{"error":{"message":"x"}}"#).is_err());
    }
}
