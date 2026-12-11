//! Mapping of provider chunks to the event stream consumed by the web GUI
//! (POST /backend-api/v2/conversation).
//!
//! Port of _create_response_stream() in g4f/gui/server/api.py. Fixes:
//! * The provider name is read from ProviderInfo.name (the Python version read
//!   a non-existent "provider" attribute, so conversations from retry
//!   providers were stored under the wrong key).

use serde_json::{json, Map, Value};

use crate::chunk::RawChunk;
use crate::error::BridgeError;

/// Build {"type": t, t: content, ...extra} like Api._format_json().
pub fn format_event(kind: &str, content: Option<Value>, extra: Map<String, Value>) -> Value {
    let mut out = Map::new();
    out.insert("type".into(), Value::String(kind.into()));
    if let Some(c) = content {
        out.insert(kind.into(), c);
    }
    for (k, v) in extra {
        out.insert(k, v);
    }
    Value::Object(out)
}

fn ev(kind: &str, content: Value) -> GuiOut {
    GuiOut::Event(format_event(kind, Some(content), Map::new()))
}

fn ev_extra(kind: &str, content: Option<Value>, extra: Value) -> GuiOut {
    GuiOut::Event(format_event(
        kind,
        content,
        extra.as_object().cloned().unwrap_or_default(),
    ))
}

/// What the server should do with a mapped chunk.
#[derive(Debug, Clone, PartialEq)]
pub enum GuiOut {
    /// Send this event as-is.
    Event(Value),
    /// Generated media that should be downloaded into the local media dir
    /// before being shown (falls back to fallback_content on failure).
    Media {
        is_image: bool,
        urls: Vec<String>,
        alt: String,
        options: Map<String, Value>,
        fallback_content: String,
    },
}

#[derive(Debug, Default)]
pub struct GuiStream {
    pub provider: Option<String>,
    pub model: Option<String>,
}

impl GuiStream {
    pub fn new(provider: Option<String>, model: Option<String>) -> Self {
        Self { provider, model }
    }

    pub fn map(&mut self, chunk: &RawChunk) -> Vec<GuiOut> {
        let s = |v: &str| Value::String(v.to_string());
        let field = |k: &str| chunk.field(k).cloned().unwrap_or(Value::Null);
        if let RawChunk::Error { error } = chunk {
            return vec![ev_extra(
                "message",
                Some(s(&error.display_message())),
                json!({"error": error.kind}),
            )];
        }
        if let RawChunk::Text { text } = chunk {
            return vec![ev("content", s(text))];
        }
        if chunk.is("ProviderInfo") {
            if let Some(m) = chunk.field_str("model").filter(|m| !m.is_empty()) {
                self.model = Some(m.to_string());
            }
            if let Some(name) = chunk.field_str("name") {
                self.provider = Some(name.to_string());
            }
            let mut data = chunk.data_map();
            let has_model = data
                .get("model")
                .is_some_and(|m| m.as_str().is_some_and(|m| !m.is_empty()));
            if !has_model {
                data.insert(
                    "model".into(),
                    self.model.clone().map(Value::String).unwrap_or(Value::Null),
                );
            }
            return vec![ev("provider", Value::Object(data))];
        }
        if chunk.is("JsonConversation") {
            return match &self.provider {
                Some(p) if p == "AnyProvider" => vec![ev("conversation", chunk.data().clone())],
                Some(p) => vec![ev(
                    "conversation",
                    json!({ p.clone(): chunk.data().clone() }),
                )],
                None => vec![],
            };
        }
        if chunk.is("RequestLogin") || chunk.is("PreviewResponse") {
            return vec![ev("preview", s(chunk.to_display_string()))];
        }
        if chunk.is("ImagePreview") {
            return vec![ev_extra(
                "preview",
                Some(s(chunk.to_display_string())),
                json!({"urls": field("urls"), "alt": field("alt")}),
            )];
        }
        if chunk.is("MediaResponse") {
            let urls = match chunk.field("urls") {
                Some(Value::String(u)) => vec![u.clone()],
                Some(Value::Array(a)) => a
                    .iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect(),
                _ => vec![],
            };
            return vec![GuiOut::Media {
                is_image: chunk.is("ImageResponse"),
                urls,
                alt: chunk.field_str("alt").unwrap_or_default().to_string(),
                options: chunk
                    .field("options")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default(),
                fallback_content: chunk.as_str().to_string(),
            }];
        }
        if chunk.is("SynthesizeData") {
            return vec![ev("synthesize", chunk.data().clone())];
        }
        if chunk.is("TitleGeneration") {
            return vec![ev("title", field("title"))];
        }
        if chunk.is("Parameters") {
            return vec![ev("parameters", chunk.data().clone())];
        }
        if chunk.is("FinishReason") {
            return vec![ev("finish", chunk.data().clone())];
        }
        if chunk.is("Usage") {
            return vec![ev_extra(
                "usage",
                Some(chunk.data().clone()),
                json!({"model": self.model, "provider": self.provider}),
            )];
        }
        if chunk.is("Reasoning") {
            return vec![ev_extra("reasoning", None, chunk.data().clone())];
        }
        if chunk.is("YouTubeResponse") {
            return vec![ev("content", s(chunk.to_display_string()))];
        }
        if chunk.is("AudioResponse") {
            return vec![ev_extra(
                "content",
                Some(s(chunk.as_str())),
                json!({"data": field("data")}),
            )];
        }
        if chunk.is("SuggestedFollowups") {
            return vec![ev("suggestions", field("suggestions"))];
        }
        if chunk.is("DebugResponse") {
            return vec![ev("log", field("log"))];
        }
        if chunk.is("ContinueResponse") {
            return vec![ev("continue", field("text"))];
        }
        if chunk.is("VariantResponse") {
            return vec![ev("variant", field("text"))];
        }
        if chunk.is("ToolCalls") {
            return vec![ev("tool_calls", field("list"))];
        }
        if chunk.is("RawResponse") {
            let kind = chunk.field_str("type").unwrap_or("raw").to_string();
            return vec![ev_extra(&kind, None, chunk.data().clone())];
        }
        if chunk.is("JsonRequest") {
            return vec![ev("request", chunk.data().clone())];
        }
        if chunk.is("JsonResponse") {
            return vec![ev("response", chunk.data().clone())];
        }
        if chunk.is("PlainTextResponse") {
            return vec![ev("response", field("text"))];
        }
        if chunk.is("HeadersResponse") {
            return vec![ev("headers", chunk.data().clone())];
        }
        // Hidden responses we don't know about render as "" - don't spam the GUI.
        if chunk.is("HiddenResponse") && chunk.as_str().is_empty() {
            return vec![];
        }
        vec![ev("content", s(chunk.as_str()))]
    }

    /// Event for an error raised by the provider.
    pub fn error(&self, error: &BridgeError) -> Value {
        let kind = if error.is("MissingAuthError") {
            "auth"
        } else {
            "error"
        };
        format_event(
            kind,
            Some(Value::String(error.kind.clone())),
            json!({"message": error.display_message()})
                .as_object()
                .cloned()
                .unwrap_or_default(),
        )
    }
}

/// Serialise a GUI event as an SSE frame (event: type / data: json).
pub fn sse_frame(event: &Value) -> String {
    let kind = event
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("message");
    format!("event: {kind}\ndata: {event}\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_then_conversation_uses_reported_name() {
        let mut g = GuiStream::new(Some("AnyProvider".into()), Some("gpt-4o".into()));
        let out = g.map(&RawChunk::object(
            &["ProviderInfo", "HiddenResponse"],
            json!({"name": "Copilot", "model": ""}),
            "",
        ));
        match &out[0] {
            GuiOut::Event(e) => {
                assert_eq!(e["type"], "provider");
                assert_eq!(e["provider"]["model"], "gpt-4o");
            }
            _ => panic!(),
        }
        let out = g.map(&RawChunk::object(
            &["JsonConversation", "BaseConversation"],
            json!({"id": 1}),
            "",
        ));
        assert_eq!(
            out[0],
            GuiOut::Event(json!({"type": "conversation", "conversation": {"Copilot": {"id": 1}}}))
        );
    }

    #[test]
    fn text_reasoning_media() {
        let mut g = GuiStream::default();
        assert_eq!(
            g.map(&RawChunk::text("hi")),
            vec![GuiOut::Event(json!({"type": "content", "content": "hi"}))]
        );
        assert_eq!(
            g.map(&RawChunk::object(
                &["Reasoning"],
                json!({"token": "t"}),
                "t"
            )),
            vec![GuiOut::Event(json!({"type": "reasoning", "token": "t"}))]
        );
        let out = g.map(&RawChunk::object(
            &["ImageResponse", "MediaResponse"],
            json!({"urls": "u", "alt": "a"}),
            "md",
        ));
        assert!(
            matches!(&out[0], GuiOut::Media { is_image: true, urls, .. } if urls == &vec!["u".to_string()])
        );
        assert!(g
            .map(&RawChunk::object(
                &["AuthResult", "HiddenResponse"],
                json!({}),
                ""
            ))
            .is_empty());
    }

    #[test]
    fn errors() {
        let g = GuiStream::default();
        let e = g.error(&BridgeError::new("MissingAuthError", "login"));
        assert_eq!(e["type"], "auth");
        assert_eq!(e["message"], "MissingAuthError: login");
        assert!(sse_frame(&e).starts_with("event: auth\ndata: {"));
    }
}
