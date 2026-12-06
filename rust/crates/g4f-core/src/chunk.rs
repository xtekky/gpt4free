use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::BridgeError;

/// A single chunk yielded by a provider, as described by the bridge worker.
///
/// Plain strings become [RawChunk::Text]; response objects (Reasoning,
/// ToolCalls, Usage, ImageResponse, ...) become [RawChunk::Object] carrying the
/// class hierarchy so Rust can do isinstance-like dispatch.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum RawChunk {
    Text {
        text: String,
    },
    Object {
        #[serde(default)]
        types: Vec<String>,
        #[serde(default)]
        data: Value,
        /// str(chunk)
        #[serde(default, rename = "str")]
        str_value: String,
        /// chunk.to_string() when the class defines it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        string: Option<String>,
    },
    Error {
        error: BridgeError,
    },
}

impl RawChunk {
    pub fn text(text: impl Into<String>) -> Self {
        RawChunk::Text { text: text.into() }
    }

    /// Build an object chunk (mainly useful for tests).
    pub fn object(types: &[&str], data: Value, str_value: impl Into<String>) -> Self {
        RawChunk::Object {
            types: types.iter().map(|t| t.to_string()).collect(),
            data,
            str_value: str_value.into(),
            string: None,
        }
    }

    /// isinstance-like check.
    pub fn is(&self, name: &str) -> bool {
        match self {
            RawChunk::Object { types, .. } => types.iter().any(|t| t == name),
            RawChunk::Text { .. } => name == "str",
            RawChunk::Error { error } => error.is(name) || name == "Exception",
        }
    }

    pub fn data(&self) -> &Value {
        static NULL: Value = Value::Null;
        match self {
            RawChunk::Object { data, .. } => data,
            _ => &NULL,
        }
    }

    pub fn data_map(&self) -> Map<String, Value> {
        self.data().as_object().cloned().unwrap_or_default()
    }

    pub fn field(&self, key: &str) -> Option<&Value> {
        self.data().get(key)
    }

    pub fn field_str(&self, key: &str) -> Option<&str> {
        self.field(key).and_then(Value::as_str)
    }

    /// Equivalent of Python str(chunk).
    pub fn as_str(&self) -> &str {
        match self {
            RawChunk::Text { text } => text,
            RawChunk::Object { str_value, .. } => str_value,
            RawChunk::Error { error } => &error.message,
        }
    }

    /// Equivalent of chunk.to_string() (falls back to str(chunk)).
    pub fn to_display_string(&self) -> &str {
        match self {
            RawChunk::Object {
                string: Some(s), ..
            } => s,
            other => other.as_str(),
        }
    }

    /// The first (most specific) class name.
    pub fn class_name(&self) -> &str {
        match self {
            RawChunk::Object { types, .. } => types.first().map(String::as_str).unwrap_or("object"),
            RawChunk::Text { .. } => "str",
            RawChunk::Error { error } => &error.kind,
        }
    }
}
