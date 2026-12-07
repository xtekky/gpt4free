//! OpenAI-compatible chat completion formatting.
//!
//! Port of async_iter_response() from g4f/client/__init__.py with fixes:
//!
//! * Stop sequences that span chunk boundaries no longer leak into the
//!   stream: we hold back up to (longest stop - 1) bytes until it is safe.
//! * When a stop sequence is found in the accumulated content but not in the
//!   current chunk, the chunk is truncated correctly instead of being sent
//!   whole (the Python version reset the index to 0 and emitted everything).
//! * max_tokens and the fallback usage numbers are based on an estimated
//!   token count instead of the number of chunks received.
//! * Provider finish reasons are honoured and never overwritten by "stop".

use serde_json::{json, Map, Value};

use crate::chunk::RawChunk;
use crate::util;

#[derive(Debug, Clone, Default)]
pub struct CompletionOptions {
    pub stream: bool,
    pub max_tokens: Option<u64>,
    pub stop: Vec<String>,
    /// response_format = {"type": "json_object"}
    pub json_mode: bool,
    /// Requested model (used when the provider does not report one).
    pub model: String,
    /// Estimated prompt tokens (used when the provider does not report usage).
    pub prompt_tokens: u64,
}

impl CompletionOptions {
    /// Read stream / max_tokens / stop / response_format / model from a request body.
    pub fn from_request(body: &Value) -> Self {
        static EMPTY: std::sync::OnceLock<Map<String, Value>> = std::sync::OnceLock::new();
        Self::from_map(
            body.as_object()
                .unwrap_or_else(|| EMPTY.get_or_init(Map::new)),
        )
    }

    /// Same as [CompletionOptions::from_request], without needing an owned
    /// `Value` (avoids cloning request bodies that can carry large media).
    pub fn from_map(body: &Map<String, Value>) -> Self {
        let stop = match body.get("stop") {
            Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
            Some(Value::Array(a)) => a
                .iter()
                .filter_map(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
            _ => vec![],
        };
        Self {
            stream: body.get("stream").and_then(Value::as_bool).unwrap_or(false),
            max_tokens: body
                .get("max_tokens")
                .or_else(|| body.get("max_completion_tokens"))
                .and_then(Value::as_u64)
                .filter(|v| *v > 0),
            stop,
            json_mode: body
                .get("response_format")
                .and_then(|f| f.get("type"))
                .and_then(Value::as_str)
                == Some("json_object"),
            model: body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            prompt_tokens: body
                .get("messages")
                .map(util::estimate_messages_tokens)
                .unwrap_or(0),
        }
    }
}

#[derive(Debug)]
pub struct CompletionBuilder {
    opts: CompletionOptions,
    id: String,
    created: u64,
    content: String,
    /// Number of chars in `content`, kept incrementally so max_tokens checks
    /// are O(chunk) instead of O(total content) per chunk.
    content_chars: u64,
    /// Bytes of content already streamed to the client.
    emitted: usize,
    audio: Option<Value>,
    reasoning: String,
    finish_reason: Option<String>,
    tool_calls: Vec<Value>,
    usage: Option<Map<String, Value>>,
    conversation: Option<Value>,
    provider: Option<String>,
    provider_model: Option<String>,
    headers: Vec<(String, String)>,
    done: bool,
    max_stop: usize,
}

impl CompletionBuilder {
    pub fn new(opts: CompletionOptions) -> Self {
        let max_stop = opts.stop.iter().map(String::len).max().unwrap_or(0);
        Self {
            opts,
            id: format!("chatcmpl-{}", util::completion_id()),
            created: util::unix_time(),
            content: String::new(),
            content_chars: 0,
            emitted: 0,
            audio: None,
            reasoning: String::new(),
            finish_reason: None,
            tool_calls: Vec::new(),
            usage: None,
            conversation: None,
            provider: None,
            provider_model: None,
            headers: Vec::new(),
            done: false,
            max_stop,
        }
    }

    /// True once a stop sequence or the token limit was reached; the caller
    /// should stop reading from the provider.
    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn provider(&self) -> Option<&str> {
        self.provider.as_deref()
    }

    pub fn conversation(&self) -> Option<&Value> {
        self.conversation.as_ref()
    }

    /// Headers reported by the provider (HeadersResponse), filtered to
    /// latin-1 safe values.
    pub fn headers(&self) -> &[(String, String)] {
        &self.headers
    }

    pub fn content(&self) -> &str {
        &self.content
    }

    fn model(&self) -> Value {
        match &self.provider_model {
            Some(m) if !m.is_empty() => Value::String(m.clone()),
            _ if !self.opts.model.is_empty() => Value::String(self.opts.model.clone()),
            _ => Value::Null,
        }
    }

    fn chunk(&self, delta: Value, finish_reason: Option<&str>) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model(),
            "provider": self.provider,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        })
    }

    /// Feed one provider chunk. Returns the OpenAI stream chunks to send
    /// (always empty in non-streaming mode).
    pub fn push(&mut self, chunk: RawChunk) -> Vec<Value> {
        if self.done {
            return vec![];
        }
        match chunk {
            RawChunk::Text { text } => self.push_content(&text),
            // Exceptions yielded (not raised) by providers are informational.
            RawChunk::Error { .. } => vec![],
            object @ RawChunk::Object { .. } => self.push_object(object),
        }
    }

    fn push_object(&mut self, chunk: RawChunk) -> Vec<Value> {
        if chunk.is("FinishReason") {
            if let Some(reason) = chunk.field_str("reason") {
                self.finish_reason = Some(reason.to_string());
            }
            return vec![];
        }
        if chunk.is("BaseConversation") || chunk.is("JsonConversation") {
            self.conversation = Some(chunk.data().clone());
            return vec![];
        }
        if chunk.is("ToolCalls") {
            let list = chunk
                .field("list")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let calls: Vec<Value> = list.iter().map(normalize_tool_call).collect();
            if calls.is_empty() {
                return vec![];
            }
            self.tool_calls.extend(calls.iter().cloned());
            if self.opts.stream {
                return vec![self.chunk(
                    json!({"role": "assistant", "content": null, "tool_calls": calls}),
                    None,
                )];
            }
            return vec![];
        }
        if chunk.is("Usage") {
            self.usage = Some(chunk.data_map());
            return vec![];
        }
        if chunk.is("ProviderInfo") {
            if let Some(name) = chunk.field_str("name") {
                self.provider = Some(name.to_string());
            }
            self.provider_model = chunk.field_str("model").map(String::from);
            return vec![];
        }
        if chunk.is("Reasoning") {
            let text = chunk.as_str();
            if text.is_empty() {
                return vec![];
            }
            if self.opts.stream {
                return vec![self.chunk(
                    json!({"role": "assistant", "content": null, "reasoning": text}),
                    None,
                )];
            }
            self.reasoning.push_str(text);
            return vec![];
        }
        if chunk.is("HeadersResponse") {
            if let Some(map) = chunk.data().as_object() {
                for (k, v) in map {
                    let value = match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    if k.is_ascii() && value.is_ascii() && !k.is_empty() {
                        self.headers.push((k.clone(), value));
                    }
                }
            }
            return vec![];
        }
        if chunk.is("HiddenResponse") || chunk.is("JsonRequest") || chunk.is("JsonResponse") {
            return vec![];
        }
        if chunk.is("AudioResponse") && self.content.is_empty() {
            if let Some(data) = chunk.field_str("data").filter(|d| d.starts_with("data:")) {
                self.audio = Some(json!({
                    "data": data.rsplit(',').next().unwrap_or_default(),
                    "transcript": chunk.field("transcript").cloned().unwrap_or(Value::Null),
                }));
            }
        }
        self.push_content(chunk.as_str())
    }

    fn find_stop(&self) -> Option<usize> {
        if self.opts.stop.is_empty() {
            return None;
        }
        // Only the not-yet-checked tail can contain a new match.
        let from =
            util::floor_char_boundary(&self.content, self.emitted.saturating_sub(self.max_stop));
        self.opts
            .stop
            .iter()
            .filter_map(|word| self.content[from..].find(word.as_str()).map(|i| i + from))
            .min()
    }

    fn push_content(&mut self, text: &str) -> Vec<Value> {
        if text.is_empty() {
            return vec![];
        }
        self.content.push_str(text);
        self.content_chars += util::char_count(text);
        if let Some(pos) = self.find_stop() {
            self.content.truncate(pos);
            self.content_chars = util::char_count(&self.content);
            self.finish_reason = Some("stop".into());
            self.done = true;
        } else if let Some(max) = self.opts.max_tokens {
            if self.content_chars.div_ceil(4) >= max {
                self.finish_reason = Some("length".into());
                self.done = true;
            }
        }
        if !self.opts.stream {
            return vec![];
        }
        let safe_end = if self.done || self.max_stop == 0 {
            self.content.len()
        } else {
            util::floor_char_boundary(
                &self.content,
                self.content.len().saturating_sub(self.max_stop - 1),
            )
            .max(self.emitted)
        };
        if safe_end > self.emitted {
            let piece = self.content[self.emitted..safe_end].to_string();
            self.emitted = safe_end;
            return vec![self.chunk(json!({"role": "assistant", "content": piece}), None)];
        }
        vec![]
    }

    fn usage_value(&self) -> Value {
        let completion_estimate =
            self.content_chars.div_ceil(4) + util::estimate_tokens(&self.reasoning);
        let mut usage = self.usage.clone().unwrap_or_default();
        let get = |u: &Map<String, Value>, k: &str| u.get(k).and_then(Value::as_u64);
        let prompt = get(&usage, "prompt_tokens").unwrap_or(if self.usage.is_some() {
            0
        } else {
            self.opts.prompt_tokens
        });
        let completion = get(&usage, "completion_tokens").unwrap_or(if self.usage.is_some() {
            0
        } else {
            completion_estimate
        });
        let total = get(&usage, "total_tokens").unwrap_or(prompt + completion);
        usage.insert("prompt_tokens".into(), prompt.into());
        usage.insert("completion_tokens".into(), completion.into());
        usage.insert("total_tokens".into(), total.into());
        if !usage
            .get("prompt_tokens_details")
            .is_some_and(Value::is_object)
        {
            usage.insert("prompt_tokens_details".into(), json!({"cached_tokens": 0}));
        }
        if !usage
            .get("completion_tokens_details")
            .is_some_and(Value::is_object)
        {
            usage.insert("completion_tokens_details".into(), json!({}));
        }
        let cost = ["estimated_cost", "market_cost", "pollen_cost"]
            .iter()
            .filter_map(|k| {
                usage
                    .get(*k)
                    .filter(|v| v.as_f64().is_some_and(|f| f != 0.0))
                    .cloned()
            })
            .next();
        usage.remove("market_cost");
        usage.remove("pollen_cost");
        match cost {
            Some(c) => usage.insert("estimated_cost".into(), c),
            None => usage.remove("estimated_cost"),
        };
        Value::Object(usage)
    }

    fn final_finish_reason(&self) -> String {
        if !self.tool_calls.is_empty() && self.finish_reason.as_deref().is_none_or(|r| r == "stop")
        {
            return "tool_calls".into();
        }
        self.finish_reason.clone().unwrap_or_else(|| "stop".into())
    }

    /// Finish the response.
    ///
    /// Streaming: returns the remaining content chunks (if any were held back
    /// for stop detection) followed by the final chunk with finish_reason and
    /// usage. Non-streaming: returns a single chat.completion object.
    pub fn finish(&mut self) -> Vec<Value> {
        self.done = true;
        let finish_reason = self.final_finish_reason();
        let usage = self.usage_value();
        if self.opts.stream {
            let mut out = Vec::new();
            if self.emitted < self.content.len() {
                let piece = self.content[self.emitted..].to_string();
                self.emitted = self.content.len();
                out.push(self.chunk(json!({"role": "assistant", "content": piece}), None));
            }
            let mut last = self.chunk(
                json!({"role": "assistant", "content": ""}),
                Some(&finish_reason),
            );
            last["usage"] = usage;
            if let Some(c) = &self.conversation {
                last["conversation"] = c.clone();
            }
            out.push(last);
            return out;
        }
        let content = if self.opts.json_mode {
            util::filter_json(&self.content)
        } else {
            self.content.clone()
        };
        let mut message = json!({"role": "assistant", "content": content});
        if !self.reasoning.is_empty() {
            message["reasoning"] = Value::String(self.reasoning.clone());
        }
        if !self.tool_calls.is_empty() {
            message["tool_calls"] = Value::Array(self.tool_calls.clone());
        }
        if let Some(audio) = &self.audio {
            message["audio"] = audio.clone();
        }
        let mut completion = json!({
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model(),
            "provider": self.provider,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": usage,
        });
        if let Some(c) = &self.conversation {
            completion["conversation"] = c.clone();
        }
        vec![completion]
    }
}

/// Normalise a provider tool call to the OpenAI schema (arguments must be a
/// JSON encoded string, type defaults to "function", index defaults to 0).
pub fn normalize_tool_call(call: &Value) -> Value {
    let mut call = call.as_object().cloned().unwrap_or_default();
    let mut function = call
        .get("function")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let arguments = match function.remove("arguments") {
        Some(Value::String(s)) => s,
        Some(Value::Null) | None => "{}".to_string(),
        Some(other) => other.to_string(),
    };
    function.insert("arguments".into(), Value::String(arguments));
    function
        .entry("name")
        .or_insert(Value::String(String::new()));
    call.insert("function".into(), Value::Object(function));
    call.entry("index").or_insert(Value::from(0));
    call.entry("type")
        .or_insert(Value::String("function".into()));
    if !call.get("id").is_some_and(Value::is_string) {
        call.insert(
            "id".into(),
            Value::String(format!("call_{}", &util::completion_id()[..24])),
        );
    }
    Value::Object(call)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(stream: bool) -> CompletionOptions {
        CompletionOptions {
            stream,
            model: "m".into(),
            ..Default::default()
        }
    }

    fn contents(chunks: &[Value]) -> String {
        chunks
            .iter()
            .filter_map(|c| {
                c.pointer("/choices/0/delta/content")
                    .and_then(Value::as_str)
            })
            .collect()
    }

    #[test]
    fn non_stream_basic() {
        let mut b = CompletionBuilder::new(opts(false));
        b.push(RawChunk::object(
            &["ProviderInfo", "HiddenResponse"],
            json!({"name": "P", "model": "pm"}),
            "",
        ));
        b.push(RawChunk::text("Hello "));
        b.push(RawChunk::object(
            &["Reasoning", "ResponseType"],
            json!({"token": "hmm"}),
            "hmm",
        ));
        b.push(RawChunk::text("world"));
        let out = b.finish();
        assert_eq!(out.len(), 1);
        let c = &out[0];
        assert_eq!(c["object"], "chat.completion");
        assert_eq!(c["provider"], "P");
        assert_eq!(c["model"], "pm");
        assert_eq!(c["choices"][0]["message"]["content"], "Hello world");
        assert_eq!(c["choices"][0]["message"]["reasoning"], "hmm");
        assert_eq!(c["choices"][0]["finish_reason"], "stop");
        assert!(c["usage"]["total_tokens"].as_u64().unwrap() > 0);
    }

    #[test]
    fn stream_stop_across_chunks_does_not_leak() {
        let mut o = opts(true);
        o.stop = vec!["STOP".into()];
        let mut b = CompletionBuilder::new(o);
        let mut all = Vec::new();
        for piece in ["Hello ST", "OP and more"] {
            all.extend(b.push(RawChunk::text(piece)));
        }
        assert!(b.is_done());
        all.extend(b.finish());
        assert_eq!(contents(&all), "Hello ");
        assert_eq!(all.last().unwrap()["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn stream_stop_inside_chunk_truncates_chunk() {
        let mut o = opts(true);
        o.stop = vec!["\n\n".into()];
        let mut b = CompletionBuilder::new(o);
        let mut all = b.push(RawChunk::text("abc"));
        all.extend(b.push(RawChunk::text("def\n\nignored")));
        all.extend(b.finish());
        assert_eq!(contents(&all), "abcdef");
    }

    #[test]
    fn stream_without_stop_emits_immediately() {
        let mut b = CompletionBuilder::new(opts(true));
        let first = b.push(RawChunk::text("Hi"));
        assert_eq!(contents(&first), "Hi");
        let fin = b.finish();
        assert_eq!(fin.len(), 1);
        assert_eq!(fin[0]["choices"][0]["finish_reason"], "stop");
        assert!(fin[0]["usage"].is_object());
    }

    #[test]
    fn tool_calls_are_normalised() {
        let mut b = CompletionBuilder::new(opts(false));
        b.push(RawChunk::object(
            &["ToolCalls", "HiddenResponse"],
            json!({"list": [{"id": "call_1", "function": {"name": "f", "arguments": {"x": 1}}}]}),
            "",
        ));
        let c = &b.finish()[0];
        assert_eq!(c["choices"][0]["finish_reason"], "tool_calls");
        let call = &c["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["arguments"], "{\"x\":1}");
    }

    #[test]
    fn provider_usage_wins_and_costs_merge() {
        let mut b = CompletionBuilder::new(opts(false));
        b.push(RawChunk::text("x"));
        b.push(RawChunk::object(
            &["Usage"],
            json!({"prompt_tokens": 5, "completion_tokens": 7, "pollen_cost": 0.5}),
            "",
        ));
        let c = &b.finish()[0];
        assert_eq!(c["usage"]["prompt_tokens"], 5);
        assert_eq!(c["usage"]["total_tokens"], 12);
        assert_eq!(c["usage"]["estimated_cost"], 0.5);
        assert!(c["usage"].get("pollen_cost").is_none());
    }

    #[test]
    fn provider_finish_reason_is_kept() {
        let mut b = CompletionBuilder::new(opts(false));
        b.push(RawChunk::text("x"));
        b.push(RawChunk::object(
            &["FinishReason", "HiddenResponse"],
            json!({"reason": "length"}),
            "",
        ));
        assert_eq!(b.finish()[0]["choices"][0]["finish_reason"], "length");
    }

    #[test]
    fn json_mode_strips_fences() {
        let mut o = opts(false);
        o.json_mode = true;
        let mut b = CompletionBuilder::new(o);
        b.push(RawChunk::text("```json\n{\"ok\":true}\n```"));
        assert_eq!(
            b.finish()[0]["choices"][0]["message"]["content"],
            "{\"ok\":true}"
        );
    }

    #[test]
    fn hidden_and_errors_are_skipped() {
        let mut b = CompletionBuilder::new(opts(true));
        assert!(b
            .push(RawChunk::object(
                &["DebugResponse", "HiddenResponse"],
                json!({"log": "x"}),
                ""
            ))
            .is_empty());
        assert!(b
            .push(RawChunk::Error {
                error: crate::BridgeError::new("E", "m")
            })
            .is_empty());
        assert!(b.push(RawChunk::text("")).is_empty());
    }

    #[test]
    fn options_from_request() {
        let o = CompletionOptions::from_request(
            &json!({"stream": true, "stop": "x", "max_tokens": 0, "response_format": {"type": "json_object"}}),
        );
        assert!(o.stream && o.json_mode);
        assert_eq!(o.stop, vec!["x".to_string()]);
        assert_eq!(o.max_tokens, None);
    }
}
