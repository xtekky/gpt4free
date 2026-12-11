use rand::{distributions::Alphanumeric, Rng};

/// Random completion id (28 alphanumerics, like the Python client).
pub fn completion_id() -> String {
    rand::thread_rng()
        .sample_iter(&Alphanumeric)
        .take(28)
        .map(char::from)
        .collect()
}

pub fn unix_time() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

/// Rough token estimate (~4 characters per token). Used when the provider does
/// not report usage. The Python client counted *chunks* instead, which made
/// usage numbers and max_tokens meaningless.
pub fn estimate_tokens(text: &str) -> u64 {
    char_count(text).div_ceil(4)
}

/// Number of chars (Unicode scalar values) in `text`.
///
/// Counts the bytes that are not UTF-8 continuation bytes, which the compiler
/// vectorises; noticeably faster than `chars().count()` on long content.
#[inline]
pub fn char_count(text: &str) -> u64 {
    text.as_bytes()
        .iter()
        .filter(|&&b| (b as i8) >= -0x40)
        .count() as u64
}

/// Estimate prompt tokens from an OpenAI messages array.
pub fn estimate_messages_tokens(messages: &serde_json::Value) -> u64 {
    fn walk(v: &serde_json::Value, acc: &mut u64) {
        match v {
            serde_json::Value::String(s) => {
                if !s.starts_with("data:") {
                    *acc += estimate_tokens(s)
                }
            }
            serde_json::Value::Array(a) => a.iter().for_each(|x| walk(x, acc)),
            serde_json::Value::Object(o) => {
                for (k, x) in o {
                    if k == "content" || k == "text" {
                        walk(x, acc)
                    }
                }
            }
            _ => {}
        }
    }
    let mut acc = 0;
    walk(messages, &mut acc);
    acc
}

/// Port of filter_markdown(): extract the first fenced code block whose tag is
/// in allowed_types (an empty tag matches ""). Returns default otherwise.
pub fn filter_markdown(
    text: &str,
    allowed_types: Option<&[&str]>,
    default: Option<String>,
) -> Option<String> {
    let Some(start) = text.find("```") else {
        return default;
    };
    let Some(first_nl) = text[start + 3..].find('\n').map(|i| i + start + 3) else {
        return default;
    };
    let tag =
        text[start + 3..first_nl].trim_matches(|c| c == '\r' || c == '\n' || c == '\t' || c == ' ');
    if let Some(allowed) = allowed_types {
        if !allowed.contains(&tag) {
            return default;
        }
    }
    let body = &text[first_nl + 1..];
    let code = match body.find("\n```") {
        Some(end) => body[..end].trim_end_matches('\r'),
        None => body.strip_suffix("```").unwrap_or(body),
    };
    Some(code.to_string())
}

/// Port of filter_json() used for response_format = json_object.
pub fn filter_json(text: &str) -> String {
    let default = text
        .trim_matches(|c| c == '^' || c == '\n' || c == ' ')
        .to_string();
    filter_markdown(text, Some(&["", "json"]), Some(default.clone())).unwrap_or(default)
}

/// Largest index <= i that is a char boundary.
pub fn floor_char_boundary(s: &str, mut i: usize) -> usize {
    if i >= s.len() {
        return s.len();
    }
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Make a user supplied file name safe to use as a single path component.
pub fn secure_filename(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or("");
    let cleaned: String = base
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    cleaned.trim_start_matches('.').chars().take(200).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_filter() {
        assert_eq!(filter_json("```json\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(filter_json("  {\"a\":1}\n"), "{\"a\":1}");
        assert_eq!(filter_json("```\n[1]\n``` trailing"), "[1]");
        assert_eq!(filter_json("```python\nx\n```"), "```python\nx\n```");
    }

    #[test]
    fn filenames() {
        assert_eq!(secure_filename("../../etc/passwd"), "passwd");
        assert_eq!(secure_filename("..hidden"), "hidden");
        assert_eq!(secure_filename("a b?.png"), "a_b_.png");
    }

    #[test]
    fn tokens() {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcde"), 2);
        for s in [
            "",
            "abc",
            "привет",
            "日本語テキスト",
            "emoji 🚀🦀 mix",
            "a\u{10FFFF}b",
        ] {
            assert_eq!(char_count(s), s.chars().count() as u64, "{s}");
        }
        let m = serde_json::json!([{"role": "user", "content": "abcdefgh"}, {"role": "user", "content": [{"type": "text", "text": "abcd"}]}]);
        assert_eq!(estimate_messages_tokens(&m), 3);
    }
}
