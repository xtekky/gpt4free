use serde::{Deserialize, Serialize};

/// An error reported by the provider bridge (a Python exception) or produced
/// by the Rust runtime itself.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, thiserror::Error)]
#[error("{kind}: {message}")]
pub struct BridgeError {
    /// Exception class name, e.g. "MissingAuthError".
    #[serde(rename = "type")]
    pub kind: String,
    /// The exception MRO (class names), used for isinstance-like checks.
    #[serde(default)]
    pub types: Vec<String>,
    pub message: String,
}

impl BridgeError {
    pub fn new(kind: impl Into<String>, message: impl Into<String>) -> Self {
        let kind = kind.into();
        Self {
            types: vec![kind.clone()],
            kind,
            message: message.into(),
        }
    }

    /// isinstance-style check against the Python exception hierarchy.
    pub fn is(&self, name: &str) -> bool {
        self.kind == name || self.types.iter().any(|t| t == name)
    }

    /// HTTP status that matches the behaviour of the original FastAPI app.
    pub fn status(&self) -> u16 {
        if self.is("ModelNotFoundError") || self.is("ProviderNotFoundError") {
            404
        } else if self.is("MissingAuthError") || self.is("NoValidHarFileError") {
            401
        } else if self.is("PaymentRequiredError") {
            402
        } else if self.is("ModelNotAllowedError") {
            403
        } else if self.is("RateLimitError") {
            429
        } else if self.is("BadRequestError") || self.is("ValidationError") {
            400
        } else if self.is("TimeoutError") {
            504
        } else {
            500
        }
    }

    /// "Type: message" like get_error_message() in the Python GUI.
    pub fn display_message(&self) -> String {
        if self.message.starts_with(&format!("{}:", self.kind)) {
            self.message.clone()
        } else {
            format!("{}: {}", self.kind, self.message)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_mapping_uses_mro() {
        let mut e = BridgeError::new("CloudflareError", "blocked");
        assert_eq!(e.status(), 500);
        e.types = vec!["RateLimitError".into()];
        assert_eq!(e.status(), 429);
        assert_eq!(BridgeError::new("MissingAuthError", "x").status(), 401);
        assert_eq!(BridgeError::new("ModelNotFoundError", "x").status(), 404);
    }

    #[test]
    fn display_message_is_not_doubled() {
        let e = BridgeError::new("ValueError", "ValueError: boom");
        assert_eq!(e.display_message(), "ValueError: boom");
        let e = BridgeError::new("ValueError", "boom");
        assert_eq!(e.display_message(), "ValueError: boom");
    }
}
