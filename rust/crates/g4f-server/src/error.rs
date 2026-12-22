use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use g4f_core::BridgeError;
use serde_json::{json, Value};

/// JSON error in the same shape as the Python API:
/// {"error": {"message": "..."}, "model": ..., "provider": ...}
#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub body: Value,
}

impl ApiError {
    pub fn new(status: u16, message: impl Into<String>) -> Self {
        let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        Self {
            status,
            body: json!({"error": {"message": message.into()}}),
        }
    }

    pub fn from_bridge(e: &BridgeError, model: Option<&str>, provider: Option<&str>) -> Self {
        let status = match e.kind.as_str() {
            "BridgeUnavailable" | "WorkerCrashed" => 503,
            _ => e.status(),
        };
        let mut err = Self::new(status, e.display_message());
        err.body["error"]["type"] = Value::String(e.kind.clone());
        if let Some(m) = model.filter(|m| !m.is_empty()) {
            err.body["model"] = Value::String(m.into());
        }
        if let Some(p) = provider.filter(|p| !p.is_empty()) {
            err.body["provider"] = Value::String(p.into());
        }
        err
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body)).into_response()
    }
}

pub type ApiResult<T> = Result<T, ApiError>;
