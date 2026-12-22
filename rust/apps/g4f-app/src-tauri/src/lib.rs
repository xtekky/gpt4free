//! Rust core of the G4F app. The UI (../ui) is plain HTML/CSS/JS; everything
//! else - settings, chat history, networking and streaming - lives here.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use futures::StreamExt;
use g4f_client::{ChatRequest, Client, Delta, Message};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tauri::{AppHandle, Emitter, Manager, State};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub server_url: String,
    pub api_key: String,
    pub model: String,
    pub provider: String,
    pub theme: String,
    pub show_reasoning: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            server_url: "http://127.0.0.1:1337".into(),
            api_key: String::new(),
            model: String::new(),
            provider: String::new(),
            theme: "system".into(),
            show_reasoning: true,
        }
    }
}

impl Settings {
    fn client(&self) -> Result<Client, String> {
        let url = self.server_url.trim();
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err("Server URL must start with http:// or https://".into());
        }
        Ok(Client::new(
            url,
            Some(self.api_key.clone()).filter(|k| !k.is_empty()),
        ))
    }
}

#[derive(Default)]
struct Running(Mutex<HashMap<String, tauri::async_runtime::JoinHandle<()>>>);

#[derive(Clone, Serialize)]
struct ChatEvent {
    request_id: String,
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    provider: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
}

fn data_file(app: &AppHandle, name: &str) -> Result<PathBuf, String> {
    let dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    Ok(dir.join(name))
}

/// Write atomically so a crash can never leave a truncated history file.
fn write_atomic(path: &PathBuf, data: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, data).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

#[tauri::command]
fn load_settings(app: AppHandle) -> Settings {
    data_file(&app, "settings.json")
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

#[tauri::command]
fn save_settings(app: AppHandle, settings: Settings) -> Result<(), String> {
    let path = data_file(&app, "settings.json")?;
    write_atomic(
        &path,
        &serde_json::to_vec_pretty(&settings).map_err(|e| e.to_string())?,
    )
}

#[tauri::command]
fn load_conversations(app: AppHandle) -> Value {
    data_file(&app, "conversations.json")
        .ok()
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or(Value::Null)
}

#[tauri::command]
fn save_conversations(app: AppHandle, data: Value) -> Result<(), String> {
    let path = data_file(&app, "conversations.json")?;
    write_atomic(
        &path,
        &serde_json::to_vec(&data).map_err(|e| e.to_string())?,
    )
}

#[tauri::command]
async fn list_models(settings: Settings) -> Result<Vec<String>, String> {
    let client = settings.client()?;
    let provider = settings.provider.trim();
    let result = if provider.is_empty() {
        client.models().await
    } else {
        client.models_for(provider).await
    };
    result.map_err(|e| e.to_string())
}

#[tauri::command]
async fn list_providers(settings: Settings) -> Result<Vec<Value>, String> {
    settings
        .client()?
        .providers()
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn check_server(settings: Settings) -> Result<Value, String> {
    let models = settings
        .client()?
        .models()
        .await
        .map_err(|e| e.to_string())?;
    Ok(serde_json::json!({"ok": true, "models": models.len()}))
}

#[tauri::command]
fn start_chat(
    app: AppHandle,
    running: State<'_, Running>,
    request_id: String,
    settings: Settings,
    messages: Vec<Message>,
) -> Result<(), String> {
    let client = settings.client()?;
    let req = ChatRequest {
        messages,
        model: Some(settings.model.clone()).filter(|m| !m.is_empty()),
        provider: Some(settings.provider.clone()).filter(|p| !p.is_empty()),
        ..Default::default()
    };
    let id = request_id.clone();
    let app2 = app.clone();
    let handle = tauri::async_runtime::spawn(async move {
        let emit = |kind: &'static str,
                    text: Option<String>,
                    provider: Option<String>,
                    model: Option<String>| {
            let _ = app2.emit(
                "chat-event",
                ChatEvent {
                    request_id: id.clone(),
                    kind,
                    text,
                    provider,
                    model,
                },
            );
        };
        match client.stream(&req).await {
            Ok(mut stream) => {
                let mut last_provider: Option<(Option<String>, Option<String>)> = None;
                while let Some(delta) = stream.next().await {
                    match delta {
                        Ok(Delta::Content(t)) => emit("content", Some(t), None, None),
                        Ok(Delta::Reasoning(t)) => emit("reasoning", Some(t), None, None),
                        Ok(Delta::Provider { provider, model }) => {
                            let cur = Some((provider.clone(), model.clone()));
                            if cur != last_provider {
                                emit("provider", None, provider, model);
                                last_provider = cur;
                            }
                        }
                        Ok(Delta::Finish(_)) => {}
                        Err(e) => {
                            emit("error", Some(e.to_string()), None, None);
                            break;
                        }
                    }
                }
            }
            Err(e) => emit("error", Some(e.to_string()), None, None),
        }
        emit("done", None, None, None);
        if let Some(state) = app2.try_state::<Running>() {
            state
                .0
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&id);
        }
    });
    running
        .0
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(request_id, handle);
    Ok(())
}

#[tauri::command]
fn cancel_chat(app: AppHandle, running: State<'_, Running>, request_id: String) {
    if let Some(handle) = running
        .0
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&request_id)
    {
        handle.abort();
        let _ = app.emit(
            "chat-event",
            ChatEvent {
                request_id,
                kind: "done",
                text: None,
                provider: None,
                model: None,
            },
        );
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(Running::default())
        .invoke_handler(tauri::generate_handler![
            load_settings,
            save_settings,
            load_conversations,
            save_conversations,
            list_models,
            list_providers,
            check_server,
            start_chat,
            cancel_chat
        ])
        .run(tauri::generate_context!())
        .expect("error while running the G4F app");
}
