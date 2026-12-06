//! Serves the existing web GUI (the g4f.dev site is *not* rewritten).
//!
//! Port of render() in g4f/gui/server/website.py: files come from a local
//! dist directory when present, otherwise they are downloaded from the
//! upstream static site and cached on disk per day. Fixes compared to Python:
//! * the cache is keyed per day and per version and written atomically,
//!   so concurrent first requests can't serve a half-written file;
//! * offline hosts fall back to the newest cached copy of any day.

use std::path::{Path as FsPath, PathBuf};

use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::get;
use axum::Router;

use crate::SharedState;

pub fn router() -> Router<SharedState> {
    Router::new()
        .route("/", get(|| async { Redirect::temporary("/chat/") }))
        .route("/chat", get(|| async { Redirect::permanent("/chat/") }))
        .route("/chat/", get(chat_index))
        .route("/chat/{*file}", get(chat_file))
        .route("/dist/{*file}", get(dist_file))
        .route("/{page}", get(page))
}

async fn chat_index(State(st): State<SharedState>) -> Response {
    render(&st, "chat/index.html", g4f_core::STATIC_URL).await
}

async fn chat_file(State(st): State<SharedState>, Path(file): Path<String>) -> Response {
    let file = if file.is_empty() || file.ends_with('/') {
        format!("{file}index.html")
    } else {
        file
    };
    render(&st, &format!("chat/{file}"), g4f_core::STATIC_URL).await
}

async fn dist_file(State(st): State<SharedState>, Path(file): Path<String>) -> Response {
    render(&st, &format!("dist/{file}"), g4f_core::GITHUB_URL).await
}

async fn page(State(st): State<SharedState>, Path(page): Path<String>) -> Response {
    // Only "<name>.html" style pages, like the Flask route.
    match page.strip_suffix(".html") {
        Some(name)
            if !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') =>
        {
            render(&st, &page, g4f_core::GITHUB_URL).await
        }
        _ => crate::error::ApiError::new(404, "Not found").into_response(),
    }
}

/// Reject traversal; only plain relative segments are allowed.
fn safe_relative(path: &str) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." || seg.contains('\\') || seg.contains(':') {
            return None;
        }
        out.push(seg);
    }
    (!out.as_os_str().is_empty()).then_some(out)
}

fn cache_control(path: &str) -> &'static str {
    if path.ends_with(".html") {
        "public, max-age=0, must-revalidate"
    } else if path.ends_with(".webmanifest") || path.ends_with(".json") {
        "public, max-age=0"
    } else if path.ends_with(".js") || path.ends_with(".css") {
        "public, max-age=600"
    } else {
        "public, max-age=31536000"
    }
}

fn respond(path: &str, body: Vec<u8>) -> Response {
    let mime = mime_guess::from_path(path).first_or(mime_guess::mime::TEXT_HTML);
    (
        [
            (header::CONTENT_TYPE, mime.to_string()),
            (header::CACHE_CONTROL, cache_control(path).to_string()),
        ],
        body,
    )
        .into_response()
}

fn rewrite_html(html: &str, dist_url: &str, version: &str) -> String {
    let mut html = html.to_string();
    for q in ['"', '\''] {
        for prefix in ["../dist/", "/dist/", "dist/"] {
            html = html.replace(&format!("{q}{prefix}"), &format!("{q}{dist_url}"));
        }
    }
    html.replace("{{ v }}", version)
}

fn version(st: &SharedState) -> String {
    st.bridge
        .info()
        .and_then(|i| i["version"].as_str().map(String::from))
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string())
}

async fn newest_cached(root: &FsPath, file_name: &str) -> Option<Vec<u8>> {
    let mut days = tokio::fs::read_dir(root).await.ok()?;
    let mut dirs = vec![];
    while let Ok(Some(e)) = days.next_entry().await {
        dirs.push(e.path());
    }
    dirs.sort();
    for dir in dirs.into_iter().rev() {
        let mut entries = tokio::fs::read_dir(&dir).await.ok()?;
        while let Ok(Some(e)) = entries.next_entry().await {
            if e.file_name().to_string_lossy().ends_with(file_name) {
                if let Ok(data) = tokio::fs::read(e.path()).await {
                    return Some(data);
                }
            }
        }
    }
    None
}

pub async fn render(st: &SharedState, filename: &str, base_url: &str) -> Response {
    let Some(rel) = safe_relative(filename) else {
        return Redirect::temporary("/").into_response();
    };
    let version = version(st);
    let dist_exists = st.cfg.dist_dir.is_dir();

    // 1. Local copy of the site.
    if dist_exists {
        let base = st
            .cfg
            .dist_dir
            .parent()
            .map(FsPath::to_path_buf)
            .unwrap_or_default();
        let path = base.join(&rel);
        if let Ok(data) = tokio::fs::read(&path).await {
            if filename.ends_with(".html") {
                let html = String::from_utf8_lossy(&data).replace("{{ v }}", &version);
                return respond(filename, html.into_bytes());
            }
            return respond(filename, data);
        }
    }

    // 2. Disk cache for today.
    let today = chrono::Local::now().format("%Y-%m-%d").to_string();
    let root = st.cfg.cache_dir.join(".gui_cache");
    let cache_dir = root.join(&today);
    let flat = g4f_core::util::secure_filename(&filename.replace('/', "_"));
    let cache_file = cache_dir.join(format!(
        "{}-{}",
        g4f_core::util::secure_filename(&version),
        flat
    ));
    if let Ok(data) = tokio::fs::read(&cache_file).await {
        return respond(filename, data);
    }

    // 3. Download (primary URL, then the CDN mirror).
    let mut remote = filename.to_string();
    if base_url == g4f_core::GITHUB_URL
        && !remote.rsplit('/').next().unwrap_or_default().contains('.')
    {
        remote.push_str(".html");
    }
    let mut body: Option<Vec<u8>> = None;
    for base in [base_url, g4f_core::DOWNLOAD_URL] {
        match st.http.get(format!("{base}{remote}")).send().await {
            Ok(r) if r.status().is_success() => {
                if let Ok(b) = r.bytes().await {
                    body = Some(b.to_vec());
                    break;
                }
            }
            Ok(r) => tracing::debug!("gui: {base}{remote} -> {}", r.status()),
            Err(e) => tracing::debug!("gui: {base}{remote} failed: {e}"),
        }
    }
    let Some(mut data) = body else {
        // 4. Offline: newest cached copy of any day.
        if let Some(data) = newest_cached(&root, &flat).await {
            return respond(filename, data);
        }
        return (
            StatusCode::NOT_FOUND,
            "GUI file not available (offline and not cached)",
        )
            .into_response();
    };
    if remote.ends_with(".html") || remote.ends_with('/') {
        let dist_url = if dist_exists {
            "/dist/".to_string()
        } else {
            format!("{}dist/", g4f_core::STATIC_URL)
        };
        data = rewrite_html(&String::from_utf8_lossy(&data), &dist_url, &version).into_bytes();
    }
    if tokio::fs::create_dir_all(&cache_dir).await.is_ok() {
        let tmp = cache_dir.join(format!(".{}.{}.tmp", flat, std::process::id()));
        if tokio::fs::write(&tmp, &data).await.is_ok() {
            let _ = tokio::fs::rename(&tmp, &cache_file).await;
        }
    }
    respond(filename, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traversal_is_rejected() {
        assert!(safe_relative("../etc/passwd").is_none());
        assert!(safe_relative("chat/../../x").is_none());
        assert_eq!(
            safe_relative("chat//index.html").unwrap(),
            PathBuf::from("chat/index.html")
        );
    }

    #[test]
    fn html_rewrite() {
        let out = rewrite_html(
            r#"<script src="/dist/a.js?v={{ v }}"></script><link href='dist/b.css'>"#,
            "https://g4f.dev/dist/",
            "1.2",
        );
        assert_eq!(
            out,
            r#"<script src="https://g4f.dev/dist/a.js?v=1.2"></script><link href='https://g4f.dev/dist/b.css'>"#
        );
    }
}
