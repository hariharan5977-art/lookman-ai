//! `express.static(public, { index: false })`: files from public/ by GET or HEAD, a 301 to `dir/` for a
//! directory named without its trailing slash, and the 404 page for anything else.
//!
//! Paths resolve the way `send` (behind express.static) resolved them: percent-decode, treat `/` and `\`
//! as separators, apply `.` and `..` (refused only when they climb out of public/), and hide dotfiles.

use std::path::{Path, PathBuf};

use axum::extract::Request;
use axum::http::{header, HeaderValue, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use tower::ServiceExt;
use tower_http::services::ServeFile;

use crate::controllers::{encode_url, html_page, not_found};

pub async fn serve(public: PathBuf, req: Request) -> Response {
    let (method, uri) = (req.method().clone(), req.uri().clone());
    if method != Method::GET && method != Method::HEAD {
        return not_found(method, uri).await;
    }
    let raw = uri.path();
    let Some((file, decoded)) = resolve(&public, raw) else { return not_found(method, uri).await };
    if file.is_dir() {
        if raw.ends_with('/') {
            return not_found(method, uri).await;
        }
        return directory_redirect(&uri);
    }
    if decoded.ends_with(['/', '\\']) || !file.is_file() {
        return not_found(method, uri).await;
    }
    send_file(file, req).await
}

/// `res.sendFile(file)` and the static file responses: same `Content-Type` charset and `Cache-Control`.
pub async fn send_file(file: PathBuf, req: Request) -> Response {
    let res = match ServeFile::new(file).oneshot(req).await {
        Ok(res) => res.into_response(),
        Err(never) => match never {},
    };
    express_file_headers(res)
}

fn express_file_headers(mut res: Response) -> Response {
    let headers = res.headers_mut();
    if let Some(ct) = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()) {
        if ct.starts_with("text/") && !ct.contains("charset") {
            if let Ok(v) = HeaderValue::from_str(&format!("{ct}; charset=utf-8")) {
                headers.insert(header::CONTENT_TYPE, v);
            }
        }
    }
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("public, max-age=0"));
    res
}

/// The file a request path names under `public`, and the decoded path; `None` where `send` refused it (404).
fn resolve(public: &Path, raw_path: &str) -> Option<(PathBuf, String)> {
    let decoded = decode_uri_component(raw_path)?;
    if decoded.contains('\0') {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for segment in decoded.split(['/', '\\']) {
        match segment {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            s => parts.push(s),
        }
    }
    // Dotfiles are ignored; a ':' would name a drive or an NTFS stream, which fs.stat failed on. Windows
    // drops a trailing '.' or ' ' from a name ("css." opens "css") but Node's fs.stat did not, so refuse those.
    let windows_alias = |p: &str| cfg!(windows) && p.ends_with(['.', ' ']);
    if parts.iter().any(|p| p.starts_with('.') || p.contains(':') || windows_alias(p)) {
        return None;
    }
    Some((parts.iter().fold(public.to_path_buf(), |p, s| p.join(s)), decoded))
}

/// `decodeURIComponent`: `None` for a malformed escape or invalid UTF-8, as JavaScript threw.
fn decode_uri_component(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = std::str::from_utf8(bytes.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// serve-static's redirect: the original path plus `/` (leading slashes collapsed), the query kept.
fn directory_redirect(uri: &Uri) -> Response {
    let path = format!("{}/", uri.path());
    let path = if path.starts_with("//") { format!("/{}", path.trim_start_matches('/')) } else { path };
    let location = encode_url(&match uri.query() {
        Some(q) => format!("{path}?{q}"),
        None => path,
    });
    let mut res = html_page(
        StatusCode::MOVED_PERMANENTLY,
        "Redirecting",
        &format!("Redirecting to {location}"),
        "text/html; charset=UTF-8",
    );
    if let Ok(v) = HeaderValue::from_str(&location) {
        res.headers_mut().insert(header::LOCATION, v);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_like_send() {
        let root = Path::new("public");
        assert_eq!(resolve(root, "/css/chat.css").unwrap().0, root.join("css").join("chat.css"));
        assert_eq!(resolve(root, "/js/..%2fcss").unwrap().0, root.join("css"));
        assert_eq!(resolve(root, "/%63ss").unwrap().0, root.join("css"));
        assert!(resolve(root, "/../server.js").is_none());
        assert!(resolve(root, "/js/..%5c..%5cserver.js").is_none());
        assert!(resolve(root, "/.env").is_none());
        assert!(resolve(root, "/css/%zz").is_none());
        assert!(resolve(root, "/css/%ff").is_none());
        assert!(resolve(root, "/C:/Windows/win.ini").is_none());
    }

    #[test]
    fn encodes_like_encodeurl() {
        assert_eq!(encode_url("/css/?a=1&b=<x>"), "/css/?a=1&b=%3Cx%3E");
        assert_eq!(encode_url("/%63ss/"), "/%63ss/");
        assert_eq!(encode_url("/a%zz b/"), "/a%25zz%20b/");
    }
}
