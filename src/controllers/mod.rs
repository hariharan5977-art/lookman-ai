//! Controllers (was controllers/*.js), plus the response helpers they share.

pub mod chat;
pub mod health;
pub mod tools;
pub mod view;

use axum::http::{header, HeaderValue, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use serde_json::Value;

/// `res.status(code).json(value)`: same content type as Express.
pub fn json_response(status: StatusCode, value: &Value) -> Response {
    let body = serde_json::to_vec(value).unwrap_or_default();
    let mut res = (status, body).into_response();
    res.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json; charset=utf-8"));
    res
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#39;")
}

/// The small HTML page Express and serve-static used for errors and redirects.
pub fn html_page(status: StatusCode, title: &str, text: &str, content_type: &'static str) -> Response {
    let body = format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<title>{title}</title>\n</head>\n<body>\n<pre>{}</pre>\n</body>\n</html>\n",
        escape_html(text)
    );
    let mut res = (status, body).into_response();
    res.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    res.headers_mut().insert("content-security-policy", HeaderValue::from_static("default-src 'none'"));
    res.headers_mut().insert("x-content-type-options", HeaderValue::from_static("nosniff"));
    res
}

/// The HTML error page Express's final handler sent.
pub fn html_error(status: StatusCode, message: &str) -> Response {
    html_page(status, "Error", message, "text/html; charset=utf-8")
}

/// Unknown path or method: `Cannot GET /path` with status 404, as Express answered.
pub async fn not_found(method: Method, uri: Uri) -> Response {
    html_error(StatusCode::NOT_FOUND, &format!("Cannot {} {}", method, encode_url(uri.path())))
}

/// The `encodeurl` package: percent-encode what may not appear in a URL, keeping valid `%XX` escapes.
pub fn encode_url(url: &str) -> String {
    let bytes = url.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    for (i, &b) in bytes.iter().enumerate() {
        let valid_escape = b == b'%'
            && bytes.get(i + 1).is_some_and(u8::is_ascii_hexdigit)
            && bytes.get(i + 2).is_some_and(u8::is_ascii_hexdigit);
        let allowed = matches!(b, 0x21 | 0x23..=0x3B | 0x3D | 0x3F..=0x5F | 0x61..=0x7A | 0x7C | 0x7E);
        if allowed && (b != b'%' || valid_escape) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// `Date.now()`
pub fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

/// `Math.floor(Date.now() / 1000)`
pub fn now_s() -> i64 {
    now_ms().div_euclid(1000)
}

/// `new Date().toISOString()`
pub fn iso_now() -> String {
    chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string()
}
