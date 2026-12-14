//! Replays responses recorded from the original Express server (tests/golden/express_responses.json) against the
//! Rust app, with an in-process stand-in for the PyTorch GPU server.
//!
//! The golden file was recorded from server.js at commit a561094 (the last commit with the Node.js server), with a
//! mock GPU server that answers /health and picks a scenario from a `[mock:<name>]` tag in the last chat message.
//! `mock_gpu_server` below behaves the same way. Fields that change per request (id, created, timestamp) are
//! ignored, as are numbers that differ only in how they are written (5 vs 5.0).

use std::path::PathBuf;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::Json;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, Request, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use futures_util::StreamExt;
use http_body_util::BodyExt;
use lookman_ai::config::AppConfig;
use lookman_ai::{build_app, App};
use serde_json::{json, Value};
use tower::ServiceExt;

const COMPARED_HEADERS: [&str; 9] = [
    "content-type",
    "location",
    "cache-control",
    "content-security-policy",
    "x-content-type-options",
    "access-control-allow-origin",
    "access-control-allow-methods",
    "access-control-allow-headers",
    "vary",
];

fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn config(local_pytorch_url: String) -> AppConfig {
    AppConfig {
        port: 0,
        host: "127.0.0.1".into(),
        company_name: "Lookman Security Technologies".into(),
        platform_name: "Lookman AI".into(),
        version: env!("CARGO_PKG_VERSION"),
        local_pytorch_url,
        local_ai_key: None,
        gemini_api_key: None,
        gemini_model: "gemini-2.0-flash".into(),
        default_model: "lookman-1.0-ultra",
        body_limit: 30 * 1024 * 1024,
        web_root: project_root(),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Stand-in for ai_engine/serve_lookman_model.py, matching the mock the golden file was recorded with.

fn scenario(body: &Value) -> Option<&'static str> {
    let last = body.get("messages").and_then(Value::as_array).and_then(|m| m.last());
    let text = last.map(|m| m.to_string()).unwrap_or_default();
    ["ok", "error-mid", "error-first", "500", "empty", "crlf", "partial", "provider", "split"]
        .into_iter()
        .find(|tag| text.contains(&format!("[mock:{tag}]")))
}

fn sse(frames: Vec<Bytes>) -> Response {
    let stream = async_stream::stream! {
        for frame in frames {
            yield Ok::<Bytes, std::io::Error>(frame);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    ([(header::CONTENT_TYPE, "text/event-stream")], Body::from_stream(stream)).into_response()
}

async fn mock_stream(Json(body): Json<Value>) -> Response {
    let sc = scenario(&body);
    let nl = if sc == Some("crlf") { "\r\n" } else { "\n" };
    let ev = |v: Value| Bytes::from(format!("data: {v}{nl}{nl}"));
    match sc {
        None => return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"detail": "no"}))).into_response(),
        Some("500") => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"detail": "no"}))).into_response(),
        Some("error-first") => return sse(vec![ev(json!({"error": "CUDA out of memory", "done": true}))]),
        Some("empty") => return sse(vec![ev(json!({"done": true, "provider": "P"}))]),
        Some("split") => {
            // "✓" is E2 9C 93: cut the event inside it, so the character spans two TCP writes.
            let event = "data: {\"chunk\":\"GPU \u{2713}\",\"provider\":\"Mock GPU\",\"done\":false}\n\n".as_bytes();
            let cut = event.iter().position(|b| *b == 0xE2).unwrap() + 1;
            return sse(vec![
                Bytes::copy_from_slice(&event[..cut]),
                Bytes::copy_from_slice(&event[cut..]),
                ev(json!({"done": true, "provider": "Mock GPU"})),
            ]);
        }
        Some(_) => {}
    }
    let sc = sc.unwrap();
    let mut frames = Vec::new();
    for tok in ["Hello", " from", " the", " GPU \u{2713}"] {
        let provider = if sc == "provider" { "" } else { "Mock GPU" };
        frames.push(ev(json!({"chunk": tok, "provider": provider, "done": false})));
        if sc == "error-mid" {
            frames.push(ev(json!({"error": "generation failed", "done": true})));
            return sse(frames);
        }
    }
    if sc == "partial" {
        frames.push(Bytes::from_static(b"data: {\"chunk\": \"lost-no-newline\"}"));
        return sse(frames);
    }
    frames.push(ev(json!({"done": true, "provider": "Mock GPU"})));
    sse(frames)
}

async fn mock_completion(Json(body): Json<Value>) -> Response {
    match scenario(&body) {
        Some(sc @ ("ok" | "empty" | "provider")) => Json(json!({
            "choices": [{"message": {"content": format!("mock full reply ({sc})")}}],
            "provider": "Mock Full"
        }))
        .into_response(),
        _ => (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"detail": "busy"}))).into_response(),
    }
}

/// Starts the stand-in GPU server on a free loopback port and returns its base URL.
async fn mock_gpu_server() -> String {
    let app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok", "model": "lookman-ai-v1", "gpu": "MockGPU"})) }))
        .route("/v1/chat/completions", post(mock_completion))
        .route("/api/chat/stream", post(mock_stream))
        .fallback(|| async { (StatusCode::NOT_FOUND, Json(json!({"detail": "Not Found"}))) });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    format!("http://{addr}")
}

// ---------------------------------------------------------------------------------------------------------------

async fn send(
    app: &App,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> (StatusCode, HeaderMap, Bytes) {
    let mut req = Request::builder()
        .method(Method::from_bytes(method.as_bytes()).unwrap())
        .uri(Uri::builder().path_and_query(path).build().unwrap());
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    // Like the HTTP client that recorded the golden file: POST always carries Content-Length.
    let body = body.unwrap_or_default().to_string();
    if !body.is_empty() || method == "POST" {
        req = req.header(header::CONTENT_LENGTH, body.len());
    }
    let res = app.clone().oneshot(req.body(Body::from(body)).unwrap()).await.unwrap();
    let (parts, body) = res.into_parts();
    (parts.status, parts.headers, body.collect().await.unwrap().to_bytes())
}

fn strip_volatile(v: Value) -> Value {
    match v {
        Value::Object(map) => Value::Object(
            map.into_iter()
                .filter(|(k, _)| !matches!(k.as_str(), "id" | "created" | "timestamp"))
                .map(|(k, v)| (k, strip_volatile(v)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.into_iter().map(strip_volatile).collect()),
        other => other,
    }
}

/// SSE bodies as the list of `data:` payloads, JSON bodies parsed; both without per-request fields.
fn normalize(content_type: &str, raw: &[u8]) -> Value {
    let text = String::from_utf8_lossy(raw);
    if content_type.contains("event-stream") {
        let events = text
            .split('\n')
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| {
                serde_json::from_str(data).map(strip_volatile).unwrap_or_else(|_| Value::String(data.to_string()))
            })
            .collect();
        return Value::Array(events);
    }
    strip_volatile(serde_json::from_slice(raw).expect("JSON body"))
}

/// Value equality where numbers compare by value (Python wrote 5 where Rust may write 5.0, and vice versa).
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same(a, b)),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|((ka, va), (kb, vb))| ka == kb && same(va, vb))
        }
        _ => a == b,
    }
}

async fn check_case(app: &App, case: &Value) -> Result<(), String> {
    let s = |k: &str| case[k].as_str().unwrap_or_default();
    let headers: Vec<(String, String)> = case["request_headers"]
        .as_object()
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string())).collect())
        .unwrap_or_default();
    let header_refs: Vec<(&str, &str)> = headers.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let (status, got_headers, body) =
        send(app, s("method"), s("path"), &header_refs, case["request_body"].as_str()).await;

    let expected_status = case["status"].as_u64().unwrap() as u16;
    if status.as_u16() != expected_status {
        return Err(format!(
            "status {} != {expected_status}; body {:?}",
            status.as_u16(),
            String::from_utf8_lossy(&body)
        ));
    }
    if s("compare") == "status" {
        return Ok(());
    }
    let expected_headers = case["headers"].as_object().unwrap();
    for name in COMPARED_HEADERS {
        let expected =
            expected_headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).and_then(|(_, v)| v.as_str());
        let got = got_headers.get(HeaderName::from_static(name)).map(|v| v.to_str().unwrap_or("<binary>"));
        if expected != got {
            return Err(format!("header {name}: {got:?} != {expected:?}"));
        }
    }
    let content_type =
        got_headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or_default().to_lowercase();
    if let Some(file) = case["body_file"].as_str() {
        if body != std::fs::read(project_root().join(file)).unwrap() {
            return Err(format!("body differs from {file}"));
        }
    } else if let Some(text) = case["body_text"].as_str() {
        if body != text.as_bytes() {
            return Err(format!("body {:?} != {text:?}", String::from_utf8_lossy(&body)));
        }
    } else {
        let got = normalize(&content_type, &body);
        if !same(&got, &case["body"]) {
            return Err(format!("body\n  got:      {}\n  expected: {}", truncate(&got), truncate(&case["body"])));
        }
    }
    Ok(())
}

fn truncate(v: &Value) -> String {
    let s = v.to_string();
    if s.len() > 600 {
        format!("{}...", &s[..s.floor_char_boundary(600)])
    } else {
        s
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn matches_express_golden_responses() {
    let golden: Value = serde_json::from_str(
        &std::fs::read_to_string(project_root().join("tests/golden/express_responses.json")).unwrap(),
    )
    .unwrap();
    let cases = golden["cases"].as_array().unwrap();
    assert!(cases.len() > 300, "golden file looks truncated");

    let app = build_app(config(mock_gpu_server().await));
    let failures: Vec<String> = futures_util::stream::iter(cases)
        .map(|case| {
            let app = app.clone();
            async move { check_case(&app, case).await.err().map(|e| format!("{}: {e}", case["name"].as_str().unwrap())) }
        })
        .buffer_unordered(16)
        .filter_map(|r| async move { r })
        .collect()
        .await;
    assert!(failures.is_empty(), "{} of {} cases differ:\n{}", failures.len(), cases.len(), failures.join("\n"));
}

#[tokio::test]
async fn stream_keeps_utf8_split_across_tcp_writes() {
    let app = build_app(config(mock_gpu_server().await));
    let body = json!({"messages": [{"role": "user", "content": "hi [mock:split]"}]}).to_string();
    let (status, _, raw) =
        send(&app, "POST", "/api/chat/stream", &[("content-type", "application/json")], Some(&body)).await;
    assert_eq!(status, StatusCode::OK);
    let events = normalize("text/event-stream", &raw);
    assert_eq!(events, json!([{"chunk": "GPU \u{2713}", "provider": "Mock GPU", "done": false}, {"done": true}]));
}

#[tokio::test]
async fn cors_preflight_matches_cors_package() {
    let app = build_app(config(mock_gpu_server().await));
    let (status, headers, body) = send(
        &app,
        "OPTIONS",
        "/v1/chat/completions",
        &[
            ("origin", "http://a.test"),
            ("access-control-request-method", "POST"),
            ("access-control-request-headers", "content-type"),
        ],
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    assert!(body.is_empty());
    assert_eq!(headers["access-control-allow-origin"], HeaderValue::from_static("*"));
    assert_eq!(headers["access-control-allow-methods"], HeaderValue::from_static("GET,HEAD,PUT,PATCH,POST,DELETE"));
    assert_eq!(headers["access-control-allow-headers"], HeaderValue::from_static("content-type"));
    assert_eq!(headers["vary"], HeaderValue::from_static("Access-Control-Request-Headers"));
}
