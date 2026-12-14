//! The model API (`lookman-ai ai:serve`) against a stand-in for llama-server, so the translation between the
//! old PyTorch server's API and llama.cpp's is tested without a GPU. The real model was checked live as well.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, HeaderMap, Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use http_body_util::BodyExt;
use lookman_ai::llm::engine::Engine;
use lookman_ai::llm::{server, LlmConfig, SYSTEM_PROMPT};
use serde_json::{json, Value};
use tower::ServiceExt;

const KEY: &str = "test-key";

type Seen = Arc<Mutex<Vec<Value>>>;

fn sse(frames: Vec<Vec<u8>>) -> Response {
    let stream = async_stream::stream! {
        for frame in frames {
            yield Ok::<Bytes, std::io::Error>(Bytes::from(frame));
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    ([(header::CONTENT_TYPE, "text/event-stream")], Body::from_stream(stream)).into_response()
}

fn delta(text: &str) -> Vec<u8> {
    format!("data: {}\n\n", json!({"choices": [{"index": 0, "delta": {"content": text}}]})).into_bytes()
}

/// Stand-in for llama-server's /v1/chat/completions. The last message picks the behaviour.
async fn fake_llama(State(seen): State<Seen>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) != Some(&format!("Bearer {KEY}")) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": {"message": "Invalid API Key"}}))).into_response();
    }
    seen.lock().unwrap().push(body.clone());
    let last = body["messages"].as_array().and_then(|m| m.last()).map(Value::to_string).unwrap_or_default();
    if last.contains("[fail]") {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"code": 500, "message": "boom"}})))
            .into_response();
    }
    if body["stream"] != json!(true) {
        return Json(json!({"choices": [{"message": {"role": "assistant", "content": "  Hello there  "}}]}))
            .into_response();
    }
    if last.contains("[midfail]") {
        return sse(vec![delta("Hello"), b"data: {\"error\":{\"message\":\"generation failed\"}}\n\n".to_vec()]);
    }
    // "✓" (E2 9C 93) is cut between two writes.
    let event = delta("\u{2713} world");
    let cut = event.iter().position(|b| *b == 0xE2).unwrap() + 1;
    sse(vec![delta("Hello "), event[..cut].to_vec(), event[cut..].to_vec(), b"data: [DONE]\n\n".to_vec()])
}

fn config() -> LlmConfig {
    LlmConfig {
        llama_server: PathBuf::from("llama-server.exe"),
        model: PathBuf::from(r"D:\models\lookman-ai-v1-f16.gguf"),
        mmproj: Some(PathBuf::from("mmproj.gguf")),
        device: None,
        ctx_size: 8192,
        model_label: "Lookman-AI-v1".into(),
        host: "127.0.0.1".into(),
        port: 8099,
        show_llama_log: false,
    }
}

async fn model_api() -> (Router, Seen) {
    let seen: Seen = Arc::default();
    let fake = Router::new().route("/v1/chat/completions", post(fake_llama)).with_state(seen.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, fake).await.unwrap() });
    let engine = Engine::connect(&url, KEY, "Mock GPU", &config()).unwrap();
    (server::router(Arc::new(engine), &config()), seen)
}

async fn call(app: &Router, method: &str, path: &str, body: Option<Value>) -> (StatusCode, String, String) {
    let req = Request::builder().method(method).uri(path).header(header::CONTENT_TYPE, "application/json");
    let req = req.body(body.map_or_else(Body::empty, |b| Body::from(b.to_string()))).unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let ct = res.headers().get(header::CONTENT_TYPE).map(|v| v.to_str().unwrap().to_string()).unwrap_or_default();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (status, ct, String::from_utf8(bytes.to_vec()).unwrap())
}

fn events(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(|d| serde_json::from_str(d).unwrap_or_else(|_| Value::String(d.to_string())))
        .collect()
}

fn user(text: &str) -> Value {
    json!({"messages": [{"role": "user", "content": text}]})
}

#[tokio::test]
async fn status_endpoints() {
    let (app, _) = model_api().await;
    let (status, _, body) = call(&app, "GET", "/health", None).await;
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(health["status"], "ONLINE");
    assert_eq!(health["gpu"], "Mock GPU");
    assert_eq!(health["custom_lora_loaded"], true);
    let (_, _, body) = call(&app, "GET", "/v1/models", None).await;
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["data"][0]["id"], "lookman-ai-v1");
}

#[tokio::test]
async fn completion_sends_the_pytorch_servers_prompt_and_settings() {
    let (app, seen) = model_api().await;
    let (status, _, body) = call(&app, "POST", "/v1/chat/completions", Some(user("hi"))).await;
    assert_eq!(status, StatusCode::OK);
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["choices"][0]["message"]["content"], "Hello there");
    assert_eq!(reply["model"], "lookman-1.0-ultra");
    assert_eq!(reply["provider"], "Lookman-AI-v1 llama.cpp GGUF (Mock GPU)");

    let sent = seen.lock().unwrap().pop().unwrap();
    assert_eq!(sent["messages"][0], json!({"role": "system", "content": SYSTEM_PROMPT}));
    assert_eq!(sent["messages"][1], json!({"role": "user", "content": "hi"}));
    for (k, v) in [("max_tokens", json!(512)), ("temperature", json!(0.3)), ("top_p", json!(0.9)), ("top_k", json!(20))]
    {
        assert_eq!(sent[k], v, "{k}");
    }
    assert_eq!(sent["stream"], false);
}

#[tokio::test]
async fn image_goes_with_the_last_user_message() {
    let (app, seen) = model_api().await;
    let mut body = user("what is this?");
    body["imageBase64"] = json!("data:image/png;base64,iVBORw0KGgo=");
    call(&app, "POST", "/v1/chat/completions", Some(body)).await;
    let sent = seen.lock().unwrap().pop().unwrap();
    assert_eq!(sent["messages"][1]["content"][0]["image_url"]["url"], "data:image/jpeg;base64,iVBORw0KGgo=");
    assert_eq!(sent["messages"][1]["content"][1], json!({"type": "text", "text": "what is this?"}));
}

#[tokio::test]
async fn streams_keep_both_event_formats_and_whole_characters() {
    let (app, _) = model_api().await;
    let mut body = user("hi");
    body["stream"] = json!(true);
    let (status, ct, text) = call(&app, "POST", "/v1/chat/completions", Some(body)).await;
    assert_eq!((status, ct.as_str()), (StatusCode::OK, "text/event-stream; charset=utf-8"));
    let ev = events(&text);
    assert_eq!(ev.last().unwrap(), "[DONE]");
    assert_eq!(ev[0]["object"], "chat.completion.chunk");
    let joined: String = ev.iter().filter_map(|e| e["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(joined, "Hello \u{2713} world");

    let (_, _, text) = call(&app, "POST", "/api/chat/stream", Some(user("hi"))).await;
    let ev = events(&text);
    let provider = "Lookman-AI-v1 llama.cpp GGUF (Mock GPU)";
    assert_eq!(ev[0], json!({"chunk": "Hello ", "provider": provider, "done": false}));
    assert_eq!(ev[1], json!({"chunk": "\u{2713} world", "provider": provider, "done": false}));
    assert_eq!(ev[2], json!({"done": true, "provider": provider}));
}

#[tokio::test]
async fn errors() {
    let (app, _) = model_api().await;
    let (status, _, body) = call(&app, "POST", "/v1/chat/completions", Some(user("[fail]"))).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(body.contains("boom"), "{body}");

    let (_, _, text) = call(&app, "POST", "/api/chat/stream", Some(user("[midfail]"))).await;
    let ev = events(&text);
    assert_eq!(ev[0]["chunk"], "Hello");
    assert_eq!(ev[1], json!({"error": "generation failed", "done": true}));

    let mut body = user("[midfail]");
    body["stream"] = json!(true);
    let (_, _, text) = call(&app, "POST", "/v1/chat/completions", Some(body)).await;
    assert_eq!(events(&text).last().unwrap(), &json!({"error": "generation failed"}));

    let (status, _, body) = call(&app, "POST", "/v1/chat/completions", Some(json!({"messages": []}))).await;
    assert_eq!((status, body.as_str()), (StatusCode::BAD_REQUEST, r#"{"detail":"messages array is required"}"#));
    assert_eq!(
        call(&app, "POST", "/api/chat/stream", Some(json!({"messages": "hi"}))).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(call(&app, "POST", "/api/chat/stream", None).await.0, StatusCode::UNPROCESSABLE_ENTITY);
}
