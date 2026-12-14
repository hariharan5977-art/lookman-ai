//! `lookman-ai ai:serve`: the model API on port 8099, replacing the PyTorch server with the same endpoints and
//! JSON shapes, so the web chat server (LOOKMAN_LOCAL_AI_URL) and other clients keep working:
//! - GET  /health                 engine status
//! - GET  /v1/models              the model list
//! - POST /v1/chat/completions    OpenAI-style answer, or OpenAI-style SSE with `"stream": true`
//! - POST /api/chat/stream        SSE of `{"chunk", "provider", "done"}` events
//!
//! Only programs, not web pages, use it: no CORS headers, POST bodies must be `application/json` (a page cannot
//! send that to another site without CORS approval), and while it listens on 127.0.0.1 the Host header must name
//! this PC (so a page cannot reach it through a DNS name pointed at 127.0.0.1). With LOOKMAN_AI_API_KEY set, every
//! request needs `Authorization: Bearer KEY`; listening beyond this PC requires that key.

use std::net::IpAddr;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde_json::{json, Value};

use super::engine::{Engine, GenParams};
use super::{LlmConfig, BASE_MODEL};
use crate::controllers::{now_ms, now_s};

#[derive(Clone)]
struct ModelApi {
    engine: Arc<Engine>,
    /// The model's file name (no folder: /api/health on the web chat server passes this on).
    model_file: String,
}

/// Who may use the model API.
#[derive(Clone)]
struct Access {
    key: Option<Arc<str>>,
    /// Listening on this PC only, so the Host header must name this PC too.
    local_only: bool,
}

fn is_local_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost") || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// The name in a Host header: `127.0.0.1:8099` → `127.0.0.1`, `[::1]:8099` → `::1`.
fn host_name(host: &str) -> &str {
    match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or_default(),
        None => host.rsplit_once(':').map_or(host, |(name, _)| name),
    }
}

/// Compares without stopping at the first difference, so timing does not reveal how much of a guess was right.
fn same_secret(given: &[u8], key: &[u8]) -> bool {
    given.len() == key.len() && given.iter().zip(key).fold(0u8, |diff, (a, b)| diff | (a ^ b)) == 0
}

fn is_json(headers: &HeaderMap) -> bool {
    let media = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).and_then(|v| v.split(';').next());
    media.is_some_and(|m| m.trim().eq_ignore_ascii_case("application/json"))
}

async fn guard(State(access): State<Access>, req: Request, next: Next) -> Response {
    let headers = req.headers();
    if access.local_only {
        // HTTP/1.1 sends Host; HTTP/2 puts it in the URI.
        let host =
            headers.get(header::HOST).and_then(|v| v.to_str().ok()).or(req.uri().authority().map(|a| a.as_str()));
        if !host.map(host_name).is_some_and(is_local_host) {
            return detail(StatusCode::FORBIDDEN, "The model API only answers requests addressed to 127.0.0.1");
        }
    }
    if let Some(key) = &access.key {
        let given = headers.get(header::AUTHORIZATION).map(|v| v.as_bytes()).unwrap_or_default();
        let ok =
            given.len() > 7 && given[..7].eq_ignore_ascii_case(b"bearer ") && same_secret(&given[7..], key.as_bytes());
        if !ok {
            let mut res = detail(StatusCode::UNAUTHORIZED, "Missing or wrong API key (LOOKMAN_AI_API_KEY)");
            res.headers_mut().insert(header::WWW_AUTHENTICATE, header::HeaderValue::from_static("Bearer"));
            return res;
        }
    }
    if req.method() == Method::POST && !is_json(headers) {
        return detail(StatusCode::UNSUPPORTED_MEDIA_TYPE, "Send the request body as application/json");
    }
    next.run(req).await
}

pub fn router(engine: Arc<Engine>, cfg: &LlmConfig) -> Router {
    let model_file = cfg.model.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let access = Access { key: cfg.api_key.as_deref().map(Arc::from), local_only: is_local_host(&cfg.host) };
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/api/chat/stream", post(stream_chat))
        .with_state(ModelApi { engine, model_file })
        .layer(middleware::from_fn_with_state(access, guard))
}

/// Binds first (so a busy port fails at once), then loads the model, then serves until Ctrl+C.
pub async fn serve(cfg: LlmConfig) -> Result<(), String> {
    if !is_local_host(&cfg.host) && cfg.api_key.is_none() {
        return Err(format!(
            "LOOKMAN_AI_PY_HOST={} would let other computers use the model without a key. Set LOOKMAN_AI_API_KEY \
             in .env first (the web chat server sends the same variable), or use 127.0.0.1.",
            cfg.host
        ));
    }
    let listener = tokio::net::TcpListener::bind((cfg.host.as_str(), cfg.port)).await.map_err(|e| {
        format!(
            "Cannot listen on {}:{}: {e}. Set LOOKMAN_AI_PY_PORT to a free port (and LOOKMAN_LOCAL_AI_URL to match).",
            cfg.host, cfg.port
        )
    })?;
    println!("[Lookman AI] Loading {} ...", cfg.model.display());
    let started = std::time::Instant::now();
    let engine = Arc::new(Engine::start(&cfg).await?);
    println!(
        "[Lookman AI] Model ready on {} in {:.1}s ({})",
        engine.device_name(),
        started.elapsed().as_secs_f64(),
        if engine.vision { "text + images" } else { "text only" }
    );
    println!("[Lookman AI] Model API: http://{}:{}/v1/chat/completions", cfg.host, cfg.port);
    axum::serve(listener, router(engine, &cfg))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .map_err(|e| e.to_string())
}

async fn health(State(api): State<ModelApi>) -> Response {
    let device = api.engine.device_name();
    Json(json!({
        "status": "ONLINE",
        "engine": "Lookman AI Engine (Rust + llama.cpp)",
        "base_model": BASE_MODEL,
        "custom_lora_loaded": true,
        "model_file": api.model_file,
        "device": if device == "CPU" { "cpu" } else { "gpu" },
        "placement": "llama.cpp",
        "gpu": device,
        "vision": api.engine.vision,
    }))
    .into_response()
}

async fn models() -> Response {
    Json(json!({
        "object": "list",
        "data": [{
            "id": "lookman-ai-v1",
            "object": "model",
            "owned_by": "lookman-security-technologies",
            "base_model": BASE_MODEL,
            "custom_lora": true,
        }]
    }))
    .into_response()
}

fn detail(status: StatusCode, message: &str) -> Response {
    (status, Json(json!({"detail": message}))).into_response()
}

/// A checked request: `messages` a non-empty list of objects, `imageBase64` a string or null.
struct ChatRequest {
    messages: Vec<Value>,
    image: Option<String>,
    params: GenParams,
    model: String,
    stream: bool,
}

fn parse_request(body: &Bytes) -> Result<ChatRequest, Response> {
    let invalid = |m: &str| detail(StatusCode::UNPROCESSABLE_ENTITY, m);
    let body: Value =
        serde_json::from_slice(body).map_err(|e| invalid(&format!("Request body is not valid JSON: {e}")))?;
    let messages = match body.get("messages") {
        Some(Value::Array(items)) if items.iter().all(Value::is_object) => items.clone(),
        _ => return Err(invalid("`messages` must be a list of objects")),
    };
    if messages.is_empty() {
        return Err(detail(StatusCode::BAD_REQUEST, "messages array is required"));
    }
    let image = match body.get("imageBase64") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(invalid("`imageBase64` must be a string")),
    };
    // pydantic default "lookman-1.0-ultra" when absent; `model or "lookman-ai-v1"` when null or empty.
    let model = match body.get("model") {
        None => "lookman-1.0-ultra".to_string(),
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => "lookman-ai-v1".to_string(),
    };
    let stream = match body.get("stream") {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() == Some(1.0),
        Some(Value::String(s)) => matches!(s.to_ascii_lowercase().as_str(), "true" | "1" | "yes" | "on"),
        _ => false,
    };
    Ok(ChatRequest { messages, image, params: GenParams::from_request(&body), model, stream })
}

fn sse(events: impl futures_util::Stream<Item = String> + Send + 'static) -> Response {
    let body = Body::from_stream(events.map(|e| Ok::<_, std::convert::Infallible>(format!("data: {e}\n\n"))));
    ([(header::CONTENT_TYPE, "text/event-stream; charset=utf-8"), (header::CACHE_CONTROL, "no-cache")], body)
        .into_response()
}

async fn chat_completions(State(api): State<ModelApi>, body: Bytes) -> Response {
    let req = match parse_request(&body) {
        Ok(r) => r,
        Err(res) => return res,
    };
    if req.stream {
        return stream_openai(api, req);
    }
    match api.engine.complete(&req.messages, req.image.as_deref(), req.params).await {
        Ok(text) => Json(json!({
            "id": format!("chatcmpl-{}", now_ms()),
            "object": "chat.completion",
            "created": now_s(),
            "model": req.model,
            "provider": api.engine.provider,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        }))
        .into_response(),
        Err(e) => {
            eprintln!("[Lookman AI] Generation error: {e}");
            detail(StatusCode::INTERNAL_SERVER_ERROR, &e)
        }
    }
}

fn stream_openai(api: ModelApi, req: ChatRequest) -> Response {
    let pieces = api.engine.stream(&req.messages, req.image.as_deref(), req.params);
    let model = req.model;
    sse(async_stream::stream! {
        futures_util::pin_mut!(pieces);
        while let Some(piece) = pieces.next().await {
            match piece {
                Ok(text) => yield json!({
                    "id": format!("chatcmpl-{}", now_ms()),
                    "object": "chat.completion.chunk",
                    "created": now_s(),
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}],
                }).to_string(),
                Err(e) => {
                    eprintln!("[Lookman AI] Stream generation error: {e}");
                    yield json!({"error": e}).to_string();
                    return;
                }
            }
        }
        yield "[DONE]".to_string();
    })
}

async fn stream_chat(State(api): State<ModelApi>, body: Bytes) -> Response {
    let req = match parse_request(&body) {
        Ok(r) => r,
        Err(res) => return res,
    };
    let pieces = api.engine.stream(&req.messages, req.image.as_deref(), req.params);
    let provider = api.engine.provider.clone();
    sse(async_stream::stream! {
        futures_util::pin_mut!(pieces);
        while let Some(piece) = pieces.next().await {
            match piece {
                Ok(text) => yield json!({"chunk": text, "provider": provider, "done": false}).to_string(),
                Err(e) => {
                    eprintln!("[Lookman AI] Stream generation error: {e}");
                    yield json!({"error": e, "done": true}).to_string();
                    return;
                }
            }
        }
        yield json!({"done": true, "provider": provider}).to_string();
    })
}
