//! `lookman-ai ai:serve`: the model API on port 8099, replacing the PyTorch server with the same endpoints and
//! JSON shapes, so the web chat server (LOOKMAN_LOCAL_AI_URL) and other clients keep working:
//! - GET  /health                 engine status
//! - GET  /v1/models              the model list
//! - POST /v1/chat/completions    OpenAI-style answer, or OpenAI-style SSE with `"stream": true`
//! - POST /api/chat/stream        SSE of `{"chunk", "provider", "done"}` events

use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::middleware;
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
    model_file: String,
}

pub fn router(engine: Arc<Engine>, cfg: &LlmConfig) -> Router {
    let state = ModelApi { engine, model_file: cfg.model.display().to_string() };
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/api/chat/stream", post(stream_chat))
        .layer(middleware::from_fn(crate::routes::cors))
        .with_state(state)
}

/// Binds first (so a busy port fails at once), then loads the model, then serves until Ctrl+C.
pub async fn serve(cfg: LlmConfig) -> Result<(), String> {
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
