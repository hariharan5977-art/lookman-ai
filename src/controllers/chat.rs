//! Chat Controller (was controllers/chatController.js):
//! model discovery, OpenAI-compatible completions, and the web app's SSE stream.

use std::convert::Infallible;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use futures_util::{pin_mut, StreamExt};
use serde_json::{json, Value};

use super::{json_response, now_ms, now_s};
use crate::body::JsBody;
use crate::js;
use crate::models::{ChatRequest, AVAILABLE_MODELS};
use crate::AppState;

/// GET /v1/models and GET /api/models
pub async fn list_models() -> Response {
    let data: Vec<Value> = AVAILABLE_MODELS
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "created": 1714000000,
                "owned_by": "lookman-technologies",
                "permission": [],
                "root": m.id,
                "name": m.name,
                "description": m.description,
                "capabilities": m.capabilities,
            })
        })
        .collect();
    json_response(StatusCode::OK, &json!({ "object": "list", "data": data }))
}

/// `{ messages, model, imageBase64 } = req.body || {}` with the model defaulted. None when `messages` is not an array.
fn chat_request(state: &AppState, body: &Value) -> Option<ChatRequest> {
    let messages = js::get(Some(body), "messages")?.as_array()?.clone();
    let model = js::get(Some(body), "model");
    Some(ChatRequest {
        messages,
        model: if js::truthy(model) { model.cloned().unwrap_or_default() } else { json!(state.model.default_model()) },
        image_base64: js::get(Some(body), "imageBase64").cloned(),
    })
}

fn sse_response<S>(stream: S) -> Response
where
    S: futures_util::Stream<Item = Result<Bytes, Infallible>> + Send + 'static,
{
    let mut res = Response::new(Body::from_stream(stream));
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    h.insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
    res
}

fn sse_event(payload: &Value) -> Bytes {
    Bytes::from(format!("data: {payload}\n\n"))
}

/// POST /v1/chat/completions (OpenAI-compatible endpoint)
pub async fn chat_completions(State(state): State<AppState>, JsBody(body): JsBody) -> Response {
    let Some(req) = chat_request(&state, &body) else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "error": { "message": "`messages` array is required." } }),
        );
    };
    let chosen_model = req.model.clone();

    if js::truthy(js::get(Some(&body), "stream")) {
        let chunks = state.model.clone().stream_response(req);
        let events = async_stream::stream! {
            pin_mut!(chunks);
            while let Some(item) = chunks.next().await {
                match item {
                    Ok(c) => yield Ok(sse_event(&json!({
                        "id": format!("chatcmpl-{}", now_ms()),
                        "object": "chat.completion.chunk",
                        "created": now_s(),
                        "model": chosen_model,
                        "choices": [{ "index": 0, "delta": { "content": c.chunk }, "finish_reason": null }],
                    }))),
                    Err(e) => {
                        eprintln!("[Lookman AI] Streaming error: {e}");
                        yield Ok(sse_event(&json!({ "error": e })));
                        return;
                    }
                }
            }
            yield Ok(Bytes::from_static(b"data: [DONE]\n\n"));
        };
        return sse_response(events);
    }

    match state.model.generate_response(&req).await {
        Ok(result) => json_response(
            StatusCode::OK,
            &json!({
                "id": format!("chatcmpl-{}", now_ms()),
                "object": "chat.completion",
                "created": now_s(),
                "model": chosen_model,
                "provider": result.provider,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": result.content },
                    "finish_reason": "stop",
                }],
                "usage": { "prompt_tokens": 120, "completion_tokens": 380, "total_tokens": 500 },
            }),
        ),
        Err(e) => json_response(StatusCode::INTERNAL_SERVER_ERROR, &json!({ "error": { "message": e } })),
    }
}

/// POST /api/chat/stream (the web chat's SSE endpoint)
pub async fn stream_chat(State(state): State<AppState>, JsBody(body): JsBody) -> Response {
    let Some(req) = chat_request(&state, &body) else {
        return json_response(StatusCode::BAD_REQUEST, &json!({ "error": "`messages` array is required." }));
    };
    let chunks = state.model.clone().stream_response(req);
    let events = async_stream::stream! {
        pin_mut!(chunks);
        while let Some(item) = chunks.next().await {
            match item {
                Ok(c) => yield Ok(sse_event(&json!({ "chunk": c.chunk, "provider": c.provider, "done": false }))),
                Err(e) => {
                    yield Ok(sse_event(&json!({ "error": e, "done": true })));
                    return;
                }
            }
        }
        yield Ok(sse_event(&json!({ "done": true })));
    };
    sse_response(events)
}
