//! Health Controller (was controllers/healthController.js): runtime status and active inference mode.

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::Response;
use serde_json::{json, Value};

use super::{iso_now, json_response};
use crate::js;
use crate::AppState;

/// GET /api/health
pub async fn get_health(State(state): State<AppState>) -> Response {
    let local = state.model.check_local_pytorch_health().await;
    let active = js::truthy(local.as_ref());
    let mode = if active { "PYTORCH_LORA_GPU_ACTIVE" } else { state.model.mode() };
    json_response(
        StatusCode::OK,
        &json!({
            "status": "ONLINE",
            "system": format!("{} Dedicated Intelligence Core", state.config.platform_name),
            "architecture": "MVC",
            "version": state.config.version,
            "mode": mode,
            "localPyTorch": if active { local.unwrap_or(Value::Null) } else { Value::Null },
            "timestamp": iso_now(),
        }),
    )
}
