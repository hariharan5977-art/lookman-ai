//! Tools Controller (was controllers/toolsController.js): CCTV storage/bandwidth and DORI calculators.

use axum::http::StatusCode;
use axum::response::Response;
use serde_json::json;

use super::json_response;
use crate::body::JsBody;
use crate::js;
use crate::models::cctv_knowledge::{self, DoriInput, StorageInput};

/// POST /api/tools/calculate-storage
pub async fn calculate_storage(JsBody(body): JsBody) -> Response {
    let field = |name: &str| js::get(Some(&body), name);
    let result = cctv_knowledge::calculate_storage(&StorageInput {
        cameras: field("cameras"),
        days: field("days"),
        resolution: field("resolution"),
        fps: field("fps"),
        codec: field("codec"),
    });
    json_response(StatusCode::OK, &json!({ "success": true, "result": result.to_json() }))
}

/// POST /api/tools/calculate-dori
pub async fn calculate_dori(JsBody(body): JsBody) -> Response {
    let field = |name: &str| js::get(Some(&body), name);
    let result = cctv_knowledge::calculate_dori_distance(&DoriInput {
        focal_length_mm: field("focalLengthMm"),
        sensor_type: field("sensorType"),
        resolution_width: field("resolutionWidth"),
    });
    json_response(StatusCode::OK, &json!({ "success": true, "result": result.to_json() }))
}
