//! Routes (was routes/*.js and the middleware in server.js).
//!
//! Express matched routes case-insensitively and accepted one trailing slash (`/API/Health/`); `normalize_path`
//! rewrites such paths to the canonical route before routing so the same URLs keep working.

use axum::extract::Request;
use axum::http::{header, HeaderValue, Method, StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;

use crate::controllers::{chat, health, not_found, tools, view};
use crate::{static_files, AppState};

const ROUTES: [&str; 8] = [
    "/",
    "/v1/models",
    "/v1/chat/completions",
    "/api/models",
    "/api/chat/stream",
    "/api/tools/calculate-storage",
    "/api/tools/calculate-dori",
    "/api/health",
];

pub fn router(state: AppState) -> Router {
    let public = state.config.web_root.join("public");

    Router::new()
        // OpenAI-compatible API (/v1)
        .route("/v1/models", get(chat::list_models))
        .route("/v1/chat/completions", post(chat::chat_completions))
        // Internal web app API (/api)
        .route("/api/models", get(chat::list_models))
        .route("/api/chat/stream", post(chat::stream_chat))
        .route("/api/tools/calculate-storage", post(tools::calculate_storage))
        .route("/api/tools/calculate-dori", post(tools::calculate_dori))
        .route("/api/health", get(health::get_health))
        // Views
        .route("/", get(view::render_home))
        // A known path with another method was a 404 in Express, not a 405.
        .method_not_allowed_fallback(not_found)
        // Static assets (CSS, client JS) from public/, without directory index pages. Express checked
        // public/ before the routes; public/ holds only css/ and js/, so no route path is shadowed either way.
        .fallback(move |req: Request| static_files::serve(public.clone(), req))
        .layer(middleware::from_fn(cors))
        .with_state(state)
}

/// `cors()` with its defaults: `Access-Control-Allow-Origin: *` on every response, and every OPTIONS request
/// answered here as a preflight (204) that echoes the requested headers.
pub(crate) async fn cors(req: Request, next: Next) -> Response {
    let any_origin = HeaderValue::from_static("*");
    if req.method() != Method::OPTIONS {
        let mut res = next.run(req).await;
        res.headers_mut().insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, any_origin);
        return res;
    }
    let mut res = StatusCode::NO_CONTENT.into_response();
    let headers = res.headers_mut();
    headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, any_origin);
    headers.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET,HEAD,PUT,PATCH,POST,DELETE"));
    headers.insert(header::VARY, HeaderValue::from_static("Access-Control-Request-Headers"));
    let requested: Vec<&str> =
        req.headers().get_all(header::ACCESS_CONTROL_REQUEST_HEADERS).iter().filter_map(|v| v.to_str().ok()).collect();
    if let Ok(v) = HeaderValue::from_str(&requested.join(", ")) {
        if !v.is_empty() {
            headers.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, v);
        }
    }
    res
}

/// `/API/Health/` -> `/api/health`; any other path is left untouched.
pub fn normalize_path(mut req: Request) -> Request {
    let path = req.uri().path();
    let trimmed = if path.len() > 1 { path.strip_suffix('/').unwrap_or(path) } else { path };
    let Some(canonical) = ROUTES.iter().find(|r| r.eq_ignore_ascii_case(trimmed)) else { return req };
    if *canonical == path {
        return req;
    }
    let new_uri = match req.uri().query() {
        Some(q) => format!("{canonical}?{q}"),
        None => canonical.to_string(),
    };
    if let Ok(uri) = new_uri.parse::<Uri>() {
        let mut parts = req.uri().clone().into_parts();
        parts.path_and_query = uri.into_parts().path_and_query;
        if let Ok(rebuilt) = Uri::from_parts(parts) {
            *req.uri_mut() = rebuilt;
        }
    }
    req
}
