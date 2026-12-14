//! Lookman AI web server: Rust port of the Express MVC app.
//!
//! Layout (same MVC split as before):
//! - `config`      -> config/appConfig.js
//! - `models`      -> models/LookmanModel.js, models/CctvKnowledgeModel.js
//! - `controllers` -> controllers/*.js
//! - `routes`      -> routes/*.js and server.js middleware
//! - `views/` and `public/` are unchanged and served from disk.

pub mod body;
pub mod config;
pub mod controllers;
pub mod js;
pub mod llm;
pub mod models;
pub mod pack;
pub mod routes;
pub mod scripts;
pub mod static_files;

use std::sync::Arc;

use axum::extract::Request;
use axum::Router;
use tower::util::MapRequest;

use config::AppConfig;
use models::LookmanModel;

/// Shared by every request.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<AppConfig>,
    pub model: Arc<LookmanModel>,
}

/// The complete HTTP service: path normalisation in front of the router.
pub type App = MapRequest<Router, fn(Request) -> Request>;

pub fn build_app(config: AppConfig) -> App {
    let config = Arc::new(config);
    let state = AppState { model: Arc::new(LookmanModel::new(config.clone())), config };
    MapRequest::new(routes::router(state), routes::normalize_path as fn(Request) -> Request)
}
