//! View Controller (was controllers/viewController.js): serves the chat page.

use axum::extract::{Request, State};
use axum::response::Response;

use crate::static_files::send_file;
use crate::AppState;

/// GET / -> views/index.html
pub async fn render_home(State(state): State<AppState>, req: Request) -> Response {
    send_file(state.config.web_root.join("views").join("index.html"), req).await
}
