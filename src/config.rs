//! Application configuration (was config/appConfig.js).
//! Reads `.env` from the current directory (like the `dotenv` package) without overriding variables already set.

use std::path::{Path, PathBuf};

use crate::js;

#[derive(Clone, Debug)]
pub struct AppConfig {
    pub port: u16,
    pub host: String,
    pub company_name: String,
    pub platform_name: String,
    pub version: &'static str,
    pub local_pytorch_url: String,
    /// Key for the local model API (`lookman-ai ai:serve` with LOOKMAN_AI_API_KEY set).
    pub local_ai_key: Option<String>,
    pub gemini_api_key: Option<String>,
    pub gemini_model: String,
    pub default_model: &'static str,
    /// Request body limit for JSON and form bodies (Express: '30mb').
    pub body_limit: usize,
    /// Folder holding `views/` and `public/` (was `__dirname`).
    pub web_root: PathBuf,
}

/// `process.env.NAME || fallback`: unset or empty falls back.
fn env_or(name: &str, fallback: &str) -> String {
    std::env::var(name).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| fallback.to_string())
}

impl AppConfig {
    pub fn from_env() -> Result<Self, String> {
        let _ = dotenvy::from_path(Path::new(".env"));

        // Number(process.env.PORT) || 3000
        let port = match std::env::var("PORT") {
            Ok(raw) => {
                let n = js::string_to_number(&raw);
                if n == 0.0 || n.is_nan() {
                    3000
                } else if n.fract() == 0.0 && (1.0..65536.0).contains(&n) {
                    n as u16
                } else {
                    return Err(format!("PORT must be an integer between 1 and 65535, got {raw:?}"));
                }
            }
            Err(_) => 3000,
        };

        Ok(Self {
            port,
            host: env_or("HOST", "0.0.0.0"),
            company_name: env_or("COMPANY_NAME", "Lookman Security Technologies"),
            platform_name: env_or("PLATFORM_NAME", "Lookman AI"),
            version: env!("CARGO_PKG_VERSION"),
            local_pytorch_url: env_or("LOOKMAN_LOCAL_AI_URL", "http://127.0.0.1:8099"),
            local_ai_key: std::env::var("LOOKMAN_AI_API_KEY")
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty()),
            gemini_api_key: std::env::var("GEMINI_API_KEY").ok().filter(|v| !v.is_empty()),
            gemini_model: env_or("GEMINI_MODEL", "gemini-2.0-flash"),
            default_model: "lookman-1.0-ultra",
            body_limit: 30 * 1024 * 1024,
            web_root: find_project_root(),
        })
    }
}

/// The project folder: `LOOKMAN_ROOT` if set, else the first folder holding `views/index.html` among the current
/// directory and its parents, then the executable's folder and its parents (so `target\release\lookman-ai.exe`
/// finds the project two levels up). Falls back to the current directory.
pub fn find_project_root() -> PathBuf {
    if let Ok(root) = std::env::var("LOOKMAN_ROOT") {
        if !root.is_empty() {
            return PathBuf::from(root);
        }
    }
    let is_root = |p: &Path| p.join("views").join("index.html").is_file();
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if let Some(found) = cwd.ancestors().find(|p| is_root(p)) {
        return found.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(found) = exe.ancestors().skip(1).find(|p| is_root(p)) {
            return found.to_path_buf();
        }
    }
    cwd
}
