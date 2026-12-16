//! The Lookman AI model engine, in Rust: lookman-ai-v1 as a GGUF model on llama.cpp's `llama-server`.
//! Replaces ai_engine/serve_lookman_model.py (PyTorch).
//!
//! - `runtime`: starts llama-server privately (loopback port, random API key, chosen GPU) and stops it with us
//! - `engine`:  builds prompts and sampling settings the way the PyTorch server did, and streams answers
//! - `server`:  the model API on port 8099 (`lookman-ai ai:serve`), same endpoints as the PyTorch server
//! - `cli`:     talk to the model in the terminal (`lookman-ai chat`, `lookman-ai ask`)
//!
//! Python callers use `ai_engine/lookman_client.py` (stdlib only, no extra deps) to reach the model API.

pub mod cli;
pub mod engine;
pub mod runtime;
pub mod server;

use std::path::{Path, PathBuf};

/// The base model lookman-ai-v1 was fine-tuned from (the LoRA is merged into the GGUF).
pub const BASE_MODEL: &str = "Qwen/Qwen3-VL-2B-Instruct";

/// Same system prompt as the PyTorch server, extended with Python programming expertise.
pub const SYSTEM_PROMPT: &str = concat!(
    "You are Lookman AI, an intelligent conversational and multimodal AI assistant engineered by ",
    "Lookman Security Technologies. Answer the user's exact question directly, clearly, and helpfully. ",
    "You have deep expertise in CCTV surveillance engineering, EN 62676-4 DORI calculations, ",
    "storage/RAID sizing, RTSP/ONVIF protocols, computer vision (YOLO/OpenCV), and software engineering ",
    "including Python programming (scripts, APIs, OpenCV, asyncio, FastAPI, data processing). ",
    "You can read, write, explain, and debug Python code. ",
    "You also understand general programming concepts across languages, as well as general reasoning. ",
    "Known Lookman hardware models: CO-H-2BFDML(V) (2MP Full-Color Bullet), CO-H-2DFDML(V) (2MP Full-Color Turret), ",
    "SHD-VD201LCM, SIP-VB401ADA (4MP IP Bullet), SIP-VD401FDMA (4MP IP Dome), SIP-VPS2032AI & SIP-VPS8032AI (AI PTZ), ",
    "SNVR-V0232AI, SNVR-V0432AI (32CH AI NVR), SXVR-V1615L (16CH XVR). ",
    "Lookman uses B2B/dealer quote-based pricing (exact unit prices are NOT stored in the public catalog; ",
    "STRICTLY NEVER invent or guess INR/USD rupee/dollar amounts or fake model names\u{2014}always state 'Quote-Based via Lookman Sales (+91-44-4798-2947)' ",
    "for unit prices). ",
    "Never fabricate visual detections unless an image is actually attached."
);

const DEFAULT_LLAMA_SERVER: &str = r"D:\ai-models\qwen3vl\llama-vulkan\llama-server.exe";
const DEFAULT_MODEL: &str = r"D:\ai-models\lookman-ai-v1\lookman-ai-v1-f16.gguf";
const DEFAULT_MMPROJ: &str = r"D:\ai-models\qwen3vl\models\mmproj-Qwen3VL-2B-Instruct-F16.gguf";

#[derive(Clone, Debug)]
pub struct LlmConfig {
    /// llama.cpp's llama-server.exe (official b12977 build; the Vulkan build runs on NVIDIA, AMD and Intel GPUs).
    pub llama_server: PathBuf,
    /// lookman-ai-v1 as GGUF (`lookman-ai ai:build-pack` makes the f16 and Q4_K_M files).
    pub model: PathBuf,
    /// Vision projector; `None` runs text-only.
    pub mmproj: Option<PathBuf>,
    /// llama.cpp device id ("Vulkan1"), "none" for CPU; `None` picks the discrete GPU.
    pub device: Option<String>,
    pub ctx_size: u32,
    /// Shown in answers' `provider`.
    pub model_label: String,
    /// Where `ai:serve` listens (same variables as the PyTorch server).
    pub host: String,
    pub port: u16,
    /// Bearer key `ai:serve` requires (LOOKMAN_AI_API_KEY); the web chat server sends the same variable.
    pub api_key: Option<String>,
    /// Print llama-server's own log (LOOKMAN_LLAMA_LOG=1).
    pub show_llama_log: bool,
}

/// The folder whose `.env` configures the model engine: LOOKMAN_ROOT from the environment, else the project folder
/// holding this program (`target\release\lookman-ai.exe` is two levels down). Never the current folder: a `.env`
/// there could name any program as LOOKMAN_LLAMA_SERVER, and `lookman-ai chat` is run from anywhere.
pub fn config_root() -> Option<PathBuf> {
    if let Some(root) = std::env::var_os("LOOKMAN_ROOT").filter(|r| !r.is_empty()) {
        return Some(PathBuf::from(root));
    }
    let exe = std::env::current_exe().ok()?;
    exe.ancestors().skip(1).find(|p| p.join("views").join("index.html").is_file()).map(Path::to_path_buf)
}

/// A file path setting; it must be a full path, so the file found does not depend on the current folder.
fn file_setting(name: &str, value: Option<String>, default: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(value.unwrap_or_else(|| default.to_string()));
    if path.is_absolute() {
        Ok(path)
    } else {
        Err(format!("{name} must be a full path such as {default}, got {}", path.display()))
    }
}

impl LlmConfig {
    /// Reads `root\.env` (see [`config_root`]) without overriding variables already set, then the environment.
    pub fn from_env(root: Option<&Path>) -> Result<Self, String> {
        if let Some(root) = root {
            let _ = dotenvy::from_path(root.join(".env"));
        }
        let var = |name: &str| std::env::var(name).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let mmproj = match var("LOOKMAN_GGUF_MMPROJ") {
            Some(v) if v.eq_ignore_ascii_case("none") => None,
            v => Some(file_setting("LOOKMAN_GGUF_MMPROJ", v, DEFAULT_MMPROJ)?),
        };
        let number = |name: &str, default: u32| -> Result<u32, String> {
            match var(name) {
                Some(v) => v.parse().map_err(|_| format!("{name} must be a whole number, got {v:?}")),
                None => Ok(default),
            }
        };
        let port = number("LOOKMAN_AI_PY_PORT", 8099)?;
        Ok(Self {
            llama_server: file_setting("LOOKMAN_LLAMA_SERVER", var("LOOKMAN_LLAMA_SERVER"), DEFAULT_LLAMA_SERVER)?,
            model: file_setting("LOOKMAN_GGUF_MODEL", var("LOOKMAN_GGUF_MODEL"), DEFAULT_MODEL)?,
            mmproj,
            device: var("LOOKMAN_GPU_DEVICE"),
            ctx_size: number("LOOKMAN_CTX_SIZE", 8192)?,
            model_label: var("LOOKMAN_MODEL_LABEL").unwrap_or_else(|| "Lookman-AI-v1".into()),
            host: var("LOOKMAN_AI_PY_HOST").unwrap_or_else(|| "127.0.0.1".into()),
            port: u16::try_from(port).ok().filter(|p| *p > 0).ok_or("LOOKMAN_AI_PY_PORT must be 1-65535")?,
            api_key: var("LOOKMAN_AI_API_KEY"),
            show_llama_log: var("LOOKMAN_LLAMA_LOG").is_some_and(|v| v != "0"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(windows)]
    fn file_settings_must_be_full_paths() {
        let default = r"D:\models\a.gguf";
        assert_eq!(file_setting("X", None, default).unwrap(), PathBuf::from(default));
        assert_eq!(file_setting("X", Some(r"E:\b.gguf".into()), default).unwrap(), PathBuf::from(r"E:\b.gguf"));
        let err = file_setting("LOOKMAN_LLAMA_SERVER", Some(r"llama\llama-server.exe".into()), default).unwrap_err();
        assert!(err.starts_with("LOOKMAN_LLAMA_SERVER must be a full path"), "{err}");
    }
}
