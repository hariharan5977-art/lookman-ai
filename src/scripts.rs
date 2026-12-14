//! The AI engine helper commands that used to be npm scripts (`npm run ai:train` and so on).
//! Training, the GPU server and ComfyUI are Python (PyTorch / Hugging Face / ComfyUI) and stay Python;
//! these commands only start them with the project's virtual environment, from the project folder.

use std::path::Path;
use std::process::Command;

pub struct Script {
    pub name: &'static str,
    pub about: &'static str,
    pub script: &'static [&'static str],
    pub args: &'static [&'static str],
}

pub const SCRIPTS: [Script; 3] = [
    Script {
        name: "ai:train",
        about: "Fine-tune the lookman-ai-v1 LoRA (ai_engine/train_lookman_lora.py)",
        script: &["ai_engine", "train_lookman_lora.py"],
        args: &[],
    },
    Script {
        name: "ai:serve",
        about: "Start the PyTorch GPU inference server on port 8099 (ai_engine/serve_lookman_model.py)",
        script: &["ai_engine", "serve_lookman_model.py"],
        args: &[],
    },
    Script {
        name: "ai:comfyui",
        about: "Start ComfyUI with the Lookman nodes on 127.0.0.1:8188",
        script: &["ai_engine", "ComfyUI", "main.py"],
        args: &["--listen", "127.0.0.1", "--port", "8188"],
    },
];

/// Runs a script with ai_engine\.venv's Python from `root`, passing extra arguments through. Returns its exit code.
pub fn run(root: &Path, script: &Script, extra: &[String]) -> Result<i32, String> {
    let python = root.join("ai_engine").join(".venv").join("Scripts").join("python.exe");
    if !python.is_file() {
        return Err(format!("Python virtual environment not found: {}", python.display()));
    }
    let target = script.script.iter().fold(root.to_path_buf(), |p, s| p.join(s));
    let status = Command::new(&python)
        .arg(&target)
        .args(script.args)
        .args(extra)
        .current_dir(root)
        .status()
        .map_err(|e| format!("Could not start {}: {e}", python.display()))?;
    Ok(status.code().unwrap_or(1))
}
