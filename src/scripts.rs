//! Launchers for the two parts that must stay Python: LoRA training (PyTorch / PEFT) and ComfyUI (which only
//! loads Python nodes). They run with the project's virtual environment, from the project folder.
//! The model server is Rust now (`lookman-ai ai:serve`, see `llm`).

use std::path::Path;
use std::process::Command;

pub struct Script {
    pub name: &'static str,
    pub about: &'static str,
    pub script: &'static [&'static str],
    pub args: &'static [&'static str],
}

pub const SCRIPTS: [Script; 2] = [
    Script {
        name: "ai:train",
        about: "Fine-tune the lookman-ai-v1 LoRA (Python: ai_engine/train_lookman_lora.py)",
        script: &["ai_engine", "train_lookman_lora.py"],
        args: &[],
    },
    Script {
        name: "ai:comfyui",
        about: "Start ComfyUI with the Lookman nodes on 127.0.0.1:8188 (Python)",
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
