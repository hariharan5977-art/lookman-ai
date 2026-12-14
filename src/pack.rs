//! `lookman-ai ai:build-pack`: builds lookman-ai-v1 into a COLORON VMS "AI Descriptions" model pack
//! (was ai_engine/vms_addon/build_vms_pack.ps1; same steps, same layout):
//!   1. merge the LoRA into Qwen/Qwen3-VL-2B-Instruct        (Python: ai_engine/vms_addon/merge_lora.py)
//!   2. convert to GGUF f16 with llama.cpp at the VMS runtime commit (Python: convert_hf_to_gguf.py, b12977)
//!   3. quantise to Q4_K_M                                    (llama-quantize)
//!   4. stage models/ runtime/ licenses/ + summary-pack.json, checking every runtime and mmproj file against
//!      the SHA-256 list recorded when the stock pack was downloaded.
//!
//! Steps 1-2 need PyTorch and llama.cpp's converter, which are Python. The f16 GGUF from step 2 is also what
//! `lookman-ai ai:serve` and `lookman-ai chat` run. The staged folder is not trusted by the VMS until it is
//! wrapped in a signed ai.summary .vmsaddon; this command signs nothing.

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

const Q4_NAME: &str = "LookmanAI-v1-Qwen3VL-2B-Q4_K_M.gguf";
const MMPROJ: &str = "models/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf";

pub struct PackOptions {
    pub work: PathBuf,
    pub stock_dir: PathBuf,
    pub llama_src: PathBuf,
    pub skip_build: bool,
}

pub const USAGE: &str =
    "lookman-ai ai:build-pack [--work D:\\ai-models\\lookman-ai-v1] [--stock-dir D:\\ai-models\\qwen3vl] [--llama-src D:\\ai-src\\llama.cpp] [--skip-build]";

impl PackOptions {
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut o = Self {
            work: PathBuf::from(r"D:\ai-models\lookman-ai-v1"),
            stock_dir: PathBuf::from(r"D:\ai-models\qwen3vl"),
            llama_src: PathBuf::from(r"D:\ai-src\llama.cpp"),
            skip_build: false,
        };
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let mut value = || it.next().map(PathBuf::from).ok_or(format!("{a} needs a folder\nUsage: {USAGE}"));
            match a.to_ascii_lowercase().as_str() {
                "--work" => o.work = value()?,
                "--stock-dir" => o.stock_dir = value()?,
                "--llama-src" => o.llama_src = value()?,
                "--skip-build" => o.skip_build = true,
                _ => return Err(format!("Unknown option {a}\nUsage: {USAGE}")),
            }
        }
        Ok(o)
    }
}

fn run(program: &Path, args: &[&std::ffi::OsStr]) -> Result<(), String> {
    let status = Command::new(program)
        .args(args)
        .env("HF_HUB_OFFLINE", "1")
        .status()
        .map_err(|e| format!("Cannot start {}: {e}", program.display()))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{} failed with exit code {}", program.display(), status.code().unwrap_or(-1)))
    }
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// SHA256SUMS.txt lines `<hash> *<path>`, keyed by path with `/` separators.
fn read_sums(path: &Path) -> Result<HashMap<String, String>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    Ok(text
        .lines()
        .filter_map(|l| {
            let (hash, name) = l.trim_end().split_once(" *")?;
            // PowerShell's -match was case-insensitive, so upper-case hashes counted too.
            (hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| (name.replace('\\', "/"), hash.to_ascii_lowercase()))
        })
        .collect())
}

/// Files of a folder in name order (the order Windows lists them).
fn files_in(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("Cannot list {}: {e}", dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort_by_key(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase()));
    Ok(files)
}

struct Stage {
    dir: PathBuf,
    files: Map<String, Value>,
}

impl Stage {
    fn add(&mut self, src: &Path, rel: &str, expected: Option<&str>) -> Result<(), String> {
        let hash = sha256_file(src)?;
        if expected.is_some_and(|e| e != hash) {
            return Err(format!("SHA-256 mismatch for {}", src.display()));
        }
        let dest = self.dir.join(rel);
        fs::copy(src, &dest).map_err(|e| format!("Cannot copy {} to {}: {e}", src.display(), dest.display()))?;
        self.files.insert(rel.replace('\\', "/"), Value::String(hash));
        Ok(())
    }
}

pub fn build(root: &Path, o: &PackOptions) -> Result<(), String> {
    let here = root.join("ai_engine").join("vms_addon");
    let python = root.join("ai_engine").join(".venv").join("Scripts").join("python.exe");
    let merged = o.work.join("merged-hf");
    let f16 = o.work.join("lookman-ai-v1-f16.gguf");
    let q4 = o.work.join(Q4_NAME);

    if !o.skip_build {
        run(&python, &[here.join("merge_lora.py").as_os_str(), "--out".as_ref(), merged.as_os_str()])?;
        let convert = o.llama_src.join("convert_hf_to_gguf.py");
        run(
            &python,
            &[
                convert.as_os_str(),
                merged.as_os_str(),
                "--outtype".as_ref(),
                "f16".as_ref(),
                "--outfile".as_ref(),
                f16.as_os_str(),
            ],
        )?;
        let quantize = o.stock_dir.join("llama-cpu").join("llama-quantize.exe");
        run(&quantize, &[f16.as_os_str(), q4.as_os_str(), "Q4_K_M".as_ref()])?;
    }

    let sums = read_sums(&o.stock_dir.join("SHA256SUMS.txt"))?;
    let stage_dir = o.work.join("pack").join("AiSummaryPack");
    if stage_dir.exists() {
        fs::remove_dir_all(&stage_dir).map_err(|e| format!("Cannot clear {}: {e}", stage_dir.display()))?;
    }
    for sub in ["runtime", "models", "licenses"] {
        fs::create_dir_all(stage_dir.join(sub)).map_err(|e| format!("Cannot create {}: {e}", stage_dir.display()))?;
    }
    let mut stage = Stage { dir: stage_dir.clone(), files: Map::new() };

    for f in files_in(&o.stock_dir.join("runtime-min").join("vulkan"))? {
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let expected = sums
            .get(&format!("runtime-min/vulkan/{name}"))
            .ok_or(format!("Runtime file not in SHA256SUMS.txt: {name}"))?;
        stage.add(&f, &format!("runtime/{name}"), Some(expected))?;
    }
    stage.add(&q4, &format!("models/{Q4_NAME}"), None)?;
    stage.add(&o.stock_dir.join(MMPROJ), MMPROJ, sums.get(MMPROJ).map(String::as_str))?;
    for l in files_in(&o.stock_dir.join("licenses"))? {
        stage.add(&l, &format!("licenses/{}", l.file_name().unwrap().to_string_lossy()), None)?;
    }
    let card = here.join("MODEL_CARD.md");
    if card.is_file() {
        stage.add(&card, "licenses/LookmanAI-v1_MODEL_CARD.md", None)?;
    }

    let adapter_sha = sha256_file(
        &root.join("ai_engine").join("trained_models").join("lookman-ai-v1").join("adapter_model.safetensors"),
    )?;
    let manifest = json!({
        "schema": 1,
        "name": "COLORON VMS AI Summary pack (Lookman AI v1)",
        "model": format!("models/{Q4_NAME}"),
        "mmproj": MMPROJ,
        "server": "runtime/llama-server.exe",
        "sources": {
            "model": format!("Qwen/Qwen3-VL-2B-Instruct (Apache-2.0) + LoRA lookman-ai-v1 (adapter sha256 {adapter_sha}), merged, llama.cpp 1579b025 convert, Q4_K_M"),
            "mmproj": "huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF (revision 52d6c8ff), Apache-2.0 (vision tower unchanged by the LoRA)",
            "runtime": "github.com/ggml-org/llama.cpp build b12977 (commit 1579b0254), win-vulkan-x64, MIT",
        },
        "files": stage.files,
    });
    // UTF-8 without BOM: the VMS parses the raw bytes and rejects a BOM.
    let manifest_path = stage_dir.join("summary-pack.json");
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest).unwrap())
        .map_err(|e| format!("Cannot write {}: {e}", manifest_path.display()))?;

    let count = manifest["files"].as_object().map_or(0, Map::len);
    let size: u64 = walk_size(&stage_dir);
    println!("Staged {count} files, {} MB -> {}", size / (1024 * 1024), stage_dir.display());
    println!("summary-pack.json SHA-256: {}", sha256_file(&manifest_path)?);
    println!("Not trusted by the VMS until pinned or wrapped in a signed ai.summary .vmsaddon.");
    Ok(())
}

fn walk_size(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|e| {
                    let p = e.path();
                    if p.is_dir() {
                        walk_size(&p)
                    } else {
                        e.metadata().map(|m| m.len()).unwrap_or(0)
                    }
                })
                .sum()
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_and_checksum_list() {
        let o = PackOptions::parse(&["--work".into(), "X".into(), "--skip-build".into()]).unwrap();
        assert_eq!((o.work, o.skip_build), (PathBuf::from("X"), true));
        assert!(PackOptions::parse(&["--bogus".into()]).is_err());

        let dir = std::env::temp_dir().join(format!("lookman-pack-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let sums = dir.join("SHA256SUMS.txt");
        let h = "a".repeat(64);
        fs::write(&sums, format!("{h} *runtime-min\\vulkan\\llama-server.exe\nnot a line\n{} *x\n", "B".repeat(64)))
            .unwrap();
        let parsed = read_sums(&sums).unwrap();
        assert_eq!(parsed.get("runtime-min/vulkan/llama-server.exe"), Some(&h));
        assert_eq!(parsed.get("x"), Some(&"b".repeat(64)));
        assert_eq!(parsed.len(), 2);
        fs::write(dir.join("abc.txt"), b"abc").unwrap();
        assert_eq!(
            sha256_file(&dir.join("abc.txt")).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}
