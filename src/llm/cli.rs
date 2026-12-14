//! Talk to lookman-ai-v1 directly, without the web page:
//!   lookman-ai chat [--image FILE]            conversation in the terminal (/image, /reset, /exit)
//!   lookman-ai ask [--image FILE] QUESTION    one answer printed to stdout (question from stdin if omitted)
//! Status lines go to stderr, so `ask` output can be piped or saved.

use std::io::Write;
use std::path::Path;

use base64::Engine as _;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};

use super::engine::{Engine, GenParams};
use super::LlmConfig;

/// `--image FILE` anywhere in the arguments; the rest are returned in order.
fn take_image(args: &[String]) -> Result<(Option<String>, Vec<String>), String> {
    let mut image = None;
    let mut rest = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--image" || a == "-i" {
            let path = it.next().ok_or("--image needs a file name")?;
            image = Some(load_image(Path::new(path))?);
        } else {
            rest.push(a.clone());
        }
    }
    Ok((image, rest))
}

/// An image file as a data URL.
fn load_image(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let mime = match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        Some("bmp") => "image/bmp",
        Some("gif") => "image/gif",
        _ => "image/jpeg",
    };
    Ok(format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))
}

async fn start_engine(cfg: &LlmConfig) -> Result<Engine, String> {
    eprintln!("[Lookman AI] Loading {} ...", cfg.model.display());
    let started = std::time::Instant::now();
    let engine = Engine::start(cfg).await?;
    eprintln!("[Lookman AI] Ready on {} in {:.1}s", engine.device_name(), started.elapsed().as_secs_f64());
    Ok(engine)
}

/// Streams one answer to stdout and returns it.
async fn answer(engine: &Engine, history: &[Value], image: Option<&str>) -> Result<String, String> {
    let pieces = engine.stream(history, image, GenParams::default());
    futures_util::pin_mut!(pieces);
    let mut out = std::io::stdout();
    let mut text = String::new();
    while let Some(piece) = pieces.next().await {
        let piece = piece?;
        print!("{piece}");
        let _ = out.flush();
        text.push_str(&piece);
    }
    println!();
    Ok(text)
}

pub async fn ask(cfg: LlmConfig, args: &[String]) -> Result<(), String> {
    let (image, words) = take_image(args)?;
    let question = if words.is_empty() {
        let mut input = String::new();
        tokio::io::stdin().read_to_string(&mut input).await.map_err(|e| format!("Cannot read the question: {e}"))?;
        input.trim().to_string()
    } else {
        words.join(" ")
    };
    if question.is_empty() {
        return Err("Ask a question: lookman-ai ask \"How much storage do 16 4MP cameras need for 30 days?\"".into());
    }
    let engine = start_engine(&cfg).await?;
    answer(&engine, &[json!({"role": "user", "content": question})], image.as_deref()).await.map(|_| ())
}

pub async fn chat(cfg: LlmConfig, args: &[String]) -> Result<(), String> {
    let (mut image, _) = take_image(args)?;
    let engine = start_engine(&cfg).await?;
    eprintln!("Lookman AI chat. Commands: /image FILE (attach to your next message), /reset, /exit");
    let mut history: Vec<Value> = Vec::new();
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    loop {
        print!("\nYou> ");
        let _ = std::io::stdout().flush();
        let Some(line) = lines.next_line().await.map_err(|e| e.to_string())? else { break };
        let line = line.trim();
        match line.split_once(' ').map_or((line, ""), |(c, rest)| (c, rest.trim())) {
            ("", _) => continue,
            ("/exit" | "/quit", _) => break,
            ("/reset", _) => {
                history.clear();
                image = None;
                eprintln!("(conversation cleared)");
                continue;
            }
            ("/image", path) if !path.is_empty() => {
                match load_image(Path::new(path.trim_matches('"'))) {
                    Ok(img) => {
                        image = Some(img);
                        eprintln!("(image attached to your next message)");
                    }
                    Err(e) => eprintln!("{e}"),
                }
                continue;
            }
            ("/image", _) => {
                eprintln!("Usage: /image C:\\path\\to\\snapshot.jpg");
                continue;
            }
            _ => {}
        }
        history.push(json!({"role": "user", "content": line}));
        print!("\nLookman AI> ");
        match answer(&engine, &history, image.as_deref()).await {
            Ok(reply) => history.push(json!({"role": "assistant", "content": reply})),
            Err(e) => {
                eprintln!("\n[Lookman AI] {e}");
                history.pop();
            }
        }
        image = None;
    }
    Ok(())
}
