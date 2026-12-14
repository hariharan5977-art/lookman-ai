//! Lookman AI command line (entry point, was server.js and the npm scripts).
//!
//!   lookman-ai chat               talk to lookman-ai-v1 in the terminal (the model itself, no web page)
//!   lookman-ai ask QUESTION       one answer from lookman-ai-v1, printed to stdout
//!   lookman-ai ai:serve           the model API on port 8099 (Rust + llama.cpp; was the PyTorch server)
//!   lookman-ai serve              the web chat + API server on port 3000 (default with no command)
//!   lookman-ai ai:build-pack      build the GGUF model files and the COLORON VMS model pack
//!   lookman-ai ai:train           fine-tune lookman-ai-v1 (Python / PyTorch)
//!   lookman-ai ai:comfyui         start ComfyUI (Python)

use std::future::Future;
use std::process::ExitCode;

use axum::ServiceExt;
use lookman_ai::config::{find_project_root, AppConfig};
use lookman_ai::llm::{self, cli, server, LlmConfig};
use lookman_ai::pack::{self, PackOptions};
use lookman_ai::scripts::SCRIPTS;

fn usage() {
    println!("Usage: lookman-ai <command> [options]\n");
    println!("Use the model (lookman-ai-v1 on llama.cpp):");
    println!("  chat [--image FILE]          Talk to Lookman AI in this terminal");
    println!("  ask [--image FILE] QUESTION  Print one answer (reads the question from stdin if omitted)");
    println!("  ai:serve                     Model API on 127.0.0.1:8099 (OpenAI-compatible)");
    println!("\nWeb chat:");
    println!("  serve                        Web chat and API server on port 3000 (default)");
    println!("\nBuild and train:");
    println!("  ai:build-pack [options]      GGUF model files + COLORON VMS model pack (--help for options)");
    for s in &SCRIPTS {
        println!("  {:<28} {}", s.name, s.about);
    }
    println!("\nSettings come from .env in the project folder (see .env.example).");
}

fn fail(e: impl std::fmt::Display) -> ExitCode {
    eprintln!("[Lookman AI] {e}");
    ExitCode::FAILURE
}

/// Runs an async model command on a fresh runtime.
fn run_llm<F, Fut>(f: F) -> ExitCode
where
    F: FnOnce(LlmConfig) -> Fut,
    Fut: Future<Output = Result<(), String>>,
{
    let cfg = match LlmConfig::from_env(llm::config_root().as_deref()) {
        Ok(c) => c,
        Err(e) => return fail(e),
    };
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    match runtime.block_on(f(cfg)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => fail(e),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest = args.get(1..).unwrap_or_default().to_vec();
    match args.first().map(String::as_str) {
        None | Some("serve") | Some("start") => serve(),
        Some("-h") | Some("--help") | Some("help") => {
            usage();
            ExitCode::SUCCESS
        }
        Some("chat") => run_llm(|cfg| async move { cli::chat(cfg, &rest).await }),
        Some("ask") => run_llm(|cfg| async move { cli::ask(cfg, &rest).await }),
        Some("ai:serve") | Some("serve-model") => run_llm(server::serve),
        Some("ai:build-pack") | Some("build-pack") => {
            if rest.iter().any(|a| a == "--help" || a == "-h") {
                println!("Usage: {}", pack::USAGE);
                return ExitCode::SUCCESS;
            }
            match PackOptions::parse(&rest).and_then(|o| pack::build(&find_project_root(), &o)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => fail(e),
            }
        }
        Some(cmd) => match SCRIPTS.iter().find(|s| s.name == cmd || s.name.trim_start_matches("ai:") == cmd) {
            Some(script) => match lookman_ai::scripts::run(&find_project_root(), script, &rest) {
                Ok(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
                Err(e) => fail(e),
            },
            None => {
                eprintln!("Unknown command: {cmd}\n");
                usage();
                ExitCode::from(2)
            }
        },
    }
}

#[tokio::main]
async fn serve() -> ExitCode {
    let config = match AppConfig::from_env() {
        Ok(c) => c,
        Err(e) => return fail(e),
    };
    let (host, port) = (config.host.clone(), config.port);
    let listener = match tokio::net::TcpListener::bind((host.as_str(), port)).await {
        Ok(l) => l,
        Err(e) => return fail(format!("Cannot listen on {host}:{port}: {e}")),
    };

    println!("=======================================================");
    println!("🧠 LOOKMAN AI - DEDICATED CONVERSATIONAL INTELLIGENCE  ");
    println!("=======================================================");
    println!("• Architecture: MVC (Models / Views / Controllers)");
    println!("• Web Chat UI: http://localhost:{port}");
    println!("• OpenAI-Compatible API: http://localhost:{port}/v1/chat/completions");
    println!("• Active Domain: CCTV & Physical Security Specialist");
    println!("=======================================================\n");

    let app = lookman_ai::build_app(config);
    match axum::serve(listener, ServiceExt::<axum::extract::Request>::into_make_service(app)).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => fail(format!("Server error: {e}")),
    }
}
