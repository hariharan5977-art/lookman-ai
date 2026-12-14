//! Lookman AI - Dedicated Conversational AI Server (entry point, was server.js).
//!
//!   lookman-ai               start the web chat + API server (was `npm start`)
//!   lookman-ai ai:train      fine-tune lookman-ai-v1          (was `npm run ai:train`)
//!   lookman-ai ai:serve      start the PyTorch GPU server     (was `npm run ai:serve`)
//!   lookman-ai ai:comfyui    start ComfyUI                    (was `npm run ai:comfyui`)

use std::process::ExitCode;

use axum::ServiceExt;
use lookman_ai::config::{find_project_root, AppConfig};
use lookman_ai::scripts::SCRIPTS;

fn usage() {
    println!("Usage: lookman-ai [serve | ai:train | ai:serve | ai:comfyui] [args...]\n");
    println!("  serve        Start the Lookman AI web chat and API server (default)");
    for s in &SCRIPTS {
        println!("  {:<12} {}", s.name, s.about);
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("serve") | Some("start") => serve(),
        Some("-h") | Some("--help") | Some("help") => {
            usage();
            ExitCode::SUCCESS
        }
        Some(cmd) => match SCRIPTS.iter().find(|s| s.name == cmd || s.name.trim_start_matches("ai:") == cmd) {
            Some(script) => match lookman_ai::scripts::run(&find_project_root(), script, &args[1..]) {
                Ok(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
                Err(e) => {
                    eprintln!("[Lookman AI] {e}");
                    ExitCode::FAILURE
                }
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
        Err(e) => {
            eprintln!("[Lookman AI] {e}");
            return ExitCode::FAILURE;
        }
    };
    let (host, port) = (config.host.clone(), config.port);
    let listener = match tokio::net::TcpListener::bind((host.as_str(), port)).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[Lookman AI] Cannot listen on {host}:{port}: {e}");
            return ExitCode::FAILURE;
        }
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
        Err(e) => {
            eprintln!("[Lookman AI] Server error: {e}");
            ExitCode::FAILURE
        }
    }
}
