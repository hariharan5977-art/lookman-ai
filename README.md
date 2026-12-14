# 🛡️ Lookman AI — Sovereign Open-Source AI Platform (Hugging Face + PyTorch + ComfyUI + MVC)

**Lookman AI** is an independent, mobile-responsive conversational & multimodal AI platform—engineered in the style of **Grok, ChatGPT, and Gemini**—powered by your own fine-tuned open-source **PyTorch LoRA model (`lookman-ai-v1`)** built on **Hugging Face `Qwen/Qwen3-VL-2B-Instruct` (Apache 2.0)** and integrated natively with **ComfyUI**. You can use it as a **local LLM** straight from the terminal (`lookman-ai chat`), through an OpenAI-compatible API, or through the web chat. Everything that runs the model is **Rust** (axum + tokio, driving llama.cpp); only training and ComfyUI stay in Python, because PyTorch and ComfyUI are Python.

---

## 🧠 Custom AI Model Stack (Lookman-AI-v1)

| Layer | Technology | Details |
| :--- | :--- | :--- |
| **Open-Source Foundation** | [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | Apache 2.0 license, ungated, multimodal Vision + Text + Code |
| **Training** | **PyTorch CUDA 12.8 (`cu128`) + PEFT** | `bfloat16` LoRA fine-tuning on NVIDIA RTX 5070 |
| **Inference** | **Rust + llama.cpp (b12977, Vulkan)** | `lookman-ai-v1` as GGUF (f16) on the GPU, text + images |
| **Custom Model Weights** | **PEFT LoRA (`lookman-ai-v1`)** | Fine-tuned on Lookman Security Technologies CCTV corpus (`ai_engine/dataset/lookman_cctv_dataset.jsonl`) |
| **Visual Node Studio** | **ComfyUI + `ComfyUI-LookmanAI`** | Custom PyTorch nodes for loading `lookman-ai-v1`, inspecting CCTV images, chatting, and annotating frames |
| **Web Application** | **Rust (axum + tokio) MVC** | Mobile-responsive Chat UI + OpenAI-compatible `/v1/chat/completions` & SSE streaming |

---

## 📁 Project Structure (MVC + AI Engine)

```text
lookman-ai/
├── src/                                  # Rust: model engine, web chat server and tools
│   ├── main.rs                           # Commands: chat, ask, ai:serve, serve, ai:build-pack, ai:train, ai:comfyui
│   ├── config.rs                         # Web chat settings: model API URL, Gemini (.env)
│   ├── models/
│   │   ├── cctv_knowledge.rs             # Storage, bandwidth, RAID & EN 62676-4 DORI math
│   │   ├── mod.rs                        # Routes to local model API -> Gemini Cloud -> Standalone
│   │   └── offline.rs                    # Standalone answers when no model is reachable
│   ├── controllers/
│   │   ├── chat.rs                       # /v1/models, /v1/chat/completions, /api/chat/stream
│   │   ├── tools.rs                      # /api/tools/calculate-storage, /api/tools/calculate-dori
│   │   ├── health.rs                     # /api/health (reports the local model's GPU status)
│   │   └── view.rs                       # Serves views/index.html
│   ├── llm/                              # The model engine: lookman-ai-v1 on llama.cpp
│   │   ├── runtime.rs                    # Starts llama-server privately on the GPU, stops it with lookman-ai
│   │   ├── engine.rs                     # Prompt, history and sampling (same as the old PyTorch server)
│   │   ├── server.rs                     # Model API on port 8099 (ai:serve)
│   │   └── cli.rs                        # Terminal chat (chat, ask)
│   ├── pack.rs                           # ai:build-pack: GGUF files + COLORON VMS model pack
│   ├── routes.rs                         # Routes (/, /v1/*, /api/*) and CORS
│   ├── static_files.rs                   # public/ assets
│   ├── body.rs                           # JSON / form request bodies (30 MB limit)
│   ├── js.rs                             # JavaScript number/string rules the API answers depend on
│   └── scripts.rs                        # Python launchers for ai:train / ai:comfyui
├── views/
│   └── index.html                        # Mobile-responsive HTML view
├── public/
│   ├── css/chat.css                      # Desktop, tablet & mobile stylesheet
│   └── js/chat.js                        # Frontend controller (SSE streaming, drawer, calculators)
├── ai_engine/                            # PyTorch + Hugging Face + ComfyUI Engine
│   ├── dataset/
│   │   └── lookman_cctv_dataset.jsonl    # Custom Lookman CCTV training dataset
│   ├── trained_models/
│   │   └── lookman-ai-v1/                # Fine-tuned PyTorch LoRA weights & model card
│   ├── comfyui_custom_node/              # ComfyUI-LookmanAI PyTorch node pack
│   ├── workflows/
│   │   └── lookman_ai_cctv_workflow.json # Ready-to-load ComfyUI CCTV inspection workflow
│   ├── vms_addon/                        # Model card + Python helpers (LoRA merge, VMS comparison)
│   └── train_lookman_lora.py             # PyTorch + PEFT LoRA fine-tuning trainer
└── Cargo.toml                            # Rust package (binary: lookman-ai)
```

---

## 🚀 Quick Start

### 0. Build the Lookman AI server (once)
Needs Rust ([rustup](https://rustup.rs), MSVC toolchain) and the Visual Studio component
**MSVC v143 - VS 2022 C++ x64/x86 build tools**. From the project folder:
```bash
cargo build --release
```
This produces `target\release\lookman-ai.exe`. The commands below use `cargo run --release --`; running
`target\release\lookman-ai.exe` with the same arguments does the same thing. If linking fails with
`LNK1104: cannot open file 'msvcrt.lib'`, the x64 build tools component is missing from Visual Studio.

### 1. Talk to your model (local LLM)
```bash
cargo run --release -- chat
```
Loads `lookman-ai-v1` on the GPU (a few seconds) and starts a conversation in the terminal. In the chat,
`/image C:\path\snapshot.jpg` attaches a CCTV image to your next message, `/reset` clears the conversation and
`/exit` quits. For a single answer (scripts, pipes):
```bash
cargo run --release -- ask "How much storage do 16 4MP cameras need for 30 days?"
cargo run --release -- ask --image snapshot.jpg "Describe this scene"
```

### 2. Serve the model to other apps (OpenAI-compatible API)
```bash
cargo run --release -- ai:serve
```
Runs at `http://127.0.0.1:8099`: `/v1/chat/completions` (with `"stream": true` for SSE), `/v1/models`, `/health`,
and `/api/chat/stream`. Images go in `imageBase64`. Any OpenAI-compatible client can use it.

It is for programs, not web pages: no CORS, request bodies must be `application/json`, and it only answers requests
addressed to `127.0.0.1` or `localhost`. To require a key, set `LOOKMAN_AI_API_KEY` in `.env`. Clients then send
`Authorization: Bearer <key>`, and the web chat (step 4) sends it by itself. Opening the API to other computers
(`LOOKMAN_AI_PY_HOST=0.0.0.0`) only works when a key is set.

The model runs on llama.cpp's `llama-server` (official build b12977, Vulkan, which runs on NVIDIA, AMD and Intel GPUs).
`lookman-ai` starts it on a private loopback port (picked by llama-server itself) with a random key, picks the discrete
GPU, and closes it when `lookman-ai` exits. File locations and options are in `.env` in the project folder (see
`.env.example`): `LOOKMAN_LLAMA_SERVER`, `LOOKMAN_GGUF_MODEL`, `LOOKMAN_GGUF_MMPROJ` (full paths), `LOOKMAN_GPU_DEVICE`,
`LOOKMAN_CTX_SIZE`, `LOOKMAN_AI_PY_PORT`, `LOOKMAN_AI_API_KEY`. The model commands read only the `.env` of the project
that holds `lookman-ai.exe` (or of `LOOKMAN_ROOT`), never one in the folder you run them from, so a `.env` from
somewhere else cannot make them start a different program.

### 3. Train / retrain the model (Python, PyTorch LoRA)
Add more Q&A pairs to `ai_engine/dataset/lookman_cctv_dataset.jsonl` anytime, then run:
```bash
cargo run --release -- ai:train
cargo run --release -- ai:build-pack
```
`ai:train` saves the LoRA weights into `ai_engine/trained_models/lookman-ai-v1/`. `ai:build-pack` merges them into
the base model and writes the GGUF files that `chat`, `ask` and `ai:serve` run (`lookman-ai-v1-f16.gguf`), plus the
VMS pack (see below). Until you run it, the model commands keep using the previous GGUF.

### 4. Web chat (optional, in the browser)
```bash
cargo run --release
```
Settings come from `.env` in the folder you start it from (see `.env.example`). Open `http://localhost:3000`; it
uses the model API from step 2 when that is running (`LOCAL GPU LIVE`).

### 5. Launch ComfyUI with Lookman AI Custom Nodes
```bash
cargo run --release -- ai:comfyui
```
Open `http://127.0.0.1:8188`, load `lookman_ai_cctv_workflow.json` from the Workflows menu, and run your custom PyTorch Lookman AI nodes:
- **🛡️ Lookman AI Model Loader (PyTorch LoRA)**
- **👁️ Lookman AI CCTV Vision Analyzer**
- **💬 Lookman AI Security Chat**
- **🎯 Lookman AI Annotate CCTV Frame**

---

## 🔌 Using Lookman AI as a COLORON VMS Plugin

The COLORON VMS does **not** call this web app or the model API on port 8099. Its AI features are separately
sold, signed `.vmsaddon` packages (installed to `%ProgramData%\COLORON\VMS\AddOns\<id>`) that only run with a valid
per-PC `.vmslicence`. Lookman AI reaches the VMS in exactly one way: `lookman-ai-v1` packaged as a replacement model
for the **`ai.summary`** add-on ("AI Descriptions and Activity Reports"), which the VMS runs through its own bundled
llama.cpp `llama-server` on a random loopback port.

| Part of this repo | VMS plugin? |
| :--- | :--- |
| Terminal chat, model API (port 8099) and web chat (port 3000) | No: standalone, the VMS never connects to them |
| ComfyUI nodes | No: separate studio |
| `lookman-ai-v1` LoRA, via `ai_engine/vms_addon/` | Yes: as an `ai.summary` model pack |

Build the pack (merge LoRA → GGUF f16 → Q4_K_M → staged `AiSummaryPack` with a BOM-free `summary-pack.json`):
```bash
cargo run --release -- ai:build-pack
```
Options: `--work`, `--stock-dir`, `--llama-src` (defaults `D:\ai-models\lookman-ai-v1`, `D:\ai-models\qwen3vl`,
`D:\ai-src\llama.cpp`) and `--skip-build` to only re-stage existing GGUF files.
The staged folder is not trusted by the VMS until it is wrapped in a signed `ai.summary` `.vmsaddon` with the vendor
tool (`Vms.AddOnTool` in the VMS repository). Compare it with the stock model before shipping it:
`ai_engine\vms_addon\compare_vms_descriptions.py`. Read `ai_engine/vms_addon/MODEL_CARD.md` first: on the current
evaluation `lookman-ai-v1` is **not yet better than stock Qwen3-VL-2B** for VMS descriptions (it guesses gender and
gets storage arithmetic wrong), so it needs image → description training before it is sold as an upgrade.

---

## 🛡️ License
Proprietary to **Lookman Security Technologies**. Base foundation model (`Qwen/Qwen3-VL-2B-Instruct`) licensed under **Apache 2.0**.
