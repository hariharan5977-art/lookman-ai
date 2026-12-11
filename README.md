# 🛡️ Lookman AI — Sovereign Open-Source AI Platform (Hugging Face + PyTorch + ComfyUI + MVC)

**Lookman AI** is an independent, mobile-responsive conversational & multimodal AI platform—engineered in the style of **Grok, ChatGPT, and Gemini**—powered by your own fine-tuned open-source **PyTorch LoRA model (`lookman-ai-v1`)** built on **Hugging Face `Qwen/Qwen3-VL-2B-Instruct` (Apache 2.0)** and integrated natively with **ComfyUI**.

---

## 🧠 Custom AI Model Stack (Lookman-AI-v1)

| Layer | Technology | Details |
| :--- | :--- | :--- |
| **Open-Source Foundation** | [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | Apache 2.0 license, ungated, multimodal Vision + Text + Code |
| **Deep Learning Runtime** | **PyTorch CUDA 12.8 (`cu128`)** | Native `bfloat16` training & inference on NVIDIA RTX 5070 |
| **Custom Model Weights** | **PEFT LoRA (`lookman-ai-v1`)** | Fine-tuned on Lookman Security Technologies CCTV corpus (`ai_engine/dataset/lookman_cctv_dataset.jsonl`) |
| **Visual Node Studio** | **ComfyUI + `ComfyUI-LookmanAI`** | Custom PyTorch nodes for loading `lookman-ai-v1`, inspecting CCTV images, chatting, and annotating frames |
| **Web Application** | **Node.js Express MVC** | Mobile-responsive Chat UI + OpenAI-compatible `/v1/chat/completions` & SSE streaming |

---

## 📁 Project Structure (MVC + AI Engine)

```text
lookman-ai/
├── config/
│   └── appConfig.js                      # Centralized environment & PyTorch/Gemini config
├── models/
│   ├── CctvKnowledgeModel.js             # Storage, bandwidth, RAID & EN 62676-4 DORI math
│   └── LookmanModel.js                   # Routes to Local PyTorch GPU -> Gemini Cloud -> Standalone
├── controllers/
│   ├── chatController.js                 # /v1/models, /v1/chat/completions, /api/chat/stream
│   ├── toolsController.js                # /api/tools/calculate-storage, /api/tools/calculate-dori
│   ├── healthController.js               # /api/health (reports PyTorch GPU & LoRA status)
│   └── viewController.js                 # Renders views/index.html
├── routes/
│   ├── index.js                          # Master MVC route aggregator
│   ├── viewRoutes.js                     # Frontend page routes (/)
│   ├── v1Routes.js                       # OpenAI-compatible routes (/v1/*)
│   └── apiRoutes.js                      # Internal web app API routes (/api/*)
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
│   ├── vms_addon/                        # Packs lookman-ai-v1 as a COLORON VMS ai.summary model (see below)
│   ├── train_lookman_lora.py             # PyTorch + PEFT LoRA fine-tuning trainer
│   ├── serve_lookman_model.py            # FastAPI/PyTorch local GPU inference server (port 8099)
│   ├── start_pytorch_server.bat          # One-click launcher for Lookman-AI-v1 GPU server
│   └── start_comfyui.bat                 # One-click launcher for ComfyUI Studio (port 8188)
├── server.js                             # Express MVC bootstrap entry point
└── package.json
```

---

## 🚀 Quick Start

### 1. Train / Retrain Your Custom Lookman AI Model (PyTorch LoRA)
Add more Q&A pairs to `ai_engine/dataset/lookman_cctv_dataset.jsonl` anytime, then run:
```bash
npm run ai:train
```
This trains and saves your custom PyTorch LoRA weights into `ai_engine/trained_models/lookman-ai-v1/`.

### 2. Run Your Custom PyTorch AI Server (GPU)
```bash
npm run ai:serve
```
Runs at `http://127.0.0.1:8099` (OpenAI-compatible + real multimodal CCTV image analysis on GPU).

### 3. Run Lookman AI Web Chat (Mobile-Responsive)
```bash
npm start
```
Open `http://localhost:3000` — automatically connects to your local `lookman-ai-v1` PyTorch GPU server (`PYTORCH GPU LIVE`).

### 4. Launch ComfyUI with Lookman AI Custom Nodes
```bash
npm run ai:comfyui
```
Open `http://127.0.0.1:8188`, load `lookman_ai_cctv_workflow.json` from the Workflows menu, and run your custom PyTorch Lookman AI nodes:
- **🛡️ Lookman AI Model Loader (PyTorch LoRA)**
- **👁️ Lookman AI CCTV Vision Analyzer**
- **💬 Lookman AI Security Chat**
- **🎯 Lookman AI Annotate CCTV Frame**

---

## 🔌 Using Lookman AI as a COLORON VMS Plugin

The COLORON VMS does **not** call this web app or the PyTorch server on port 8099. Its AI features are separately
sold, signed `.vmsaddon` packages (installed to `%ProgramData%\COLORON\VMS\AddOns\<id>`) that only run with a valid
per-PC `.vmslicence`. Lookman AI reaches the VMS in exactly one way: `lookman-ai-v1` packaged as a replacement model
for the **`ai.summary`** add-on ("AI Descriptions and Activity Reports"), which the VMS runs through its own bundled
llama.cpp `llama-server` on a random loopback port.

| Part of this repo | VMS plugin? |
| :--- | :--- |
| Web chat (`npm start`, port 3000) and PyTorch server (port 8099) | No: standalone apps, the VMS never connects to them |
| ComfyUI nodes | No: separate studio |
| `lookman-ai-v1` LoRA, via `ai_engine/vms_addon/` | Yes: as an `ai.summary` model pack |

Build the pack (merge LoRA → GGUF f16 → Q4_K_M → staged `AiSummaryPack` with a BOM-free `summary-pack.json`):
```powershell
powershell -ExecutionPolicy Bypass -File ai_engine\vms_addon\build_vms_pack.ps1
```
The staged folder is not trusted by the VMS until it is wrapped in a signed `ai.summary` `.vmsaddon` with the vendor
tool (`Vms.AddOnTool` in the VMS repository). Compare it with the stock model before shipping it:
`ai_engine\vms_addon\compare_vms_descriptions.py`. Read `ai_engine/vms_addon/MODEL_CARD.md` first: on the current
evaluation `lookman-ai-v1` is **not yet better than stock Qwen3-VL-2B** for VMS descriptions (it guesses gender and
gets storage arithmetic wrong), so it needs image → description training before it is sold as an upgrade.

---

## 🛡️ License
Proprietary to **Lookman Security Technologies**. Base foundation model (`Qwen/Qwen3-VL-2B-Instruct`) licensed under **Apache 2.0**.
