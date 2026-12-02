"""
Lookman AI - Local PyTorch GPU Inference Server (OpenAI-Compatible + Vision)
Serves your custom fine-tuned Lookman-AI-v1 PyTorch LoRA model (on Qwen3-VL)
with both text chat and real multimodal CCTV image analysis on NVIDIA CUDA,
with automatic VRAM budgeting so it coexists smoothly with ComfyUI and other GPU apps.
"""

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import base64
import faulthandler
import io
import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from peft import PeftModel
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModelForImageTextToText, AutoProcessor, TextIteratorStreamer

faulthandler.enable()

BASE_DIR = Path(__file__).resolve().parent
BASE_MODEL_ID = os.environ.get("LOOKMAN_BASE_MODEL", "Qwen/Qwen3-VL-2B-Instruct")
ADAPTER_DIR = Path(
    os.environ.get("LOOKMAN_ADAPTER_DIR", str(BASE_DIR / "trained_models" / "lookman-ai-v1"))
)
HOST = os.environ.get("LOOKMAN_AI_PY_HOST", "127.0.0.1")
PORT = int(os.environ.get("LOOKMAN_AI_PY_PORT", "8099"))

SYSTEM_PROMPT = (
    "You are Lookman AI, an intelligent conversational and multimodal AI assistant engineered by "
    "Lookman Security Technologies. Answer the user's exact question directly, clearly, and helpfully. "
    "You have deep expertise in CCTV surveillance engineering, EN 62676-4 DORI calculations, "
    "storage/RAID sizing, RTSP/ONVIF protocols, computer vision (YOLO/OpenCV), and software engineering, "
    "as well as general reasoning. "
    "Known Lookman hardware models: CO-H-2BFDML(V) (2MP Full-Color Bullet), CO-H-2DFDML(V) (2MP Full-Color Turret), "
    "SHD-VD201LCM, SIP-VB401ADA (4MP IP Bullet), SIP-VD401FDMA (4MP IP Dome), SIP-VPS2032AI & SIP-VPS8032AI (AI PTZ), "
    "SNVR-V0232AI, SNVR-V0432AI (32CH AI NVR), SXVR-V1615L (16CH XVR). "
    "Lookman uses B2B/dealer quote-based pricing (exact unit prices are not published in the public catalog; "
    "never invent fake prices or fake model names—tell the user exact Lookman models are quote-based via Lookman Sales +91-44-4798-2947, "
    "or only share clearly labeled industry budget estimates if they ask for rough estimates). "
    "Never fabricate visual detections unless an image is actually attached."
)

model_state: dict[str, Any] = {
    "model": None,
    "processor": None,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "adapter_loaded": False,
    "base_model": BASE_MODEL_ID,
    "placement": "unloaded",
    "lock": threading.Lock(),
}


def load_lookman_model():
    if model_state["model"] is not None:
        return

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32

    processor_src = (
        str(ADAPTER_DIR) if (ADAPTER_DIR / "tokenizer_config.json").exists() else BASE_MODEL_ID
    )
    processor = AutoProcessor.from_pretrained(processor_src)

    load_kwargs: dict[str, Any] = {"dtype": dtype}
    if use_cuda:
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        free_gb = free_bytes / (1024 ** 3)
        total_gb = total_bytes / (1024 ** 3)
        print(
            f"[Lookman AI PyTorch] GPU {model_state['gpu_name']}: "
            f"{free_gb:.2f} GB free / {total_gb:.2f} GB total"
        )
        if free_gb >= 6.0:
            load_kwargs["device_map"] = "cuda:0"
            model_state["placement"] = "cuda:0"
        elif free_gb >= 1.8:
            gpu_budget_mib = max(1200, int((free_gb - 0.7) * 1024))
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = {0: f"{gpu_budget_mib}MiB", "cpu": "32GiB"}
            model_state["placement"] = f"hybrid_gpu({gpu_budget_mib}MiB)+cpu"
        else:
            load_kwargs["device_map"] = "cpu"
            load_kwargs["dtype"] = torch.float32
            model_state["placement"] = "cpu_fallback"
            model_state["device"] = "cpu"
    else:
        model_state["placement"] = "cpu"

    print(
        f"[Lookman AI PyTorch] Loading {BASE_MODEL_ID} ({model_state['placement']})..."
    )
    base_model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL_ID, **load_kwargs)

    if (ADAPTER_DIR / "adapter_config.json").exists():
        print(f"[Lookman AI PyTorch] Attaching LoRA adapter: {ADAPTER_DIR}")
        model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
        model_state["adapter_loaded"] = True
    else:
        model = base_model
        model_state["adapter_loaded"] = False

    model.eval()
    model_state["model"] = model
    model_state["processor"] = processor
    print(f"[Lookman AI PyTorch] Model ready ({model_state['placement']})!")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_lookman_model()
    yield


app = FastAPI(
    title="Lookman AI PyTorch GPU Inference Server",
    version="1.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def decode_base64_image(image_b64: str) -> Image.Image:
    if "," in image_b64 and image_b64.startswith("data:"):
        image_b64 = image_b64.split(",", 1)[1]
    raw = base64.b64decode(image_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.thumbnail((1024, 1024))
    return img


def get_input_device():
    model = model_state["model"]
    if hasattr(model, "device") and model.device.type != "meta":
        return model.device
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def prepare_inputs(messages: List[dict], image_b64: Optional[str] = None):
    processor = model_state["processor"]
    chat = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
    pil_images = []

    # Keep recent turns bounded so context never overflows memory
    trimmed_messages = messages[-12:]
    for idx, msg in enumerate(trimmed_messages):
        role = "assistant" if msg.get("role") == "assistant" else "user"
        text = str(msg.get("content") or "")
        is_last = idx == len(trimmed_messages) - 1

        content_parts = []
        if is_last and role == "user" and image_b64:
            pil_img = decode_base64_image(image_b64)
            pil_images.append(pil_img)
            content_parts.append({"type": "image", "image": pil_img})
        content_parts.append({"type": "text", "text": text})
        chat.append({"role": role, "content": content_parts})

    prompt_text = processor.apply_chat_template(
        chat,
        tokenize=False,
        add_generation_prompt=True,
    )

    if pil_images:
        inputs = processor(text=[prompt_text], images=pil_images, padding=True, return_tensors="pt")
    else:
        inputs = processor(text=[prompt_text], padding=True, return_tensors="pt")

    target_device = get_input_device()
    return inputs.to(target_device)


class ChatRequest(BaseModel):
    model: Optional[str] = "lookman-1.0-ultra"
    messages: List[dict]
    imageBase64: Optional[str] = None
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.3
    stream: Optional[bool] = False


@app.get("/health")
def health():
    return {
        "status": "ONLINE",
        "engine": "Lookman AI Custom PyTorch Engine",
        "base_model": model_state["base_model"],
        "custom_lora_loaded": model_state["adapter_loaded"],
        "adapter_path": str(ADAPTER_DIR),
        "device": model_state["device"],
        "placement": model_state["placement"],
        "gpu": model_state["gpu_name"],
        "cuda_available": torch.cuda.is_available(),
    }


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "lookman-ai-v1",
                "object": "model",
                "owned_by": "lookman-security-technologies",
                "base_model": BASE_MODEL_ID,
                "custom_lora": model_state["adapter_loaded"],
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages array is required")

    if req.stream:
        return stream_response_sse(req, openai_format=True)

    with model_state["lock"]:
        inputs = prepare_inputs(req.messages, req.imageBase64)
        gen_kwargs = {
            "max_new_tokens": min(req.max_tokens or 512, 1024),
            "do_sample": (req.temperature or 0.3) > 0.05,
        }
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = req.temperature or 0.3
            gen_kwargs["top_p"] = 0.9

        with torch.inference_mode():
            output_ids = model_state["model"].generate(**inputs, **gen_kwargs)

        generated = output_ids[:, inputs.input_ids.shape[1]:]
        text = model_state["processor"].batch_decode(generated, skip_special_tokens=True)[0].strip()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    provider = (
        f"Lookman-AI-v1 PyTorch LoRA ({model_state['gpu_name']})"
        if model_state["adapter_loaded"]
        else f"{BASE_MODEL_ID} PyTorch ({model_state['gpu_name']})"
    )

    return {
        "id": f"chatcmpl-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model or "lookman-ai-v1",
        "provider": provider,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }


@app.post("/api/chat/stream")
def stream_chat(req: ChatRequest):
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages array is required")
    return stream_response_sse(req, openai_format=False)


def stream_response_sse(req: ChatRequest, openai_format: bool):
    provider = (
        f"Lookman-AI-v1 PyTorch LoRA ({model_state['gpu_name']})"
        if model_state["adapter_loaded"]
        else f"{BASE_MODEL_ID} PyTorch ({model_state['gpu_name']})"
    )

    def event_generator():
        with model_state["lock"]:
            inputs = prepare_inputs(req.messages, req.imageBase64)
            streamer = TextIteratorStreamer(
                model_state["processor"].tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
            )
            gen_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=min(req.max_tokens or 512, 1024),
                do_sample=(req.temperature or 0.3) > 0.05,
            )
            if gen_kwargs["do_sample"]:
                gen_kwargs["temperature"] = req.temperature or 0.3
                gen_kwargs["top_p"] = 0.9

            gen_error_holder = []

            def run_generate():
                try:
                    with torch.inference_mode():
                        model_state["model"].generate(**gen_kwargs)
                except Exception as gen_err:
                    print(f"[Lookman AI PyTorch] Stream generation error: {gen_err}")
                    gen_error_holder.append(str(gen_err))
                    try:
                        streamer.end()
                    except Exception:
                        pass

            thread = threading.Thread(target=run_generate, daemon=True)
            thread.start()

            for token_text in streamer:
                if not token_text:
                    continue
                if openai_format:
                    payload = {
                        "id": f"chatcmpl-{int(time.time() * 1000)}",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": req.model or "lookman-ai-v1",
                        "choices": [
                            {"index": 0, "delta": {"content": token_text}, "finish_reason": None}
                        ],
                    }
                else:
                    payload = {"chunk": token_text, "provider": provider, "done": False}
                yield f"data: {json.dumps(payload)}\n\n"

            thread.join()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if gen_error_holder:
                err_payload = (
                    {"error": gen_error_holder[0]}
                    if openai_format
                    else {"error": gen_error_holder[0], "done": True}
                )
                yield f"data: {json.dumps(err_payload)}\n\n"
                return

        if openai_format:
            yield "data: [DONE]\n\n"
        else:
            yield f"data: {json.dumps({'done': True, 'provider': provider})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
