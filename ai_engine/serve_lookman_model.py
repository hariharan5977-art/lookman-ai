"""
Lookman AI - Local PyTorch GPU Inference Server (OpenAI-Compatible + Vision)
Serves your custom fine-tuned Lookman-AI-v1 PyTorch LoRA model (on Qwen3-VL)
with both text chat and real multimodal CCTV image analysis on NVIDIA CUDA.
"""

import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import base64
import io
import json
import threading
import time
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


BASE_DIR = Path(__file__).resolve().parent
BASE_MODEL_ID = os.environ.get("LOOKMAN_BASE_MODEL", "Qwen/Qwen3-VL-2B-Instruct")
ADAPTER_DIR = Path(os.environ.get("LOOKMAN_ADAPTER_DIR", str(BASE_DIR / "trained_models" / "lookman-ai-v1")))
HOST = os.environ.get("LOOKMAN_AI_PY_HOST", "127.0.0.1")
PORT = int(os.environ.get("LOOKMAN_AI_PY_PORT", "8000"))

SYSTEM_PROMPT = (
    "You are Lookman AI, a sovereign multimodal AI foundation model engineered by "
    "Lookman Security Technologies specializing in CCTV surveillance engineering, "
    "EN 62676-4 DORI calculations, storage/RAID sizing, RTSP/ONVIF protocols, "
    "computer vision (YOLO/OpenCV), and multimodal CCTV visual threat inspection. "
    "Be accurate, concise, technical, and never fabricate visual detections unless an image is provided."
)

app = FastAPI(title="Lookman AI PyTorch GPU Inference Server", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_state: dict[str, Any] = {
    "model": None,
    "processor": None,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "adapter_loaded": False,
    "base_model": BASE_MODEL_ID,
    "lock": threading.Lock(),
}


def load_lookman_model():
    if model_state["model"] is not None:
        return

    print(f"[Lookman AI PyTorch] Loading base model: {BASE_MODEL_ID} on {model_state['gpu_name']}...")
    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32

    processor_src = str(ADAPTER_DIR) if (ADAPTER_DIR / "tokenizer_config.json").exists() else BASE_MODEL_ID
    processor = AutoProcessor.from_pretrained(processor_src)

    base_model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        dtype=dtype,
        device_map="cuda:0" if use_cuda else None,
    )

    if (ADAPTER_DIR / "adapter_config.json").exists():
        print(f"[Lookman AI PyTorch] Loading custom trained LoRA adapter: {ADAPTER_DIR}")
        model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
        model_state["adapter_loaded"] = True
    else:
        print("[Lookman AI PyTorch] No LoRA adapter found yet; running base Hugging Face model.")
        model = base_model
        model_state["adapter_loaded"] = False

    model.eval()
    model_state["model"] = model
    model_state["processor"] = processor
    print("[Lookman AI PyTorch] Model ready on GPU!")


def decode_base64_image(image_b64: str) -> Image.Image:
    if "," in image_b64 and image_b64.startswith("data:"):
        image_b64 = image_b64.split(",", 1)[1]
    raw = base64.b64decode(image_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.thumbnail((1024, 1024))
    return img


def prepare_inputs(messages: List[dict], image_b64: Optional[str] = None):
    processor = model_state["processor"]
    chat = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
    pil_images = []

    for idx, msg in enumerate(messages):
        role = "assistant" if msg.get("role") == "assistant" else "user"
        text = msg.get("content") or ""
        is_last = idx == len(messages) - 1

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

    if torch.cuda.is_available():
        inputs = inputs.to("cuda:0")
    return inputs


class ChatRequest(BaseModel):
    model: Optional[str] = "lookman-1.0-ultra"
    messages: List[dict]
    imageBase64: Optional[str] = None
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.3
    stream: Optional[bool] = False


@app.on_event("startup")
def startup_event():
    load_lookman_model()


@app.get("/health")
def health():
    return {
        "status": "ONLINE",
        "engine": "Lookman AI Custom PyTorch Engine",
        "base_model": model_state["base_model"],
        "custom_lora_loaded": model_state["adapter_loaded"],
        "adapter_path": str(ADAPTER_DIR),
        "device": model_state["device"],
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

            thread = threading.Thread(
                target=lambda: torch.inference_mode()(model_state["model"].generate)(**gen_kwargs),
                daemon=True,
            )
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
                        "choices": [{"index": 0, "delta": {"content": token_text}, "finish_reason": None}],
                    }
                else:
                    payload = {"chunk": token_text, "provider": provider, "done": False}
                yield f"data: {json.dumps(payload)}\n\n"

            thread.join()

        if openai_format:
            yield "data: [DONE]\n\n"
        else:
            yield f"data: {json.dumps({'done': True, 'provider': provider})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
