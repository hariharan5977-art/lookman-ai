"""
ComfyUI-LookmanAI PyTorch Nodes
- LookmanAIModelLoader: Loads Hugging Face base VLM + fine-tuned Lookman-AI-v1 PyTorch LoRA on CUDA.
- LookmanAIVisionAnalyzer: Inspects any ComfyUI IMAGE tensor (CCTV snapshot/frame) using Lookman AI.
- LookmanAIChatNode: Runs CCTV engineering & security chat queries inside ComfyUI.
- LookmanAIAnnotateFrame: Overlays a Lookman AI tactical HUD & threat report banner onto a ComfyUI IMAGE.
"""

import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import textwrap
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor


DEFAULT_BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_ADAPTER_PATH = str(Path(__file__).resolve().parents[3] / "trained_models" / "lookman-ai-v1")

SYSTEM_PROMPT = (
    "You are Lookman AI, a sovereign multimodal CCTV & physical security AI engineered by "
    "Lookman Security Technologies. Describe only visually observable details accurately and concisely."
)

_MODEL_CACHE = {}


def _tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    """Convert a ComfyUI IMAGE tensor [B, H, W, C] float32 (0..1) into a PIL RGB Image."""
    img = image_tensor[0].detach().cpu().numpy()
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


def _pil_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    """Convert a PIL RGB Image back into a ComfyUI IMAGE tensor [1, H, W, C] float32 (0..1)."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _extract_threat_level(text: str) -> str:
    upper = text.upper()
    for level in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE"):
        if level in upper:
            return level
    return "OBSERVED"


class LookmanAIModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_model_id": ("STRING", {"default": DEFAULT_BASE_MODEL, "multiline": False}),
                "lora_adapter_path": ("STRING", {"default": DEFAULT_ADAPTER_PATH, "multiline": False}),
                "precision": (["bfloat16", "float16", "float32"], {"default": "bfloat16"}),
            }
        }

    RETURN_TYPES = ("LOOKMAN_AI_MODEL",)
    RETURN_NAMES = ("lookman_model",)
    FUNCTION = "load_model"
    CATEGORY = "Lookman AI (PyTorch)"

    def load_model(self, base_model_id: str, lora_adapter_path: str, precision: str):
        cache_key = (base_model_id, lora_adapter_path, precision)
        if cache_key in _MODEL_CACHE:
            return (_MODEL_CACHE[cache_key],)

        use_cuda = torch.cuda.is_available()
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        dtype = dtype_map.get(precision, torch.bfloat16) if use_cuda else torch.float32

        adapter_dir = Path(lora_adapter_path)
        processor_src = str(adapter_dir) if (adapter_dir / "tokenizer_config.json").exists() else base_model_id
        processor = AutoProcessor.from_pretrained(processor_src)

        model = AutoModelForImageTextToText.from_pretrained(
            base_model_id,
            dtype=dtype,
            device_map="cuda:0" if use_cuda else None,
        )

        adapter_loaded = False
        if (adapter_dir / "adapter_config.json").exists():
            model = PeftModel.from_pretrained(model, str(adapter_dir))
            adapter_loaded = True

        model.eval()
        bundle = {
            "model": model,
            "processor": processor,
            "base_model_id": base_model_id,
            "adapter_loaded": adapter_loaded,
            "device": "cuda:0" if use_cuda else "cpu",
        }
        _MODEL_CACHE[cache_key] = bundle
        return (bundle,)


class LookmanAIVisionAnalyzer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lookman_model": ("LOOKMAN_AI_MODEL",),
                "image": ("IMAGE",),
                "prompt": (
                    "STRING",
                    {
                        "default": "Inspect this CCTV security frame. State the Threat Level (NONE/LOW/MEDIUM/HIGH/CRITICAL), list visible persons/vehicles/objects, note any security anomalies, and give a brief operator action.",
                        "multiline": True,
                    },
                ),
                "max_new_tokens": ("INT", {"default": 256, "min": 32, "max": 1024, "step": 16}),
                "temperature": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("analysis_report", "threat_level")
    FUNCTION = "analyze"
    CATEGORY = "Lookman AI (PyTorch)"

    def analyze(self, lookman_model, image, prompt: str, max_new_tokens: int, temperature: float):
        model = lookman_model["model"]
        processor = lookman_model["processor"]
        device = lookman_model["device"]

        pil_img = _tensor_to_pil(image)
        pil_img.thumbnail((1024, 1024))

        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat_text], images=[pil_img], padding=True, return_tensors="pt").to(device)

        gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0.05}
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)

        trimmed = out_ids[:, inputs.input_ids.shape[1]:]
        report = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        threat_level = _extract_threat_level(report)
        return (report, threat_level)


class LookmanAIChatNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lookman_model": ("LOOKMAN_AI_MODEL",),
                "prompt": (
                    "STRING",
                    {
                        "default": "Calculate EN 62676-4 DORI distances for a 4mm lens on a 1/2.8 inch 4MP camera.",
                        "multiline": True,
                    },
                ),
                "max_new_tokens": ("INT", {"default": 256, "min": 32, "max": 1024, "step": 16}),
                "temperature": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("response_text",)
    FUNCTION = "chat"
    CATEGORY = "Lookman AI (PyTorch)"

    def chat(self, lookman_model, prompt: str, max_new_tokens: int, temperature: float):
        model = lookman_model["model"]
        processor = lookman_model["processor"]
        device = lookman_model["device"]

        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]
        chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[chat_text], padding=True, return_tensors="pt").to(device)

        gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0.05}
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)

        trimmed = out_ids[:, inputs.input_ids.shape[1]:]
        reply = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        return (reply,)


class LookmanAIAnnotateFrame:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "analysis_report": ("STRING", {"forceInput": True}),
                "threat_level": ("STRING", {"default": "OBSERVED"}),
                "camera_label": ("STRING", {"default": "LOOKMAN AI | CAM-01"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("annotated_image",)
    FUNCTION = "annotate"
    CATEGORY = "Lookman AI (PyTorch)"

    def annotate(self, image, analysis_report: str, threat_level: str, camera_label: str):
        pil_img = _tensor_to_pil(image)
        w, h = pil_img.size

        badge_colors = {
            "CRITICAL": (220, 38, 38),
            "HIGH": (234, 88, 12),
            "MEDIUM": (217, 119, 6),
            "LOW": (16, 185, 129),
            "NONE": (0, 180, 216),
        }
        accent = badge_colors.get(threat_level.upper(), (0, 243, 255))

        summary_clean = " ".join(analysis_report.replace("**", "").split())
        wrapped = textwrap.wrap(summary_clean[:240], width=max(42, w // 10))[:4]
        banner_h = 34 + len(wrapped) * 18 + 14

        canvas = Image.new("RGB", (w, h + banner_h), (11, 15, 23))
        canvas.paste(pil_img, (0, 0))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()

        # Top HUD strip
        draw.rectangle([(0, 0), (w, 28)], fill=(7, 10, 16))
        draw.rectangle([(0, 27), (w, 29)], fill=accent)
        draw.text((10, 8), f"{camera_label}  |  THREAT: {threat_level.upper()}", fill=accent, font=font)

        # Bottom AI Analysis Footer
        draw.rectangle([(0, h), (w, h + 3)], fill=accent)
        draw.text((10, h + 10), "LOOKMAN AI (PyTorch LoRA v1) VISUAL REPORT:", fill=(0, 243, 255), font=font)
        y = h + 28
        for line in wrapped:
            draw.text((10, y), line, fill=(241, 245, 249), font=font)
            y += 18

        return (_pil_to_tensor(canvas),)


NODE_CLASS_MAPPINGS = {
    "LookmanAIModelLoader": LookmanAIModelLoader,
    "LookmanAIVisionAnalyzer": LookmanAIVisionAnalyzer,
    "LookmanAIChatNode": LookmanAIChatNode,
    "LookmanAIAnnotateFrame": LookmanAIAnnotateFrame,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LookmanAIModelLoader": "🛡️ Lookman AI Model Loader (PyTorch LoRA)",
    "LookmanAIVisionAnalyzer": "👁️ Lookman AI CCTV Vision Analyzer",
    "LookmanAIChatNode": "💬 Lookman AI Security Chat",
    "LookmanAIAnnotateFrame": "🎯 Lookman AI Annotate CCTV Frame",
}
