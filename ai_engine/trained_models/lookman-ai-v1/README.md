---
base_model: Qwen/Qwen3-VL-2B-Instruct
license: apache-2.0
library_name: peft
tags:
  - lookman-ai
  - cctv
  - physical-security
  - vision-language-model
  - pytorch
  - comfyui
  - lora
---

# Lookman AI v1 (`lookman-ai-v1`)

Custom open-source multimodal AI model fine-tuned in **PyTorch** using **LoRA (PEFT)** on top of `Qwen/Qwen3-VL-2B-Instruct` for **Lookman Security Technologies**.

## Capabilities
- Sovereign Lookman AI conversational identity & CCTV engineering expertise
- EN 62676-4 DORI lens distance calculations, storage/RAID sizing, PoE & RTSP/ONVIF diagnostics
- Multimodal CCTV snapshot threat inspection (Vision + Text)
- Native integration with **Lookman AI Web Chat** and **ComfyUI (`ComfyUI-LookmanAI` nodes)**

## Training Summary
- **Base Model**: `Qwen/Qwen3-VL-2B-Instruct` (Apache 2.0)
- **Device**: `NVIDIA GeForce RTX 5070`
- **Precision**: `bfloat16`
- **Samples**: `20`
- **Epochs**: `5`
- **Final Loss**: `1.4325`
- **Training Time**: `27.11s`
