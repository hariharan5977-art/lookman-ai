"""
Lookman AI - PyTorch + Hugging Face LoRA Fine-Tuning Trainer
Downloads an Apache-2.0 open-source Vision-Language Model from Hugging Face
and fine-tunes a custom Lookman AI LoRA adapter natively on NVIDIA GPU (RTX 5070 / CUDA).
"""

import os
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup


DEFAULT_BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "dataset" / "lookman_cctv_dataset.jsonl"
DEFAULT_OUTPUT = BASE_DIR / "trained_models" / "lookman-ai-v1"


def load_jsonl_dataset(path: Path):
    samples = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def build_training_example(processor, messages, max_length: int = 768):
    """Tokenize a chat example and mask non-assistant tokens from the loss."""
    tokenizer = processor.tokenizer

    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )

    full_ids = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )["input_ids"]
    prompt_ids = tokenizer(
        prompt_text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )["input_ids"]

    input_ids = torch.tensor([full_ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()

    prompt_len = min(len(prompt_ids), labels.shape[1])
    labels[:, :prompt_len] = -100

    return input_ids, attention_mask, labels


def write_model_card(output_dir: Path, base_model: str, metrics: dict):
    card = f"""---
base_model: {base_model}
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

Custom open-source multimodal AI model fine-tuned in **PyTorch** using **LoRA (PEFT)** on top of `{base_model}` for **Lookman Security Technologies**.

## Capabilities
- Sovereign Lookman AI conversational identity & CCTV engineering expertise
- EN 62676-4 DORI lens distance calculations, storage/RAID sizing, PoE & RTSP/ONVIF diagnostics
- Multimodal CCTV snapshot threat inspection (Vision + Text)
- Native integration with **Lookman AI Web Chat** and **ComfyUI (`ComfyUI-LookmanAI` nodes)**

## Training Summary
- **Base Model**: `{base_model}` (Apache 2.0)
- **Device**: `{metrics.get("gpu_name", "CUDA")}`
- **Precision**: `bfloat16`
- **Samples**: `{metrics.get("num_samples")}`
- **Epochs**: `{metrics.get("epochs")}`
- **Final Loss**: `{metrics.get("final_loss")}`
- **Training Time**: `{metrics.get("duration_sec")}s`
"""
    (output_dir / "README.md").write_text(card, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Lookman AI LoRA model in PyTorch")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=768)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for fast bfloat16 training.")

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print("=" * 64)
    print("LOOKMAN AI - PYTORCH LoRA FINE-TUNING ENGINE")
    print("=" * 64)
    print(f"Base Model  : {args.base_model}")
    print(f"GPU Device  : {gpu_name} ({total_vram_gb:.2f} GB VRAM)")
    print(f"Dataset     : {args.dataset}")
    print(f"Output Dir  : {args.output_dir}")
    print("=" * 64)

    samples = load_jsonl_dataset(args.dataset)
    print(f"[1/5] Loaded {len(samples)} Lookman CCTV training samples.")

    print(f"[2/5] Loading processor & base weights from Hugging Face: {args.base_model} ...")
    processor = AutoProcessor.from_pretrained(args.base_model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    print("[3/5] Attaching PyTorch LoRA adapter modules...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Pre-tokenize dataset
    encoded = [build_training_example(processor, s["messages"], args.max_length) for s in samples]

    total_updates = max(1, math.ceil(len(encoded) / args.grad_accum) * args.epochs)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_updates // 10),
        num_training_steps=total_updates,
    )

    print(f"[4/5] Training for {args.epochs} epochs ({total_updates} optimizer steps) in bfloat16...")
    model.train()
    start_time = time.time()
    loss_history = []
    optimizer.zero_grad()

    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        for step, (input_ids, attention_mask, labels) in enumerate(encoded, start=1):
            input_ids = input_ids.to("cuda:0")
            attention_mask = attention_mask.to("cuda:0")
            labels = labels.to("cuda:0")

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / args.grad_accum
            loss.backward()
            epoch_loss += outputs.loss.item()

            if step % args.grad_accum == 0 or step == len(encoded):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_loss = epoch_loss / len(encoded)
        loss_history.append(round(avg_loss, 4))
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"  Epoch {epoch}/{args.epochs} | avg_loss={avg_loss:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | peak_vram={peak_gb:.2f} GB")

    duration = round(time.time() - start_time, 2)

    print(f"[5/5] Saving trained Lookman AI weights to {args.output_dir} ...")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)

    metrics = {
        "model_name": "lookman-ai-v1",
        "base_model": args.base_model,
        "gpu_name": gpu_name,
        "precision": "bfloat16",
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "num_samples": len(samples),
        "epochs": args.epochs,
        "loss_history": loss_history,
        "final_loss": loss_history[-1],
        "duration_sec": duration,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
    }
    (args.output_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_model_card(args.output_dir, args.base_model, metrics)

    # Quick post-training verification generation
    print("\n[VERIFY] Running live GPU inference check on newly trained Lookman-AI-v1...")
    model.eval()
    model.config.use_cache = True
    test_messages = [
        {
            "role": "system",
            "content": "You are Lookman AI, a sovereign multimodal AI foundation model built by Lookman Security Technologies specializing in CCTV engineering, video analytics, computer vision, and physical security.",
        },
        {"role": "user", "content": "Who are you and who created you?"},
    ]
    text = processor.apply_chat_template(test_messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    reply = processor.batch_decode(gen[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    print(f"[LOOKMAN-AI-V1 RESPONSE]: {reply}\n")
    print("Training complete! Model saved successfully.")


if __name__ == "__main__":
    main()
