"""Merge the lookman-ai-v1 LoRA adapter into Qwen3-VL-2B-Instruct and save a standalone HF model.

The merged model is the input for llama.cpp's convert_hf_to_gguf.py (see build_vms_pack.ps1).
The adapter only targets language-model layers, so the vision tower (and therefore the mmproj GGUF)
is identical to the base model's.

Usage:
  ai_engine\\.venv\\Scripts\\python.exe ai_engine\\vms_addon\\merge_lora.py --out D:\\ai-models\\lookman-ai-v1\\merged-hf
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

HERE = Path(__file__).resolve().parent
DEFAULT_ADAPTER = HERE.parent / "trained_models" / "lookman-ai-v1"
BASE = "Qwen/Qwen3-VL-2B-Instruct"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("base_model_name_or_path") != BASE:
        print(f"Adapter base is {cfg.get('base_model_name_or_path')!r}, expected {BASE!r}", file=sys.stderr)
        return 2

    # The vision tower must be untouched, otherwise the base mmproj cannot be reused.
    with safe_open(str(args.adapter / "adapter_model.safetensors"), "pt") as f:
        keys = list(f.keys())
    visual = [k for k in keys if ".visual." in k]
    if visual:
        print(f"Adapter changes {len(visual)} vision tensors; a new mmproj would be needed.", file=sys.stderr)
        return 3
    print(f"Adapter: {len(keys)} tensors, language model only, r={cfg['r']} alpha={cfg['lora_alpha']}")

    base = Qwen3VLForConditionalGeneration.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cpu")
    ref = {n: p.detach().clone() for n, p in base.named_parameters() if n.endswith("layers.0.self_attn.q_proj.weight")}

    model = PeftModel.from_pretrained(base, str(args.adapter))
    merged = model.merge_and_unload()

    # Prove the merge changed the weights (a zero LoRA B would silently produce the base model).
    for n, before in ref.items():
        after = dict(merged.named_parameters())[n].detach()
        rel = ((after.float() - before.float()).norm() / before.float().norm()).item()
        print(f"Relative weight change {n}: {rel:.6f}")
        if rel == 0.0:
            print("Merged weights equal the base weights; the adapter had no effect.", file=sys.stderr)
            return 4

    args.out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.out), safe_serialization=True, max_shard_size="5GB")
    # Base processor/tokenizer: the VMS sends the stock Qwen chat format through llama-server.
    AutoProcessor.from_pretrained(BASE).save_pretrained(str(args.out))

    adapter_tpl = (args.adapter / "chat_template.jinja").read_text(encoding="utf-8")
    out_tpl = args.out / "chat_template.jinja"
    if out_tpl.exists() and out_tpl.read_text(encoding="utf-8") != adapter_tpl:
        print("NOTE: the adapter's chat template differs from the base template; the base template is used.")

    record = {
        "base_model": BASE,
        "adapter_dir": str(args.adapter),
        "adapter_sha256": sha256(args.adapter / "adapter_model.safetensors"),
        "lora_r": cfg["r"],
        "lora_alpha": cfg["lora_alpha"],
        "target_modules": sorted(cfg["target_modules"]),
        "torch": torch.__version__,
    }
    (args.out / "lookman_merge.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Merged model written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
