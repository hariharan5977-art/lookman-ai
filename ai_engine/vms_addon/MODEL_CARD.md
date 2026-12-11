# Lookman AI v1 for COLORON VMS: model card and evaluation

## What it is
- Base: `Qwen/Qwen3-VL-2B-Instruct` (Apache-2.0).
- Fine-tune: PEFT LoRA r=16, alpha=32, language-model layers only (0 of 392 adapter tensors touch the vision tower).
- Training data: 20 text-only chat examples (`ai_engine/dataset/lookman_cctv_dataset.jsonl`): identity, CCTV sizing and
  diagnostics Q&A. 5 epochs, 27 s on an RTX 5070, final loss 1.43. No image examples.
- VMS build: merged into the base model, converted with llama.cpp `convert_hf_to_gguf.py` at commit 1579b025 (the VMS
  runtime's build b12977), quantised to Q4_K_M (1,050 MiB). Runs with the stock `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf`.

## Intended use in the VMS
The optional "AI Descriptions" feature: one or two factual sentences about the subject inside an alarm's red box,
shown to the operator as unverified. It is not used for detection, tracking, counting or any alarm decision.

## Evaluation (2026-12-09, RTX 5070, Vulkan, seed 42)
Run with `compare_vms_descriptions.py`. Results: `D:\ai-models\lookman-ai-v1\eval\comparison.md`. Same server, mmproj,
system prompt and event prompt as `VlmSummaryService.cs`, on 15 real camera frames (6 with a subject, 9 empty, blurred
or obstructed).

| Check | Stock Qwen3-VL-2B Q4_K_M | Lookman AI v1 Q4_K_M |
|---|---|---|
| Loads in the VMS runtime with the stock mmproj | yes | yes |
| Time per description | 0.12–0.25 s | 0.12–0.23 s |
| "Unclear" on the 9 frames without a subject | 9/9 | 9/9 |
| Subject correctly described (class, clothing/colour) | 6/6 | 6/6 |
| Motion claimed from a single frame | 1 ("moving forward") | 0 |
| Gender guessed | 0 | 2 ("A woman", "A man") |
| 16 cameras × 4 Mbps × 30 days storage | correct method, cut off at the token limit | **wrong: 57.6 GB** (correct ≈ 20.7 TB) |

## Assessment
Technically integrable as a drop-in replacement. On this evidence it is **not better** than the stock model for VMS
descriptions. It adds gender guesses that the VMS prompt is designed to avoid, and its CCTV arithmetic is wrong.
15 frames is a small test; none of the numbers above are statistically meaningful.

## Before selling it as a paid upgrade
1. Train on image → description pairs in the VMS prompt format (hundreds to thousands of authorised, reviewed frames,
   including night, rain, distant and empty boxes), with gender-neutral reference descriptions.
2. Drop or correct the arithmetic examples; sizing in the VMS is done by deterministic calculators, not the model.
3. Re-run `compare_vms_descriptions.py` on a held-out frame set much larger than 15. Release only if it matches or
   beats stock on accuracy and never guesses identity, gender, age, ethnicity or plate text.
