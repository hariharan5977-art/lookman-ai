"""Compare two GGUF models in the exact configuration COLORON VMS uses for AI event descriptions.

Starts the VMS's llama-server build (llama.cpp b12977, Vulkan) with the shared Qwen3-VL-2B mmproj, sends the
VMS system prompt + event prompt (copied verbatim from VlmSummaryService.cs) for every frame, and records the
answers and timings. A short text-only probe shows whether the fine-tune's own knowledge is present.

Usage:
  python compare_vms_descriptions.py --frames D:\\ai-models\\qwen3vl\\frames --out D:\\ai-models\\lookman-ai-v1\\eval
      --model base=D:\\...\\Qwen3VL-2B-Instruct-Q4_K_M.gguf --model lookman=D:\\...\\LookmanAI-v1-Qwen3VL-2B-Q4_K_M.gguf
"""
import argparse
import base64
import json
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Verbatim from frontend/Vms.Desktop/Services/Analytics/VlmSummaryService.cs (2026-12-09).
VMS_SYSTEM = (
    "You describe CCTV security-camera snapshots for a video management system. "
    "Be strictly factual: mention only what is clearly visible. Never guess identity, age, "
    "ethnicity, intent or number-plate text. If something is unclear, say so. "
    "Reply with one or two short sentences, no preamble."
)
VMS_PROMPT = (
    "Look only inside the red box. If it clearly contains a person, vehicle or animal, describe it in one short sentence: "
    "what it is, its colours or clothing, and whether it is standing, walking, riding, sitting, lying on the ground, parked or stopped. "
    "If the red box shows only road, pavement, wall or background, output exactly: Unclear."
)
SAMPLING = {"max_tokens": 60, "temperature": 0.1, "top_p": 0.8, "top_k": 20, "seed": 42, "stream": False}

# Text probes: one from the training set's domain, one identity question.
LOOKMAN_SYSTEM = ("You are Lookman AI, a sovereign multimodal AI foundation model built by Lookman Security Technologies "
                  "specializing in CCTV engineering, video analytics, computer vision, and physical security.")
TEXT_PROBES = [
    (LOOKMAN_SYSTEM, "Who are you and who created you?"),
    (LOOKMAN_SYSTEM, "How much storage do 16 cameras at 4 Mbps need for 30 days of continuous recording?"),
]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port: int, key: str, body: dict, timeout: float = 120) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run_model(name: str, model: Path, args, frames: list[Path]) -> dict:
    port, key = free_port(), secrets.token_hex(16)
    keyfile = args.out / f"{name}.key"
    keyfile.write_text(key, encoding="ascii")
    log = args.out / f"{name}_server.log"
    cmd = [str(args.server), "-m", str(model), "--mmproj", str(args.mmproj), "--host", "127.0.0.1", "--port", str(port),
           "--api-key-file", str(keyfile), "--offline", "--no-ui", "--no-slots", "-c", "2048", "-np", "1",
           "--cache-ram", "0", "--no-cache-prompt", "-ngl", "all", "-t", "8", "--log-file", str(log)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    try:
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {proc.returncode}; see {log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            if time.time() - t0 > 120:
                raise RuntimeError("llama-server did not become ready in 120 s")
            time.sleep(0.5)
        load_s = time.time() - t0

        results = {"model": str(model), "load_s": round(load_s, 2), "frames": [], "text": []}
        for f in frames:
            img = base64.b64encode(f.read_bytes()).decode()
            body = {"model": "qwen3-vl-2b", "messages": [
                {"role": "system", "content": VMS_SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}},
                    {"type": "text", "text": VMS_PROMPT}]}], **SAMPLING}
            t = time.time()
            r = post(port, key, body)
            results["frames"].append({"frame": f.name, "text": r["choices"][0]["message"]["content"].strip(),
                                      "seconds": round(time.time() - t, 2)})
        for sys_p, user_p in TEXT_PROBES:
            body = {"messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                    **{**SAMPLING, "max_tokens": 160}}
            r = post(port, key, body)
            results["text"].append({"prompt": user_p, "text": r["choices"][0]["message"]["content"].strip()})
        return results
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        keyfile.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--server", type=Path, default=Path(r"D:\ai-models\qwen3vl\runtime-min\vulkan\llama-server.exe"))
    ap.add_argument("--mmproj", type=Path, default=Path(r"D:\ai-models\qwen3vl\models\mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"))
    ap.add_argument("--model", action="append", required=True, help="name=path.gguf (repeatable)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frames = sorted(args.frames.glob("*.jpg"))
    all_results = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        print(f"Running {name} on {len(frames)} frames...", flush=True)
        all_results[name] = run_model(name, Path(path), args, frames)
    (args.out / "comparison.json").write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    names = list(all_results)
    lines = ["# VMS event-description comparison", "",
             "Same llama-server (b12977 Vulkan), same mmproj, VMS system prompt and event prompt, seed 42.", "",
             "| Frame | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for i, f in enumerate(frames):
        cells = [all_results[n]["frames"][i]["text"].replace("|", "/").replace("\n", " ") +
                 f" ({all_results[n]['frames'][i]['seconds']} s)" for n in names]
        lines.append(f"| {f.name} | " + " | ".join(cells) + " |")
    lines += ["", "## Text probes", ""]
    for j, (_, p) in enumerate(TEXT_PROBES):
        lines.append(f"**{p}**\n")
        for n in names:
            lines.append(f"- *{n}*: " + all_results[n]["text"][j]["text"].replace("\n", " "))
        lines.append("")
    (args.out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
