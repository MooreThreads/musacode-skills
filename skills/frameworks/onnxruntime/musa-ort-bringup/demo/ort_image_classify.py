#!/usr/bin/env python3
"""Generic T7 ONNX Runtime MUSA verification script for pre-existing ONNX image classification models."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time
import urllib.request

import numpy as np
from PIL import Image


def setup_mirror_env() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def download_hf_file(repo_id: str, rel_path: str, dst: pathlib.Path) -> pathlib.Path:
    if dst.is_file() and dst.stat().st_size > 100:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    ep = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    url = f"{ep}/{repo_id}/resolve/main/{rel_path}"
    p = subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "120", "-o", str(dst), url], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Failed to download {url}: rc={p.returncode} {p.stderr[:300]}")
    return dst


def resolve_image(image_arg: str | None, assets_dir: str | None, cache_dir: pathlib.Path) -> pathlib.Path:
    for c in [
        pathlib.Path(image_arg) if image_arg else None,
        (pathlib.Path(assets_dir) / "cats_coco.jpg") if assets_dir else None,
        (pathlib.Path(assets_dir) / "cats.png") if assets_dir else None,
        pathlib.Path("./assets/cats.png"),
        pathlib.Path("./assets/cats_coco.jpg"),
        cache_dir / "cats.png",
    ]:
        if c and c.is_file() and c.stat().st_size > 1000:
            return c
    dst = cache_dir / "cats.png"
    url = "https://hf-mirror.com/datasets/huggingface/documentation-images/resolve/main/cats.png"
    p = subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "60", "-o", str(dst), url], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Failed to download cat fixture {url}: rc={p.returncode} {p.stderr[:200]}")
    return dst


def preprocess_imagenet(img_path: pathlib.Path) -> np.ndarray:
    img = Image.open(img_path).convert("RGB")
    # Standard Resize(256) + CenterCrop(224) + ImageNet norm
    w, h = img.size
    scale = 256.0 / min(w, h)
    img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.BILINEAR)
    nw, nh = img.size
    left, top = (nw - 224) // 2, (nh - 224) // 2
    img = img.crop((left, top, left + 224, top + 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Xenova/resnet-50")
    ap.add_argument("--onnx-rel", default="onnx/model.onnx")
    ap.add_argument("--image", default=None)
    ap.add_argument("--assets-dir", default=None)
    ap.add_argument("--cache-dir", default="/tmp/mc_ort_demo")
    args = ap.parse_args()

    setup_mirror_env()
    import onnxruntime as ort

    assert "+musa." in ort.__version__, f"Expected +musa. ORT build, got {ort.__version__}"
    cache_dir = pathlib.Path(args.cache_dir) / args.model.replace("/", "__")
    cache_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = download_hf_file(args.model, args.onnx_rel, cache_dir / args.onnx_rel)
    cfg_path = download_hf_file(args.model, "config.json", cache_dir / "config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in (cfg.get("id2label") or {}).items()}

    img_path = resolve_image(args.image, args.assets_dir, cache_dir)
    x_np = preprocess_imagenet(img_path)
    npy_path = cache_dir / "input.npy"
    np.save(npy_path, x_np)
    x_shared = np.load(npy_path)

    sess_cpu = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess_cpu.get_inputs()[0].name
    y_cpu = sess_cpu.run(None, {in_name: x_shared})[0]

    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = str(cache_dir / "ort_musa_prof")
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    sess_musa = ort.InferenceSession(str(onnx_path), sess_options=so, providers=[("MUSAExecutionProvider", {"device_id": 0})])
    assert sess_musa.get_providers()[0] == "MUSAExecutionProvider", sess_musa.get_providers()

    tw0 = time.time()
    y_musa = sess_musa.run(None, {in_name: x_shared})[0]
    warmup_ms = round((time.time() - tw0) * 1000.0, 3)

    gmi_live = [ln for ln in subprocess.run(["mthreads-gmi"], capture_output=True, text=True).stdout.splitlines() if "MiB" in ln or "python" in ln][:8]
    lats = []
    for _ in range(10):
        ts = time.time()
        y_musa = sess_musa.run(None, {in_name: x_shared})[0]
        lats.append((time.time() - ts) * 1000.0)
    lats.sort()
    prof_path = sess_musa.end_profiling()
    prof_events = json.load(open(prof_path)) if os.path.exists(prof_path) else []
    musa_events = [e.get("name") for e in prof_events if "musa" in json.dumps(e).lower()][:8]

    assert not (np.isnan(y_musa).any() or np.isinf(y_musa).any())
    a, b = y_cpu.flatten(), y_musa.flatten()
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    max_abs = float(np.max(np.abs(a - b)))
    assert cos >= 0.999, f"cosine too low: {cos}"

    exps = np.exp(y_musa[0] - np.max(y_musa[0]))
    probs = exps / np.sum(exps)
    top5_idx = np.argsort(probs)[::-1][:5].tolist()
    top5 = [{"index": i, "label": id2label.get(i, f"class_{i}"), "prob": round(float(probs[i]), 5)} for i in top5_idx]

    out = {
        "model": args.model,
        "ort_version": ort.__version__,
        "ort_file": ort.__file__,
        "sess_providers": sess_musa.get_providers(),
        "musa_kernel_events": musa_events,
        "parity": {"cosine": cos, "max_abs_diff": max_abs, "nan_or_inf": False},
        "top5": top5,
        "timing_ms": {"warmup": warmup_ms, "p50": round(lats[len(lats) // 2], 3), "p95": round(lats[int(len(lats) * 0.95)], 3)},
        "gmi_live": gmi_live,
    }
    print("DEMO_JSON:" + json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
