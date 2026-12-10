#!/usr/bin/env python3
"""Generic Probe-First & Mirror-First PyTorch VLM verification script (e.g. SmolVLM-500M-Instruct)."""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import json
import subprocess
import time
import urllib.request


def setup_mirror_env() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def curl_download(url: str, dst: pathlib.Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "60", "-o", str(dst), url], capture_output=True)
    return p.returncode == 0 and dst.is_file() and dst.stat().st_size > 1000


def install_bucketize_bf16_shim(torch) -> bool:
    orig_bucketize = torch.bucketize
    patched = [False]

    def _safe_bucketize(input_t, boundaries, *args, **kwargs):
        if input_t.dtype == torch.bfloat16 or boundaries.dtype == torch.bfloat16:
            patched[0] = True
            return orig_bucketize(input_t.float(), boundaries.float(), *args, **kwargs)
        return orig_bucketize(input_t, boundaries, *args, **kwargs)

    torch.bucketize = _safe_bucketize
    return True


def resolve_pair(cat_arg: str | None, room_arg: str | None, assets_dir: str | None, cache_dir: pathlib.Path):
    def pick(explicit, names, urls):
        cands = []
        if explicit:
            cands.append(pathlib.Path(explicit))
        if assets_dir:
            for nm in names:
                cands.append(pathlib.Path(assets_dir) / nm)
        for nm in names:
            cands.extend([pathlib.Path("./assets") / nm, cache_dir / nm])
        for c in cands:
            if c.is_file() and c.stat().st_size > 1000:
                return c
        dst = cache_dir / names[0]
        for u in urls:
            if curl_download(u, dst):
                return dst
        raise RuntimeError(f"Could not resolve sample image {names[0]} via HTTPS hf-mirror")

    cat = pick(cat_arg, ["cats.png", "cats_coco.jpg"], [
        "https://hf-mirror.com/datasets/huggingface/documentation-images/resolve/main/cats.png",
        "https://hf-mirror.com/datasets/huggingface/documentation-images/resolve/main/coco_sample.png",
    ])
    contrast = pick(room_arg, ["car.jpg", "room_coco.jpg"], [
        "https://hf-mirror.com/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg",
    ])
    return cat, contrast


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolVLM-500M-Instruct")
    ap.add_argument("--local-dir", default=None)
    ap.add_argument("--cat-image", default=None)
    ap.add_argument("--room-image", default=None)
    ap.add_argument("--assets-dir", default=None)
    ap.add_argument("--cache-dir", default="/tmp/mc_demo_cache")
    args = ap.parse_args()

    setup_mirror_env()
    import torch
    import torch_musa  # noqa: F401
    from PIL import Image
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM

    install_bucketize_bf16_shim(torch)
    device = torch.device("musa:0")
    cache_dir = pathlib.Path(args.cache_dir)
    cat_p, room_p = resolve_pair(args.cat_image, args.room_image, args.assets_dir, cache_dir)

    src = args.local_dir if (args.local_dir and pathlib.Path(args.local_dir).is_dir()) else args.model
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(src)
    model = AutoVLM.from_pretrained(src, torch_dtype=torch.bfloat16).to(device).eval()
    load_s = round(time.time() - t0, 2)

    def run_twice(img_path: pathlib.Path) -> dict:
        img = Image.open(img_path).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Please describe this image in English."}]}]
        prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[img], return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        pv_dev = str(inputs["pixel_values"].device) if "pixel_values" in inputs else None

        outs, times = [], []
        for _ in range(2):
            ts = time.time()
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=96, do_sample=False)
            torch.musa.synchronize(device)
            times.append(round(time.time() - ts, 3))
            in_len = inputs["input_ids"].shape[-1]
            txt = processor.batch_decode(gen[:, in_len:], skip_special_tokens=True)[0].strip()
            outs.append(txt)
        sha_list = [hashlib.sha1(o.encode("utf-8")).hexdigest()[:12] for o in outs]
        assert outs[0] and outs[0] == outs[1], f"Greedy non-deterministic or empty for {img_path}"
        return {"text": outs[0], "sha1": sha_list[0], "greedy_identical": (outs[0] == outs[1]), "pixel_values_dev": pv_dev, "times_s": times}

    torch.musa.reset_peak_memory_stats(device)
    cat_res = run_twice(cat_p)
    room_res = run_twice(room_p)
    assert any(w in cat_res["text"].lower() for w in ("cat", "cats", "kitten", "couch", "sofa"))
    assert cat_res["sha1"] != room_res["sha1"], "Contrast check failed: cat and room produced identical outputs"

    peak_mb = round(torch.musa.max_memory_allocated(device) / (1024 * 1024), 2)
    gmi = subprocess.run(["mthreads-gmi"], capture_output=True, text=True).stdout
    gmi_lines = [ln for ln in gmi.splitlines() if "MiB" in ln or "python" in ln][:6]

    out = {
        "model": args.model,
        "source": str(src),
        "param_device": str(next(model.parameters()).device),
        "load_s": load_s,
        "cat": cat_res,
        "room": room_res,
        "cat_vs_room_differ": True,
        "peak_torch_musa_mb": peak_mb,
        "gmi_live": gmi_lines,
    }
    print("DEMO_JSON:" + json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
