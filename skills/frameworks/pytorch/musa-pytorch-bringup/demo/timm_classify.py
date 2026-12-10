#!/usr/bin/env python3
"""Generic Probe-First & Mirror-First timm image classification verify script on MUSA."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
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


def resolve_image(image_arg: str | None, assets_dir: str | None, work_dir: pathlib.Path) -> pathlib.Path:
    cands = []
    if image_arg:
        cands.append(pathlib.Path(image_arg))
    if assets_dir:
        cands.extend([pathlib.Path(assets_dir) / "cats_coco.jpg", pathlib.Path(assets_dir) / "cats.png"])
    cands.extend([pathlib.Path("./assets/cats.png"), pathlib.Path("./assets/cats_coco.jpg"), work_dir / "cats.png"])
    for c in cands:
        if c.is_file() and c.stat().st_size > 1000:
            return c
    dst = work_dir / "cats.png"
    urls = [
        "https://hf-mirror.com/datasets/huggingface/documentation-images/resolve/main/cats.png",
        "https://hf-mirror.com/datasets/huggingface/documentation-images/resolve/main/coco_sample.png",
    ]
    for u in urls:
        if curl_download(u, dst):
            return dst
    raise RuntimeError("Could not locate or download sample cat image via HTTPS hf-mirror; pass --image explicitly")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="timm / HF model id, e.g. timm/mobilenetv3_small_100.lamb_in1k")
    ap.add_argument("--local-dir", default=None, help="Optional local model snapshot dir (probed first)")
    ap.add_argument("--image", default=None, help="Optional local test image path")
    ap.add_argument("--assets-dir", default=None, help="Optional assets directory to check first")
    ap.add_argument("--cache-dir", default="/tmp/mc_demo_cache")
    args = ap.parse_args()

    setup_mirror_env()
    import torch
    import torch_musa  # noqa: F401
    import timm
    from PIL import Image

    if not torch.musa.is_available():
        raise RuntimeError("torch.musa.is_available() is False")
    device = torch.device("musa:0")
    work_dir = pathlib.Path(args.cache_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    img_path = resolve_image(args.image, args.assets_dir, work_dir)
    img = Image.open(img_path).convert("RGB")

    # Resolve model source: local_dir -> timm hf-hub (HF_ENDPOINT=hf-mirror) -> ModelScope fallback if needed
    id2label = None
    t0 = time.time()
    model_name = args.model
    if args.local_dir and pathlib.Path(args.local_dir).is_dir():
        ld = pathlib.Path(args.local_dir)
        cfg_p = ld / "config.json"
        if cfg_p.is_file():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            id2label = cfg.get("id2label")
        # timm supports hf-hub:<id>, or local checkpoint via architecture from config.json
        if (ld / "model.safetensors").is_file():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
            arch = cfg.get("architecture") or model_name.split("/")[-1].split(".")[0]
            if not timm.is_model(arch):
                raise RuntimeError(
                    f"timm {timm.__version__} does not support '{arch}'. "
                    "Isolate-install newer timm via: pip install --no-deps --target /tmp/mc_pydeps 'timm>=1.0.31'"
                )
            model = timm.create_model(arch, pretrained=False)
            from safetensors.torch import load_file
            sd = load_file(str(ld / "model.safetensors"))
            missing, unexpected = model.load_state_dict(sd, strict=False)
            source_used = f"local:{ld} (missing={len(missing)}, unexpected={len(unexpected)})"
        else:
            model = timm.create_model(f"hf-hub:{model_name}" if "/" in model_name else model_name, pretrained=True)
            source_used = f"hf-mirror:{model_name}"
    else:
        hub_id = f"hf-hub:{model_name}" if ("/" in model_name and not model_name.startswith("hf-hub:")) else model_name
        model = timm.create_model(hub_id, pretrained=True)
        source_used = f"mirror:{os.environ.get('HF_ENDPOINT', 'default')}:{hub_id}"

    model = model.eval().to(device)
    load_s = round(time.time() - t0, 2)

    data_cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_cfg, is_training=False)
    x = transform(img).unsqueeze(0).to(device)

    torch.musa.reset_peak_memory_stats(device)
    with torch.no_grad():
        t_w0 = time.time()
        y_warm = model(x)
        torch.musa.synchronize(device)
        warmup_s = round(time.time() - t_w0, 4)

        latencies = []
        y = y_warm
        for _ in range(5):
            ts = time.time()
            y = model(x)
            torch.musa.synchronize(device)
            latencies.append((time.time() - ts) * 1000.0)

    probs = torch.softmax(y[0], dim=-1)
    top5_p, top5_i = torch.topk(probs, k=5)

    # Human-readable ImageNet labels if available
    idx_names = {}
    if id2label:
        idx_names = {int(k): v for k, v in id2label.items()}
    else:
        try:
            info = timm.data.ImageNetInfo()
            idx_names = {int(i): info.index_to_description(int(i)) for i in top5_i.tolist()}
        except Exception:
            pass

    top5 = [
        {"index": int(idx), "label": idx_names.get(int(idx), f"class_{int(idx)}"), "prob": round(float(p), 5)}
        for idx, p in zip(top5_i.tolist(), top5_p.tolist())
    ]

    param_dev = str(next(model.parameters()).device)
    input_dev = str(x.device)
    output_dev = str(y.device)
    peak_mb = round(torch.musa.max_memory_allocated(device) / (1024 * 1024), 2)
    gmi = subprocess.run(["mthreads-gmi"], capture_output=True, text=True).stdout
    gmi_lines = [ln for ln in gmi.splitlines() if "MiB" in ln or "python" in ln][:6]

    assert "musa" in param_dev and "musa" in input_dev and "musa" in output_dev
    assert torch.isfinite(y).all().item()
    assert float(top5_p[0]) < 0.999999 and float(top5_p[0]) > 0.01

    res = {
        "model": args.model,
        "timm_version": timm.__version__,
        "source": source_used,
        "image": str(img_path),
        "devices": {"param": param_dev, "input": input_dev, "output": output_dev},
        "finite_logits": True,
        "top5": top5,
        "load_s": load_s,
        "warmup_s": warmup_s,
        "steady_mean_ms": round(sum(latencies) / len(latencies), 3),
        "peak_torch_musa_mb": peak_mb,
        "gmi_live": gmi_lines,
    }
    print("DEMO_JSON:" + json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
