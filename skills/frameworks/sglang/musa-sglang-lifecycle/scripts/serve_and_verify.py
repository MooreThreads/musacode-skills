#!/usr/bin/env python3
"""Generic Probe-First SGLang server lifecycle + anti-fake-green verification demo."""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import pathlib
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def setup_mirror_env() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url: str, payload: dict | None = None, timeout: int = 120) -> tuple[int, dict]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=("POST" if payload is not None else "GET"))
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            try:
                return resp.status, json.loads(raw)
            except Exception:
                return resp.status, {"raw": raw}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        return e.code, {"error": raw[:400]}


def resolve_local_or_download(model: str, explicit_dir: str | None, cache_dir: str) -> str:
    if explicit_dir and pathlib.Path(explicit_dir).is_dir():
        return explicit_dir
    for mod_dir in (pathlib.Path(__file__).resolve().parent, pathlib.Path(__file__).resolve().parent.parent):
        if str(mod_dir) not in sys.path:
            sys.path.insert(0, str(mod_dir))
    try:
        from mirror_download import download_repo
        target_dir = os.path.join(cache_dir, model.replace("/", "__"))
        return download_repo(model, target_dir)
    except Exception:
        pass
    try:
        from modelscope import snapshot_download as ms_snapshot_download
        return ms_snapshot_download(model, cache_dir=cache_dir, max_workers=2)
    except Exception:
        pass
    setup_mirror_env()
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(repo_id=model, cache_dir=cache_dir, max_workers=2)
    except Exception:
        return model


def resolve_cat_image(image_arg: str | None, assets_dir: str | None, work_dir: pathlib.Path) -> pathlib.Path:
    for c in [
        pathlib.Path(image_arg) if image_arg else None,
        (pathlib.Path(assets_dir) / "cats_coco.jpg") if assets_dir else None,
        (pathlib.Path(assets_dir) / "cats.png") if assets_dir else None,
        pathlib.Path("./assets/cats.png"),
        pathlib.Path("./assets/cats_coco.jpg"),
        work_dir / "cats.png",
    ]:
        if c and c.is_file() and c.stat().st_size > 1000:
            return c
    dst = work_dir / "cats.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = "https://hf-mirror.com/datasets/huggingface/documentation-images/resolve/main/cats.png"
    p = subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "60", "-o", str(dst), url], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Failed to download cat fixture {url}: rc={p.returncode} {p.stderr[:200]}")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=("chat", "embedding", "vlm"), required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--cache-dir", default="/tmp/mc_model_cache")
    ap.add_argument("--image", default=None)
    ap.add_argument("--assets-dir", default=None)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--max-wait", type=int, default=600)
    ap.add_argument("--cuda-graph-max-bs", type=int, default=16)
    ap.add_argument("--extra-arg", action="append", default=[])
    args = ap.parse_args()

    port = args.port or free_port()
    dist_port = free_port()
    work_dir = pathlib.Path("/tmp/mc_sglang_demo")
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / f"serve_{port}.log"

    model_src = resolve_local_or_download(args.model, args.model_dir, args.cache_dir)
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", model_src,
        "--trust-remote-code",
        "--tp-size", "1",
        "--pp-size", "1",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dist-init-addr", f"127.0.0.1:{dist_port}",
        "--nnodes", "1",
        "--node-rank", "0",
        "--attention-backend", "fa3",
        "--sampling-backend", "flashinfer",
        "--chunked-prefill-size", "-1",
        "--disable-radix-cache",
        "--decode-log-interval", "1",
    ]
    if args.mode == "embedding":
        cmd.extend(["--is-embedding", "--disable-piecewise-cuda-graph", "--mem-fraction-static", "0.76", "--max-running-requests", "32"])
    else:
        cmd.extend(["--mem-fraction-static", "0.8", "--cuda-graph-max-bs", str(args.cuda_graph_max_bs), "--disable-overlap-schedule", "--max-prefill-tokens", "4096"])
    if args.mode == "vlm":
        cmd.extend(["--mm-attention-backend", "fa3"])
    cmd.extend(args.extra_arg)

    env = dict(os.environ)
    env["no_proxy"] = "127.0.0.1,localhost,::1"
    env["NO_PROXY"] = env["no_proxy"]
    env.setdefault("MUSA_LAUNCH_BLOCKING", "0")
    env.setdefault("MUSA_ENABLE_LLC_OPT", "1")
    env.setdefault("VLLM_PATCH_MUSA_CUSTOM_OPS", "1")
    env.setdefault("SGLANG_MUSA_DISABLE_TILELANG_DEEPGEMM_PREPROCESS", "1")
    env.setdefault("TORCH_MCCL_HEARTBEAT_TIMEOUT_SEC", "3600")
    ld = env.get("LD_LIBRARY_PATH", "")
    prefix = "/usr/lib/x86_64-linux-gnu/:/usr/local/musa/lib"
    if "/usr/local/musa/lib" not in ld:
        env["LD_LIBRARY_PATH"] = f"{prefix}:{ld}" if ld else prefix

    t_start = time.time()
    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
    result = {"model": args.model, "mode": args.mode, "model_src": model_src, "port": port, "log": str(log_path)}

    try:
        # Poll /health
        deadline = time.time() + args.max_wait
        healthy = False
        while time.time() < deadline:
            if proc.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"SGLang exited prematurely rc={proc.returncode}:\n{tail}")
            try:
                st, _ = http_json(f"http://127.0.0.1:{port}/health", timeout=5)
                if st == 200:
                    healthy = True
                    break
            except Exception:
                pass
            time.sleep(3)
        if not healthy:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"/health timeout after {args.max_wait}s:\n{tail}")

        result["health_200"] = True
        result["startup_s"] = round(time.time() - t_start, 2)
        gmi_live = subprocess.run(["mthreads-gmi"], capture_output=True, text=True).stdout
        result["gmi_during_serve"] = [ln for ln in gmi_live.splitlines() if "MiB" in ln or "python" in ln][:8]

        if args.mode == "embedding":
            texts = [
                "MUSA GPUs accelerate transformer inference on S5000 hardware.",
                "Transformer model inference runs faster on Moore Threads S5000 GPUs.",
                "Freshly baked sourdough bread pairs wonderfully with tomato soup.",
            ]
            # Warmup + measured
            http_json(f"http://127.0.0.1:{port}/v1/embeddings", {"model": model_src, "input": texts[:1]})
            t_req = time.time()
            st, resp = http_json(f"http://127.0.0.1:{port}/v1/embeddings", {"model": model_src, "input": texts})
            assert st == 200 and "data" in resp, (st, resp)
            vecs = [item["embedding"] for item in resp["data"]]
            dim = len(vecs[0])
            assert all(len(v) == dim and all(math.isfinite(x) for x in v) for v in vecs)

            def cos(u, v):
                du = math.sqrt(sum(x * x for x in u))
                dv = math.sqrt(sum(x * x for x in v))
                return sum(x * y for x, y in zip(u, v)) / (du * dv + 1e-12)

            c_syn = cos(vecs[0], vecs[1])
            c_unrel = cos(vecs[0], vecs[2])
            assert c_syn > c_unrel and (c_syn - c_unrel) > 0.2, (c_syn, c_unrel)
            result["verify"] = {
                "req_s": round(time.time() - t_req, 3),
                "dim": dim,
                "cos_synonym": round(c_syn, 5),
                "cos_unrelated": round(c_unrel, 5),
                "margin": round(c_syn - c_unrel, 5),
                "usage": resp.get("usage"),
            }

        elif args.mode == "vlm":
            from PIL import Image
            cat_p = resolve_cat_image(args.image, args.assets_dir, work_dir)
            cat_mime = "image/png" if cat_p.suffix.lower() == ".png" else "image/jpeg"
            cat_b64 = base64.b64encode(cat_p.read_bytes()).decode("ascii")
            buf = io.BytesIO()
            Image.new("RGB", (256, 256), color=(255, 255, 255)).save(buf, format="PNG")
            blank_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            q_text = "Describe the animals, their count, and the background objects in this image."
            t_req = time.time()
            st1, r1 = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", {
                "model": model_src,
                "temperature": 0,
                "max_tokens": 256,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{cat_mime};base64,{cat_b64}"}},
                    {"type": "text", "text": q_text},
                ]}],
            })
            req_s = round(time.time() - t_req, 3)
            st2, r2 = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", {
                "model": model_src,
                "temperature": 0,
                "max_tokens": 128,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{blank_b64}"}},
                    {"type": "text", "text": q_text},
                ]}],
            })
            assert st1 == 200 and st2 == 200, (st1, r1, st2, r2)
            c1 = r1["choices"][0]["message"]["content"].strip()
            c2 = r2["choices"][0]["message"]["content"].strip()
            usage1 = r1.get("usage") or {}
            assert c1 and c1 != c2, (c1, c2)
            assert any(k in c1.lower() for k in ("cat", "cats", "two", "猫", "两只")), c1
            result["verify"] = {
                "req_s": req_s,
                "cat_answer": c1,
                "blank_control_answer": c2,
                "contrast_differ": (c1 != c2),
                "finish_reason": r1["choices"][0].get("finish_reason"),
                "usage": usage1,
            }

        elif args.mode == "chat":
            prompt = "What is the capital of France? Answer in one word."
            answers, reasons, usages, times = [], [], [], []
            for _ in range(2):
                t_req = time.time()
                st, r = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", {
                    "model": model_src,
                    "temperature": 0,
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": prompt}],
                })
                times.append(round(time.time() - t_req, 3))
                assert st == 200 and "choices" in r, (st, r)
                ch = r["choices"][0]
                answers.append((ch["message"].get("content") or "").strip())
                reasons.append(ch.get("finish_reason"))
                usages.append(r.get("usage"))
            assert answers[0] and answers[0] == answers[1], answers
            assert "paris" in answers[0].lower(), answers[0]
            assert reasons[0] == "stop", reasons
            result["verify"] = {
                "times_s": times,
                "answer": answers[0],
                "two_runs_identical": (answers[0] == answers[1]),
                "finish_reasons": reasons,
                "usage": usages[-1],
            }

    finally:
        # Graceful process-group stop with MUSA 60-75s coredump window (never pkill python)
        t_stop = time.time()
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pgid = None
        exited = False
        for i in range(90):
            if proc.poll() is not None:
                exited = True
                break
            if i == 50 and pgid is not None:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            time.sleep(2)
        log_fh.close()
        gmi_after = subprocess.run(["mthreads-gmi"], capture_output=True, text=True).stdout
        result["shutdown"] = {
            "exited": exited,
            "stop_wait_s": round(time.time() - t_stop, 2),
            "vram_zero": ("0MiB(" in gmi_after and "No running processes found" in gmi_after),
            "gmi_after": [ln for ln in gmi_after.splitlines() if "MiB" in ln or "No running" in ln][:6],
        }

    print("DEMO_JSON:" + json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
