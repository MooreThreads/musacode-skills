#!/usr/bin/env python3
"""Generic ORT-MUSA PyTorch->ONNX export + 3-way dual-compare verification script on MUSA."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time

import numpy as np


def setup_mirror_env() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def curl_mirror_hf_repo(repo_id: str, local_dir: pathlib.Path) -> pathlib.Path:
    """Direct curl fallback via HF_ENDPOINT if huggingface_hub fails on CAS/Xet middleware."""
    local_dir.mkdir(parents=True, exist_ok=True)
    ep = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    required = ["config.json", "tokenizer_config.json", "vocab.txt"]
    optional = ["tokenizer.json"]
    for fn in required:
        dst = local_dir / fn
        if not (dst.is_file() and dst.stat().st_size > 10):
            p = subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "60", "-o", str(dst), f"{ep}/{repo_id}/resolve/main/{fn}"], capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"curl fallback failed for {fn}: {p.stderr[:200]}")
    for fn in optional:
        dst = local_dir / fn
        if not dst.is_file():
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "60", "-o", str(dst), f"{ep}/{repo_id}/resolve/main/{fn}"], capture_output=True)
    # Weights: prefer model.safetensors, fallback pytorch_model.bin
    got_weights = False
    for wfn in ("model.safetensors", "pytorch_model.bin"):
        wdst = local_dir / wfn
        if wdst.is_file() and wdst.stat().st_size > 1_000_000:
            got_weights = True
            break
        p = subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "240", "-o", str(wdst), f"{ep}/{repo_id}/resolve/main/{wfn}"], capture_output=True)
        if p.returncode == 0 and wdst.is_file() and wdst.stat().st_size > 1_000_000:
            got_weights = True
            break
        if wdst.exists():
            wdst.unlink()
    if not got_weights:
        raise RuntimeError(f"curl fallback failed to download weights for {repo_id}")
    return local_dir


def mean_pool(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[..., None].astype(np.float32)
    summed = (hidden * m).sum(axis=1)
    denom = np.clip(m.sum(axis=1), 1e-9, None)
    vec = summed / denom
    norms = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12
    return vec / norms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google-bert/bert-base-chinese")
    ap.add_argument("--local-dir", default=None)
    ap.add_argument("--work-dir", default="/tmp/mc_ort_export_demo")
    args = ap.parse_args()

    setup_mirror_env()
    import torch
    import onnx
    import onnxruntime as ort
    from transformers import AutoModel, AutoTokenizer

    assert "+musa." in ort.__version__, f"Expected +musa. ORT build, got {ort.__version__}"
    work_dir = pathlib.Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    src = args.local_dir if (args.local_dir and pathlib.Path(args.local_dir).is_dir()) else args.model

    t0 = time.time()
    try:
        tokenizer = AutoTokenizer.from_pretrained(src)
        pt_model = AutoModel.from_pretrained(src, torch_dtype=torch.float32, attn_implementation="eager").eval().cpu()
    except Exception:
        local_src = curl_mirror_hf_repo(args.model, work_dir / "hf_local")
        tokenizer = AutoTokenizer.from_pretrained(str(local_src), local_files_only=True)
        pt_model = AutoModel.from_pretrained(str(local_src), torch_dtype=torch.float32, attn_implementation="eager", local_files_only=True).eval().cpu()
    load_s = round(time.time() - t0, 2)

    class EncoderWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    wrapper = EncoderWrapper(pt_model).eval()

    sentences = [
        "摩尔线程S5000芯片支持高效人工智能推理。",
        "摩尔线程S5000显卡能够加速AI模型推理计算。",
        "今天午饭我吃了一碗热腾腾的番茄鸡蛋面。",
    ]
    enc = tokenizer(sentences, padding=True, truncation=True, max_length=64, return_tensors="np")
    input_ids_np = enc["input_ids"].astype(np.int64)
    attn_mask_np = enc["attention_mask"].astype(np.int64)
    np.save(work_dir / "input_ids.npy", input_ids_np)
    np.save(work_dir / "attention_mask.npy", attn_mask_np)

    onnx_path = work_dir / "model_opset17.onnx"
    t_exp = time.time()
    dummy_ids = torch.from_numpy(input_ids_np[:1].copy())
    dummy_mask = torch.from_numpy(attn_mask_np[:1].copy())
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            str(onnx_path),
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "last_hidden_state": {0: "batch", 1: "seq"},
            },
        )
    export_s = round(time.time() - t_exp, 2)
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Byte-identical inputs reloaded from .npy
    ids_shared = np.load(work_dir / "input_ids.npy")
    mask_shared = np.load(work_dir / "attention_mask.npy")

    with torch.no_grad():
        y_torch = wrapper(torch.from_numpy(ids_shared), torch.from_numpy(mask_shared)).numpy()

    sess_cpu = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    y_ort_cpu = sess_cpu.run(None, {"input_ids": ids_shared, "attention_mask": mask_shared})[0]

    strict_no_cpu_fallback = False
    so_strict = ort.SessionOptions()
    so_strict.enable_profiling = True
    so_strict.profile_file_prefix = str(work_dir / "ort_musa_prof")
    so_strict.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    try:
        sess_musa = ort.InferenceSession(str(onnx_path), sess_options=so_strict, providers=[("MUSAExecutionProvider", {"device_id": 0})])
        strict_no_cpu_fallback = True
    except Exception as e:
        if "assigned to the default CPU EP" not in str(e):
            raise
        so_prof = ort.SessionOptions()
        so_prof.enable_profiling = True
        so_prof.profile_file_prefix = str(work_dir / "ort_musa_prof")
        sess_musa = ort.InferenceSession(str(onnx_path), sess_options=so_prof, providers=[("MUSAExecutionProvider", {"device_id": 0})])

    assert sess_musa.get_providers()[0] == "MUSAExecutionProvider", sess_musa.get_providers()

    tw0 = time.time()
    y_ort_musa = sess_musa.run(None, {"input_ids": ids_shared, "attention_mask": mask_shared})[0]
    warmup_ms = round((time.time() - tw0) * 1000.0, 3)

    gmi_live = [ln for ln in subprocess.run(["mthreads-gmi"], capture_output=True, text=True).stdout.splitlines() if "MiB" in ln or "python" in ln][:8]
    assert any("MiB" in ln and "0MiB(" not in ln for ln in gmi_live), f"Expected non-zero VRAM on MUSA: {gmi_live}"
    lats = []
    for _ in range(10):
        ts = time.time()
        y_ort_musa = sess_musa.run(None, {"input_ids": ids_shared, "attention_mask": mask_shared})[0]
        lats.append((time.time() - ts) * 1000.0)
    lats.sort()
    prof_path = sess_musa.end_profiling()
    prof_events = json.load(open(prof_path)) if os.path.exists(prof_path) else []

    musa_node_count = 0
    cpu_node_count = 0
    musa_dur_us = 0.0
    cpu_dur_us = 0.0
    musa_ops_sample = []
    cpu_op_types = set()
    for ev in prof_events:
        if ev.get("cat") != "Node":
            continue
        args_ev = ev.get("args") or {}
        prov = args_ev.get("provider", "")
        op = args_ev.get("op_name", "")
        dur = float(ev.get("dur") or 0)
        if prov == "MUSAExecutionProvider":
            musa_node_count += 1
            musa_dur_us += dur
            if len(musa_ops_sample) < 8:
                musa_ops_sample.append(f"{ev.get('name')}[{op}]")
        elif prov == "CPUExecutionProvider":
            cpu_node_count += 1
            cpu_dur_us += dur
            if op:
                cpu_op_types.add(op)

    musa_dur_ratio = round(musa_dur_us / max(musa_dur_us + cpu_dur_us, 1e-6), 4)
    assert musa_node_count > 0, "No Node events executed on MUSAExecutionProvider!"
    forbidden_cpu_ops = sorted(cpu_op_types & {"MatMul", "Gemm", "FusedMatMul", "Conv", "Attention"})
    assert not forbidden_cpu_ops, f"Heavy compute ops fell back to CPU EP: {forbidden_cpu_ops}"
    assert musa_dur_ratio >= 0.70 or musa_node_count >= cpu_node_count, (musa_dur_ratio, musa_node_count, cpu_node_count)

    def metrics(a_arr: np.ndarray, b_arr: np.ndarray) -> dict:
        a, b = a_arr.astype(np.float64).flatten(), b_arr.astype(np.float64).flatten()
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        max_abs = float(np.max(np.abs(a - b)))
        return {"cosine": cos, "max_abs_diff": max_abs}

    assert not (np.isnan(y_ort_musa).any() or np.isinf(y_ort_musa).any())
    m_onnx_vs_torch = metrics(y_ort_cpu, y_torch)
    m_musa_vs_cpu = metrics(y_ort_musa, y_ort_cpu)
    assert m_onnx_vs_torch["cosine"] >= 0.999, m_onnx_vs_torch
    assert m_musa_vs_cpu["cosine"] >= 0.999, m_musa_vs_cpu

    emb = mean_pool(y_ort_musa, mask_shared)
    sim_syn = float(np.dot(emb[0], emb[1]))
    sim_unrel = float(np.dot(emb[0], emb[2]))
    assert sim_syn > sim_unrel, (sim_syn, sim_unrel)

    out = {
        "model": args.model,
        "opset": 17,
        "dynamo": False,
        "dynamic_axes": ["batch", "seq"],
        "onnx_bytes": onnx_path.stat().st_size,
        "ort_version": ort.__version__,
        "ort_file": ort.__file__,
        "sess_providers": sess_musa.get_providers(),
        "strict_no_cpu_fallback": strict_no_cpu_fallback,
        "profiling_audit": {
            "musa_node_count": musa_node_count,
            "cpu_node_count": cpu_node_count,
            "musa_dur_ratio": musa_dur_ratio,
            "cpu_op_types": sorted(cpu_op_types),
            "musa_ops_sample": musa_ops_sample,
        },
        "parity": {
            "onnx_cpu_vs_torch": m_onnx_vs_torch,
            "ort_musa_vs_ort_cpu": m_musa_vs_cpu,
            "nan_or_inf": False,
        },
        "semantic_check": {
            "sim_synonym": round(sim_syn, 5),
            "sim_unrelated": round(sim_unrel, 5),
            "margin": round(sim_syn - sim_unrel, 5),
        },
        "timing": {
            "load_s": load_s,
            "export_s": export_s,
            "warmup_ms": warmup_ms,
            "steady_p50_ms": round(lats[len(lats) // 2], 3),
            "steady_p95_ms": round(lats[int(len(lats) * 0.95)], 3),
        },
        "gmi_live": gmi_live,
    }
    print("DEMO_JSON:" + json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
