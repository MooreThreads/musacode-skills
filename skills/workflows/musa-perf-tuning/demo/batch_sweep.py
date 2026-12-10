"""Compare batch sizes on a fixed synthetic FP32 corpus on one MUSA device."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from time import perf_counter


ROWS = 64
WIDTH = 128
PASSES = 5


def torch_runner(np, inputs, weights, bias, batch, io):
    import torch
    import torch_musa

    if torch.musa.device_count() != 1:
        raise RuntimeError("expected one visible MUSA device")
    device = torch.device("musa:0")
    torch.backends.mudnn.allow_tf32 = False
    weight = torch.from_numpy(weights).to(device)
    bias = torch.from_numpy(bias).to(device)
    chunks = [torch.from_numpy(item) for item in np.split(inputs, ROWS // batch)]
    if io == "resident":
        chunks = [item.to(device) for item in chunks]

    def run(index, readback=False):
        with torch.inference_mode():
            x = chunks[index].to(device)
            output = (x @ weight + bias).relu()
            if output.device != device:
                raise RuntimeError("unexpected Torch output device")
            if readback or io == "host":
                return output.cpu().numpy()
            torch.musa.synchronize()
            return output

    def memory():
        return {
            "allocated_bytes": torch.musa.max_memory_allocated(device),
            "reserved_bytes": torch.musa.max_memory_reserved(device),
        }

    return run, memory, {"torch": torch.__version__, "torch_musa": torch_musa.__version__}


def ort_runner(np, inputs, weights, bias, batch):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import onnxruntime as ort

    provider = "MUSAExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError("installed ORT wheel does not advertise MUSAExecutionProvider")
    nodes = [
        helper.make_node("MatMul", ["input", "weight"], ["product"]),
        helper.make_node("Add", ["product", "bias"], ["shifted"]),
        helper.make_node("Relu", ["shifted"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "fixed-corpus",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", WIDTH])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["N", WIDTH])],
        [numpy_helper.from_array(weights, "weight"), numpy_helper.from_array(bias, "bias")],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(model.SerializeToString(), options, providers=[provider])
    session.disable_fallback()
    if session.get_providers()[0] != provider:
        raise RuntimeError("ORT session did not select MUSAExecutionProvider")
    chunks = np.split(inputs, ROWS // batch)

    def run(index, readback=False):
        return session.run(["output"], {"input": chunks[index]})[0]

    return run, lambda: None, {"ort": ort.__version__, "providers": session.get_providers()}


def measure(args):
    import numpy as np

    rng = np.random.default_rng(24)
    inputs = rng.integers(-32, 32, (ROWS, WIDTH)).astype(np.float32) / 32
    weights = rng.integers(-8, 8, (WIDTH, WIDTH)).astype(np.float32) / 64
    bias = rng.integers(-4, 4, WIDTH).astype(np.float32) / 16
    reference = (inputs @ weights + bias).clip(min=0)
    batch = args.batches[0]
    if args.engine == "torch":
        run, memory, versions = torch_runner(np, inputs, weights, bias, batch, args.io)
    else:
        run, memory, versions = ort_runner(np, inputs, weights, bias, batch)

    batch_count = ROWS // batch
    for index in range(batch_count):
        run(index)
    latencies_ms = []
    pass_ms = []
    for _ in range(PASSES):
        pass_start = perf_counter()
        for index in range(batch_count):
            before = perf_counter()
            run(index)
            latencies_ms.append((perf_counter() - before) * 1e3)
        pass_ms.append((perf_counter() - pass_start) * 1e3)
    allocator_peak = memory()
    actual = np.concatenate([run(index, readback=True) for index in range(batch_count)])
    if actual.shape != reference.shape or not np.isfinite(actual).all():
        raise RuntimeError("output shape or finite-value check failed")
    max_abs = float(np.max(np.abs(actual - reference)))
    if max_abs > 1e-6:
        raise RuntimeError(f"fixed-corpus FP32 max_abs={max_abs:g} exceeds 1e-6")

    # Diagnostic snapshot with this process still alive, outside the timed window.
    print(subprocess.check_output(["mthreads-gmi"], text=True, timeout=10).rstrip(), flush=True)
    print("POINT " + json.dumps({
        "engine": args.engine,
        "io": args.io,
        "batch": batch,
        "rows_per_pass": ROWS,
        "passes": PASSES,
        "fixture_sha256": hashlib.sha256(inputs.tobytes() + weights.tobytes() + bias.tobytes()).hexdigest(),
        "versions": versions,
        "max_abs": max_abs,
        "samples_per_s": ROWS * PASSES * 1e3 / sum(pass_ms),
        "p50_batch_ms": statistics.median(latencies_ms),
        "p95_batch_ms": sorted(latencies_ms)[math.ceil(0.95 * len(latencies_ms)) - 1],
        "allocator_peak": allocator_peak,
        "pass_ms": pass_ms,
        "batch_ms": latencies_ms,
    }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("torch", "ort"), required=True)
    parser.add_argument("--io", choices=("host", "resident"), default="host")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8])
    args = parser.parse_args()
    if args.engine == "ort" and args.io != "host":
        parser.error("ORT sample supports only host I/O")
    if any(batch <= 0 or ROWS % batch for batch in args.batches):
        parser.error(f"all batch sizes must divide {ROWS}")
    if len(args.batches) == 1:
        measure(args)
        return
    for batch in args.batches:
        subprocess.run(
            [sys.executable, __file__, "--engine", args.engine, "--io", args.io,
             "--batches", str(batch)],
            check=True, timeout=60,
        )


if __name__ == "__main__":
    main()
