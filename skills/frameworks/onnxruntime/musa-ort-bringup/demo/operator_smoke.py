#!/usr/bin/env python3
"""Check strict MUSA execution and CPU parity for a synthetic ONNX graph."""

from pathlib import Path
import json
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort


def main() -> None:
    provider = "MUSAExecutionProvider"
    if provider not in ort.get_available_providers():
        raise SystemExit(f"{provider} unavailable in {ort.__file__}")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["left", "right"], ["out"], name="smoke_matmul")],
        "bringup_smoke",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [32, 32]) for name in ("left", "right")],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [32, 32])],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    model_bytes = model.SerializeToString()
    left = np.arange(1024, dtype=np.float32).reshape(32, 32) / 128
    inputs = {"left": left, "right": np.eye(32, dtype=np.float32)}

    with tempfile.TemporaryDirectory(prefix="ort-profile-", dir=".") as directory:
        options = ort.SessionOptions()
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(directory) / "musa")
        gpu = ort.InferenceSession(model_bytes, sess_options=options, providers=[provider])
        if gpu.get_providers()[0] != provider:
            raise SystemExit(f"Unexpected ORT providers: {gpu.get_providers()}")
        gpu.disable_fallback()
        musa_result = gpu.run(["out"], inputs)[0]
        events = json.loads(Path(gpu.end_profiling()).read_text(encoding="utf-8"))
    executed = {
        item.get("args", {}).get("provider")
        for item in events if item.get("cat") == "Node" and item.get("name", "").endswith("_kernel_time")
    }
    if executed != {provider}:
        raise SystemExit(f"Unexpected providers in ORT profile: {sorted(map(str, executed))}")

    cpu = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    cpu_result = cpu.run(["out"], inputs)[0]
    np.testing.assert_allclose(musa_result, cpu_result, rtol=1e-5, atol=1e-6, equal_nan=False)
    np.testing.assert_array_equal(musa_result, left)
    print(json.dumps({"ort": ort.__version__, "provider": provider, "shape": list(musa_result.shape),
                      "max_abs_error": float(np.max(np.abs(musa_result - cpu_result)))}))


if __name__ == "__main__":
    main()
