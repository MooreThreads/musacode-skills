"""Build a small ONNX subgraph and compare equivalent MUSA inference paths."""

import argparse
import collections
import json
from pathlib import Path
import time

from metrics import measure


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("conv", "mlp"))
    parser.add_argument("--level", choices=("disable", "all"), default="all")
    parser.add_argument("--io", choices=("host", "binding"), default="host")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--optimized-out", type=Path)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--observe-s", type=int, default=0)
    args = parser.parse_args()
    if min(args.warmup, args.runs) < 1 or args.observe_s < 0:
        parser.error("warmup and runs must be positive; observe-s must be nonnegative")
    if args.graph and args.io != "binding":
        parser.error("--graph requires --io binding")
    return args


def fixture(args, np, onnx):
    h = onnx.helper
    rng = np.random.default_rng(417)
    if args.case == "conv":
        shape = (4, 16, 32, 32)
        weights = rng.normal(0, 0.05, (16, 16, 3, 3)).astype(np.float32)
        bias = rng.normal(0, 0.02, (16,)).astype(np.float32)
        nodes = [h.make_node("Conv", ["x", "w", "b"], ["z"], pads=[1, 1, 1, 1])]
    else:
        shape = (128, 256)
        weights = rng.normal(0, 0.05, (256, 256)).astype(np.float32)
        bias = rng.normal(0, 0.02, (256,)).astype(np.float32)
        nodes = [h.make_node("Gemm", ["x", "w", "b"], ["z"])]
    nodes.append(h.make_node("Relu", ["z"], ["y"]))
    graph = h.make_graph(
        nodes, args.case,
        [h.make_tensor_value_info("x", onnx.TensorProto.FLOAT, shape)],
        [h.make_tensor_value_info("y", onnx.TensorProto.FLOAT, shape)],
        [onnx.numpy_helper.from_array(weights, "w"), onnx.numpy_helper.from_array(bias, "b")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model.SerializeToString(), [rng.normal(size=shape).astype(np.float32) for _ in range(2)]


def compare(np, observed, reference):
    scores = []
    errors = []
    for actual, expected in zip(observed, reference):
        a = actual.reshape(actual.shape[0], -1).astype(np.float64)
        b = expected.reshape(expected.shape[0], -1).astype(np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise RuntimeError("Nonfinite output")
        denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        if (denominator == 0).any():
            raise RuntimeError("Degenerate output")
        scores.extend((np.sum(a * b, axis=1) / denominator).tolist())
        errors.append(float(np.max(np.abs(a - b))))
    return min(scores), max(errors)


def main():
    args = parse_args()
    import numpy as np
    import onnx
    import onnxruntime as ort

    model, inputs = fixture(args, np, onnx)
    cpu_options = ort.SessionOptions()
    cpu_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    cpu = ort.InferenceSession(model, cpu_options, providers=["CPUExecutionProvider"])
    reference = [cpu.run(["y"], {"x": inputs[index]})[0] for index in (0, 1, 0)]

    options = ort.SessionOptions()
    options.graph_optimization_level = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[args.level]
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if args.optimized_out:
        options.optimized_model_filepath = str(args.optimized_out)
    if args.diagnostic:
        options.log_severity_level = 1
    if "MUSAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("This runtime does not expose MUSAExecutionProvider")
    session = ort.InferenceSession(
        model, options,
        providers=[("MUSAExecutionProvider", {"device_id": "0", "enable_musa_graph": str(int(args.graph))})],
    )
    session.disable_fallback()
    if session.get_providers()[0] != "MUSAExecutionProvider":
        raise RuntimeError(f"Unexpected session providers: {session.get_providers()}")

    if args.io == "binding":
        x = ort.OrtValue.ortvalue_from_numpy(inputs[0], "musa", 0)
        y = ort.OrtValue.ortvalue_from_shape_and_type(inputs[0].shape, np.float32, "musa", 0)
        binding = session.io_binding()
        binding.bind_ortvalue_input("x", x)
        binding.bind_ortvalue_output("y", y)

        def infer(index):
            x.update_inplace(inputs[index])
            binding.synchronize_inputs()
            session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            return binding.copy_outputs_to_cpu()[0]

    else:

        def infer(index):
            return session.run(["y"], {"x": inputs[index]})[0]

    timing = None
    if not args.diagnostic:
        index = 0

        def runnable():
            nonlocal index
            infer(index)
            index = 1 - index

        timing = measure(runnable, args.warmup, args.runs)

    observed = [infer(index).copy() for index in (0, 1, 0)]
    cosine, max_abs = compare(np, observed, reference)
    changed = not np.array_equal(observed[0], observed[1])
    repeat = np.array_equal(observed[0], observed[2])
    passed = cosine >= 0.999 and changed and repeat
    nodes = None
    if args.optimized_out:
        optimized = onnx.load(args.optimized_out)
        nodes = collections.Counter(f"{node.domain or 'onnx'}:{node.op_type}" for node in optimized.graph.node)
    print(json.dumps({
        "config": vars(args), "providers": session.get_providers(), "runtime": ort.__version__,
        "runtime_module": ort.__file__, "optimized_nodes": nodes,
        "timing": timing, "cosine_min": cosine, "max_abs": max_abs,
        "changed_input": changed, "repeat_same_input": repeat, "parity_pass": passed,
    }, default=str), flush=True)
    time.sleep(args.observe_s)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
