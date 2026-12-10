"""Small, deterministic torch_musa inference loads. Run one arm per process."""

import argparse
import json
import time

from metrics import measure


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("attention", "mlp", "sync", "preprocess"))
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--layer-sync", action="store_true")
    parser.add_argument("--vectorized", action="store_true")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--observe-s", type=int, default=0)
    args = parser.parse_args()
    if min(args.batch, args.warmup, args.runs) < 1 or args.observe_s < 0:
        parser.error("batch, warmup and runs must be positive; observe-s must be nonnegative")
    if args.case != "attention" and args.attention != "eager":
        parser.error("--attention applies only to the attention case")
    if args.case != "sync" and args.layer_sync:
        parser.error("--layer-sync applies only to the sync case")
    if args.case != "preprocess" and args.vectorized:
        parser.error("--vectorized applies only to the preprocess case")
    if args.compile and args.case not in ("attention", "mlp"):
        parser.error("--compile supports attention and mlp")
    return args


def build_model(torch, args):
    nn = torch.nn
    if args.case == "attention":

        class Attention(nn.Module):
            def __init__(self, backend):
                super().__init__()
                self.backend = backend
                self.qkv = nn.Linear(128, 384)
                self.projection = nn.Linear(128, 128)

            def forward(self, x):
                batch, length, _ = x.shape
                q, k, v = self.qkv(x).reshape(batch, length, 3, 4, 32).permute(2, 0, 3, 1, 4)
                if self.backend == "sdpa":
                    y = nn.functional.scaled_dot_product_attention(q, k, v)
                else:
                    weight = (q @ k.transpose(-2, -1) / (32**0.5)).softmax(dim=-1)
                    y = weight @ v
                return self.projection(y.transpose(1, 2).reshape(batch, length, 128))

        return Attention("eager"), Attention(args.attention)

    class Mlp(nn.Module):
        def __init__(self, layer_sync):
            super().__init__()
            self.blocks = nn.ModuleList(nn.Linear(256, 256) for _ in range(8))
            self.layer_sync = layer_sync

        def forward(self, x):
            for layer in self.blocks:
                x = x + layer(x).relu()
                if self.layer_sync:
                    torch.musa.synchronize()
            return x

    return Mlp(False), Mlp(args.layer_sync)


def main():
    args = parse_args()
    import torch
    import torch_musa

    if not torch.musa.is_available() or torch.musa.device_count() != 1:
        raise RuntimeError("Expose exactly one MUSA device for this sample")
    torch.manual_seed(431)
    device = torch.device("musa:0")
    dtype = getattr(torch, args.dtype)
    reference, model = build_model(torch, args)
    model.load_state_dict(reference.state_dict())
    reference.eval()
    model = model.eval().to(device=device, dtype=dtype)
    forward = torch.compile(model, fullgraph=True, dynamic=False) if args.compile else model
    shape = (args.batch, 128, 128) if args.case == "attention" else (args.batch, 128, 256)
    inputs = [torch.randint(0, 256, shape, dtype=torch.uint8) for _ in range(2)]

    def prepare(data):
        if args.case != "preprocess" or args.vectorized:
            return data.float().mul_(1.0 / 255.0)
        return torch.stack([item.float().mul_(1.0 / 255.0) for item in data])

    with torch.inference_mode():
        gold = [reference(data.float() / 255.0) for data in inputs]
        device_inputs = [prepare(data).to(device=device, dtype=dtype) for data in inputs]

        def infer(index):
            x = device_inputs[index]
            if args.case == "preprocess":
                x = prepare(inputs[index]).to(device=device, dtype=dtype)
            y = forward(x)
            if y.device != device:
                raise RuntimeError(f"Unexpected output device {y.device}")
            if args.case == "preprocess":
                y = y.cpu()
            torch.musa.synchronize()
            return y

        if next(model.parameters()).device != device or device_inputs[0].device != device:
            raise RuntimeError("Input or parameter did not reach MUSA")
        # Timing includes the very first call, before correctness checks warm the arm.
        index = 0

        def runnable():
            nonlocal index
            infer(index)
            index = 1 - index

        timing = measure(runnable, args.warmup, args.runs)
        outputs = [infer(index) for index in (0, 1, 0)]
        observed = [output.float().cpu() for output in outputs]

    scores = []
    errors = []
    for candidate, expected in zip(observed, (gold[0], gold[1], gold[0])):
        expected = expected.flatten(1)
        candidate = candidate.flatten(1)
        if not torch.isfinite(candidate).all() or not torch.isfinite(expected).all():
            raise RuntimeError("Nonfinite output")
        scores.extend(torch.nn.functional.cosine_similarity(candidate, expected).tolist())
        errors.append((candidate - expected).abs().max().item())
    changed = not torch.equal(observed[0], observed[1])
    repeat = torch.equal(observed[0], observed[2])
    passed = min(scores) >= 0.999 and changed and repeat
    print(json.dumps({
        "config": vars(args), "device": str(device), "torch": torch.__version__,
        "torch_musa_module": torch_musa.__file__, "input_shape": shape,
        "dtypes": {
            "parameter": str(next(model.parameters()).dtype),
            "input": str(device_inputs[0].dtype),
            "output": str(outputs[0].dtype),
        },
        "timing": timing, "cosine_min": min(scores), "max_abs": max(errors),
        "changed_input": changed, "repeat_same_input": repeat, "parity_pass": passed,
        "peak_allocated_mib": torch.musa.max_memory_allocated() / (1024 * 1024),
    }), flush=True)
    time.sleep(args.observe_s)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
