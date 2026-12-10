"""Deterministic single-card fixtures. No downloads or file writes."""
import argparse
import json


def overflow(torch, device):
    values = [256.0, 2.0]
    half = torch.tensor(values, dtype=torch.float16, device=device)
    squared = half.square()
    result = squared / squared.sum()
    wide = half.float().square()
    return {
        "device": str(result.device),
        "input": values,
        "square_inf": int(squared.isinf().sum().item()),
        "output_nan": int(result.isnan().sum().item()),
        "fp32_control": (wide / wide.sum()).tolist(),
    }


def stale(torch, device):
    source = torch.zeros(3, device=device)
    cached = source.clone()
    first = cached.sum()
    source.copy_(torch.tensor([1.0, 2.0, 3.0], device=device))
    return {
        "device": str(first.device),
        "round1_output": first.item(),
        "round2_source": source.tolist(),
        "round2_snapshot": cached.tolist(),
        "round2_output": cached.sum().item(),
        "round2_refreshed": source.clone().sum().item(),
    }


def axis(torch, device):
    logits = torch.tensor([[1.0, 4.0, 0.0], [3.0, -1.0, 2.0]], device=device)
    axis0_ids = logits.argmax(dim=0)
    return {
        "device": str(axis0_ids.device),
        "logits": logits.tolist(),
        "axis0_ids": axis0_ids.tolist(),
        "axis1_ids": logits.argmax(dim=1).tolist(),
    }


def main():
    fixtures = {"overflow": overflow, "stale": stale, "axis": axis}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=fixtures)
    parser.add_argument("--device", choices=["cpu", "musa:0"], required=True)
    args = parser.parse_args()

    import torch

    result = {"fixture": args.fixture}
    if args.device == "musa:0":
        import torch_musa

        if not torch.musa.is_available() or torch.musa.device_count() != 1:
            raise SystemExit("Expected exactly one visible MUSA device")
        result["visible_count"] = torch.musa.device_count()
        result["card"] = torch.musa.get_device_name(0)

    result.update(fixtures[args.fixture](torch, args.device))
    if result["device"] != args.device:
        raise SystemExit(f'Unexpected result device: {result["device"]}')
    if args.device == "musa:0":
        torch.musa.synchronize()
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
