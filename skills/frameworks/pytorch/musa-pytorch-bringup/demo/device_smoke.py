#!/usr/bin/env python3
"""Run a small known-result matmul on one visible MUSA device."""

import json

import torch
import torch_musa


def main() -> None:
    if not torch.musa.is_available() or torch.musa.device_count() != 1:
        raise SystemExit("Expose exactly one MUSA device before running this smoke probe")
    device = torch.device("musa:0")
    left = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
    right = torch.tensor([[2.0, 1.0], [0.0, -1.0]], dtype=torch.float32, device=device)
    result = left @ right
    torch.musa.synchronize()
    expected = [[2.0, -1.0], [6.0, -1.0]]
    actual = result.cpu().tolist()
    if result.device != device or actual != expected:
        raise SystemExit(f"Unexpected matmul output on {result.device}: {actual}")
    print(json.dumps({
        "device": str(result.device), "device_name": torch.musa.get_device_name(0),
        "torch": torch.__version__, "torch_musa_file": torch_musa.__file__, "result": actual,
    }))


if __name__ == "__main__":
    main()
