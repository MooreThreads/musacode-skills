"""Finite FP32 clip on a MUSA Triton backend with a CPU oracle and device events."""

import json
import math
import os
import statistics

import torch
import torch_musa
import triton
import triton.language as tl


@triton.jit
def clip_kernel(x, y, n, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < n
    value = tl.load(x + index, mask=valid, other=0.0)
    value = tl.minimum(tl.maximum(value, -2.0), 2.0)
    tl.store(y + index, value, mask=valid)


def run(n, device):
    block = 256
    host = ((torch.arange(n, dtype=torch.int32) * 17) % 53 - 26).float() * 0.125
    expected = host.clamp(-2.0, 2.0)
    x = host.to(device)
    y = torch.empty_like(x)

    def launch():
        clip_kernel[(triton.cdiv(n, block),)](x, y, n, BLOCK=block)

    if n:
        launch()
        torch.musa.synchronize()
    actual = y.cpu()
    if y.device != device or not torch.isfinite(actual).all() or not torch.equal(expected, actual):
        raise RuntimeError(f"MUSA clip parity failed for n={n}")

    events_us = []
    if n:
        for _ in range(10):
            launch()
        torch.musa.synchronize()
        start = torch.musa.Event(enable_timing=True)
        stop = torch.musa.Event(enable_timing=True)
        for _ in range(5):
            start.record()
            for _ in range(50):
                launch()
            stop.record()
            stop.synchronize()
            us = start.elapsed_time(stop) * 1000 / 50
            if not math.isfinite(us) or us <= 0:
                raise RuntimeError(f"invalid device event duration: {us}")
            events_us.append(us)
    print(json.dumps({
        "device": str(y.device),
        "checked": n,
        "parity": True,
        "launches": 1 + 10 + 5 * 50 if n else 0,
        "event_us": events_us,
        "median_us": statistics.median(events_us) if events_us else None,
    }), flush=True)


def main():
    if os.environ.get("TRITON_INTERPRET", "0") != "0":
        raise RuntimeError("device smoke requires TRITON_INTERPRET=0")
    if torch.musa.device_count() != 1:
        raise RuntimeError("expose exactly one MUSA device")
    device = torch.device("musa:0")
    torch.musa.set_device(device)
    target = triton.runtime.driver.active.get_current_target()
    if target.backend not in {"musa", "mthreads"}:
        raise RuntimeError(f"expected a MUSA Triton backend, got {target}")
    print(f"torch={torch.__version__} torch_musa={torch_musa.__version__} "
          f"triton={triton.__version__} target={target} card={torch.musa.get_device_name(device)}",
          flush=True)
    for n in (0, 13, 259, 1048579):
        run(n, device)


if __name__ == "__main__":
    main()
