"""Shared measurement helpers for the small inference examples."""

import math
import statistics
import time


def distribution(samples):
    ordered = sorted(samples)
    return {
        "p50": statistics.median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "count": len(ordered),
    }


def measure(run, warmup, runs):
    start = time.perf_counter_ns()
    run()
    first_ms = (time.perf_counter_ns() - start) / 1e6
    for _ in range(warmup):
        run()

    samples = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        run()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {"first_ms": first_ms, "steady_ms": distribution(samples), "samples_ms": samples}
