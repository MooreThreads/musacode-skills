#!/usr/bin/env python3
"""Check a saved embeddings response or a generated PCM16 WAV."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import wave


def embedding_metrics(path: Path) -> dict:
    response = json.loads(path.read_text(encoding="utf-8"))
    rows = response["data"]
    if len(rows) != 3 or any(type(row["index"]) is not int for row in rows):
        raise ValueError("Expected three indexed rows for anchor, related, unrelated")
    rows = sorted(rows, key=lambda row: row["index"])
    if [row["index"] for row in rows] != [0, 1, 2]:
        raise ValueError("Embedding indices must cover the three input positions exactly once")
    vectors = [row["embedding"] for row in rows]
    if any(not isinstance(vector, list) for vector in vectors):
        raise ValueError("Expected arrays of numbers")
    dimension = len(vectors[0])
    if dimension == 0 or any(len(vector) != dimension for vector in vectors):
        raise ValueError("Expected a consistent, nonzero dimension")

    unit_vectors = []
    for vector in vectors:
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in vector):
            raise ValueError("Embedding values must be finite numbers")
        norm = math.hypot(*vector)
        if norm == 0 or not math.isfinite(norm):
            raise ValueError("Embedding norm must be nonzero and finite")
        unit_vectors.append([value / norm for value in vector])
    anchor, related, unrelated = unit_vectors
    positive = math.fsum(left * right for left, right in zip(anchor, related))
    negative = math.fsum(left * right for left, right in zip(anchor, unrelated))
    return {"dimension": dimension, "cos_related": positive, "cos_unrelated": negative, "margin": positive - negative}


def wav_metrics(path: Path) -> dict:
    with wave.open(str(path), "rb") as audio:
        if audio.getsampwidth() != 2 or audio.getcomptype() != "NONE":
            raise ValueError("Expected uncompressed 16-bit PCM WAV")
        channels = audio.getnchannels()
        rate = audio.getframerate()
        remaining = audio.getnframes()
        duration = remaining / rate
        peak = count = sum_squares = clips = 0
        if remaining == 0:
            raise ValueError("WAV has no frames")
        while remaining:
            chunk_size = min(remaining, 8192)
            data = audio.readframes(chunk_size)
            if len(data) != chunk_size * channels * 2:
                raise ValueError("WAV data ends before the declared frame count")
            remaining -= chunk_size
            for (sample,) in struct.iter_unpack("<h", data):
                peak = max(peak, abs(sample))
                sum_squares += sample * sample
                clips += sample in (-32768, 32767)
                count += 1
    return {
        "sample_rate": rate, "channels": channels, "duration_s": duration, "samples": count,
        "rms": math.sqrt(sum_squares / count) / 32768, "peak": peak / 32768,
        "full_scale_samples": clips, "full_scale_fraction": clips / count,
    }


def finite_number(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise argparse.ArgumentTypeError("expected a finite number")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    embedding = modes.add_parser("embedding", help="Check anchor / related / unrelated ordering")
    embedding.add_argument("response", type=Path)
    embedding.add_argument("--min-margin", type=finite_number, default=0.0)
    wav = modes.add_parser("wav", help="Measure energy and full-scale fraction")
    wav.add_argument("file", type=Path)
    wav.add_argument("--min-rms", type=finite_number, required=True)
    wav.add_argument("--max-full-scale-fraction", type=finite_number, required=True)
    args = parser.parse_args()

    try:
        if args.mode == "embedding":
            if not 0 <= args.min_margin <= 2:
                parser.error("--min-margin must be between 0 and 2")
            metrics = embedding_metrics(args.response)
            passed = metrics["margin"] > 0 and metrics["margin"] >= args.min_margin
        else:
            if not 0 <= args.min_rms <= 1 or not 0 <= args.max_full_scale_fraction <= 1:
                parser.error("WAV thresholds must be between 0 and 1")
            metrics = wav_metrics(args.file)
            passed = (
                metrics["rms"] > 0
                and metrics["rms"] >= args.min_rms
                and metrics["full_scale_fraction"] <= args.max_full_scale_fraction
            )
    except (OSError, EOFError, KeyError, TypeError, ValueError, OverflowError, wave.Error) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}))
        return 1

    print(json.dumps({"passed": passed, **metrics}, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
