"""Benchmark loopback /generate and optionally collect quality on the same service."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import threading
import time

from metrics import distribution


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--case", required=True, choices=("graph", "prefix", "chunk"))
    parser.add_argument("--mode", required=True, choices=("quality", "timing"))
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--timeout-s", type=int, default=60)
    parser.add_argument("--warmup-requests", type=int, help="timing warmup count (default: 2 per worker)")
    parser.add_argument("--quality-out", metavar="PATH", help="save a quality window after timing")
    parser.add_argument("--semantic-probes", type=Path, metavar="PATH",
                        help="check 1–2 short prompt/expected pairs in the quality window")
    args = parser.parse_args()
    if (
        not 1 <= args.port <= 65535
        or not 1 <= args.concurrency <= 16
        or not args.concurrency <= args.requests <= 128
        or not 2 <= args.output_tokens <= 128
        or args.timeout_s <= 0
    ):
        parser.error("Use a valid port, 1–16 workers, at most 128 requests and 2–128 output tokens")
    if args.warmup_requests is not None:
        if args.mode != "timing" or not 0 <= args.warmup_requests <= 128:
            parser.error("--warmup-requests requires timing mode and a count of 0–128")
    elif args.mode == "timing":
        args.warmup_requests = args.concurrency * 2
    if args.quality_out is not None and args.mode != "timing":
        parser.error("--quality-out requires timing mode")
    probes = []
    if args.semantic_probes is not None:
        if args.quality_out is None:
            parser.error("--semantic-probes requires --quality-out")
        try:
            probes = json.loads(args.semantic_probes.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(f"cannot read --semantic-probes: {error}")
        if not isinstance(probes, list) or not 1 <= len(probes) <= 2 or any(
            not isinstance(probe, dict)
            or not all(isinstance(probe.get(key), str) and probe[key].strip() for key in ("prompt", "expected"))
            for probe in probes
        ):
            parser.error("--semantic-probes must contain 1–2 objects with nonempty prompt and expected strings")
    return args, probes


def prompt(case, request_id):
    sentence = "A researcher counts the number of leaves in the garden. "
    if case == "prefix":
        prefix = sentence * 48
        return f"{prefix}\nQuestion {request_id}: What is being counted?"
    if case == "chunk":
        prefix = sentence * (180 if request_id % 2 else 12)
        return f"Question {request_id}: {prefix}\nWhat is being counted?"
    return f"Question {request_id}: {sentence * 16}\nWhat is being counted?"


def post_generate(conn, body, label):
    conn.request("POST", "/generate", body=body, headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(f"{label}: HTTP {response.status}: {response.read(512)!r}")
    return response


def request(conn, args, request_id):
    is_quality = args.mode == "quality"
    body = json.dumps({
        "text": prompt(args.case, request_id),
        "stream": not is_quality,
        "return_logprob": is_quality,
        "sampling_params": {
            "temperature": 0, "ignore_eos": True, "max_new_tokens": args.output_tokens,
        },
    }).encode()
    sent = time.perf_counter_ns()
    response = post_generate(conn, body, f"Request {request_id}")

    if is_quality:
        payload = json.load(response)
        meta = payload["meta_info"]
        token_ids = [record[1] for record in meta["output_token_logprobs"]]
        output = payload["text"]
        finish = meta["finish_reason"]
        if len(token_ids) != args.output_tokens or not output.strip() or not finish:
            raise RuntimeError(f"Request {request_id}: incomplete quality output")
        return {"id": request_id, "token_ids": token_ids, "text": output, "finish_reason": finish}

    first_time = last_time = None
    first_count = count = 0
    finish = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        meta = json.loads(data)["meta_info"]
        new_count = meta["completion_tokens"]
        if new_count < count:
            raise RuntimeError(f"Request {request_id}: completion count decreased")
        if new_count > count:
            last_time = time.perf_counter_ns()
            if first_time is None:
                first_time = last_time
                first_count = new_count
        count = new_count
        if meta.get("finish_reason"):
            finish = meta["finish_reason"]

    response.read()
    if count != args.output_tokens or first_time is None or not finish:
        raise RuntimeError(f"Request {request_id}: incomplete streamed output ({count} tokens)")
    return {
        "id": request_id,
        "tokens": count,
        "first_frame_tokens": first_count,
        "ttft_ms": (first_time - sent) / 1e6,
        "tpot_ms": (last_time - first_time) / (count - first_count) / 1e6 if count > first_count else None,
        "e2e_ms": (time.perf_counter_ns() - sent) / 1e6,
    }


def run_window(args, request_ids):
    workers = min(len(request_ids), args.concurrency)
    gate = threading.Barrier(workers + 1, timeout=args.timeout_s)

    def lane(ids):
        # HTTPConnection opens a direct socket without consulting proxy variables.
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=args.timeout_s)
        try:
            gate.wait()
            return [request(conn, args, request_id) for request_id in ids]
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(lane, request_ids[index::workers]) for index in range(workers)]
        start = time.perf_counter_ns()
        gate.wait()
        rows = [row for job in jobs for row in job.result()]
        elapsed = (time.perf_counter_ns() - start) / 1e9
    return sorted(rows, key=lambda row: row["id"]), elapsed


def check_semantics(args, probes):
    results = []
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=args.timeout_s)
    try:
        for index, probe in enumerate(probes, 1):
            body = json.dumps({
                "text": probe["prompt"],
                "stream": False,
                "sampling_params": {"temperature": 0, "max_new_tokens": 16},
            }).encode()
            payload = json.load(post_generate(conn, body, f"Semantic probe {index}"))
            text = payload["text"].strip()
            expected = probe["expected"].strip()
            results.append({"id": index, "expected": expected, "text": text, "passed": text == expected})
    finally:
        conn.close()
    return results


def main():
    args, probes = parse_args()
    config = vars(args).copy()
    quality_out = config.pop("quality_out")
    config.pop("semantic_probes")
    request_ids = list(range(args.requests))
    if args.warmup_requests:
        run_window(args, list(range(-args.warmup_requests, 0)))
    rows, elapsed = run_window(args, request_ids)
    result = {"config": config, "requests": rows}
    if args.mode == "timing":
        valid_tpot = [row["tpot_ms"] for row in rows if row["tpot_ms"] is not None]
        result.update({
            "window_s": elapsed,
            "ttft_ms": distribution([row["ttft_ms"] for row in rows]),
            "tpot_ms": distribution(valid_tpot) if valid_tpot else None,
            "e2e_ms": distribution([row["e2e_ms"] for row in rows]),
            "output_tok_s": sum(row["tokens"] for row in rows) / elapsed,
        })
    print(json.dumps(result, ensure_ascii=False), flush=True)

    if quality_out is not None:
        quality_config = config | {"mode": "quality", "warmup_requests": None}
        quality_args = argparse.Namespace(**quality_config)
        quality_rows, _ = run_window(quality_args, request_ids)
        quality = {"config": quality_config, "requests": quality_rows}
        if probes:
            quality["semantic_checks"] = check_semantics(args, probes)
        with open(quality_out, "w", encoding="utf-8") as output:
            json.dump(quality, output, ensure_ascii=False)
            output.write("\n")
        if probes and not all(check["passed"] for check in quality["semantic_checks"]):
            raise SystemExit("semantic probe failed; see quality JSON")


if __name__ == "__main__":
    main()
