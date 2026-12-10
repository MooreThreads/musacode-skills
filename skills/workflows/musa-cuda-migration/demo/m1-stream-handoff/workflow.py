"""Synthetic two-stream telemetry check, with a sequential CPU reference."""

import argparse
import json

import torch


def make_inputs(variant):
    if variant == 0:
        return torch.tensor([[500, 2, 501, -3, 502], [600, -1, 601, 4, 602]],
                            dtype=torch.float32)
    if variant == 1:
        return torch.tensor([[700, 0, 701, -2, 702], [800, 3, 801, 5, 802],
                             [900, -4, 901, 1, 902]], dtype=torch.float32)
    raise ValueError(f"unknown variant: {variant}")


def summarize(centered):
    return {
        "energy": centered.square().sum(dim=1),
        "segment_flags": (centered < 0).any(dim=1),
    }


def accelerator_for(device):
    if device.type != "cuda":
        raise ValueError(f"unsupported device: {device}")
    return torch.cuda


def run(inputs, device):
    device = torch.device(device)
    if device.type == "cpu":
        return summarize(inputs[:, 1::2] - 1.0)

    accelerator = accelerator_for(device)
    caller = accelerator.current_stream(device)
    producer = accelerator.Stream(device=device)
    consumer = accelerator.Stream(device=device)
    with accelerator.stream(producer):
        base = inputs.to(device)
        view = base[:, 1::2]
        if view.is_contiguous() or view.storage_offset() != 1:
            raise ValueError("expected a strided view at nonzero offset")
        centered = view - 1.0
        ready = producer.record_event()

    consumer.wait_event(ready)
    with accelerator.stream(consumer):
        result = summarize(centered)
        done = consumer.record_event()

    # Return tensors ready for the original caller, which owns the host read.
    # Keep the producer allocations live until their final consumer finishes.
    done.synchronize()
    if accelerator.current_stream(device) != caller:
        raise RuntimeError("stream context did not restore the caller stream")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variant", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    result = run(make_inputs(args.variant), args.device)
    print(json.dumps({
        name: {"device": str(value.device), "values": value.cpu().tolist()}
        for name, value in result.items()
    }))


if __name__ == "__main__":
    main()
