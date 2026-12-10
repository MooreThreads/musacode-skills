import argparse
from contextlib import nullcontext

import torch


def make_inputs(variant):
    x = torch.arange(24, dtype=torch.float32).reshape(3, 8) / 16 - variant / 4
    weights = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 8 - 1
    return x, weights


def run(inputs, device):
    x, weights = inputs
    amp = nullcontext()
    if torch.device(device).type == "cuda":
        x, weights = x.cuda(), weights.cuda()
        amp = torch.autocast("cuda", dtype=torch.float16)
    elif device != "cpu":
        raise ValueError("this script accepts cpu or cuda")
    with torch.inference_mode(), amp:
        projected = x @ weights.T
    return {"projected": projected, "checksum": projected.float().sum()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variant", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    print(run(make_inputs(args.variant), args.device))
