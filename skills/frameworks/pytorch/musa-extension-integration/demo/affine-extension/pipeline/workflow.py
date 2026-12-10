import argparse

import torch


def make_inputs(variant):
    data = torch.arange(2 * (4 + variant), dtype=torch.float32).reshape(2, -1)
    return data.T, 0.75 + variant / 4, -1.25


def run(inputs, device):
    data, scale, bias = inputs
    if torch.device(device).type == "cuda":
        from . import _affine

        result = _affine.affine(data.to(device), scale, bias)
    elif device == "cpu":
        result = data.mul(scale).add(bias)
    else:
        raise ValueError("this pipeline accepts cpu or cuda")
    return {"affine": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variant", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    print(run(make_inputs(args.variant), args.device))
