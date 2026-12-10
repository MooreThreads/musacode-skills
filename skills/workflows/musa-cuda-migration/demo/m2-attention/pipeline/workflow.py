import argparse

import torch

from .attention import attend


def make_inputs(variant):
    length = 4 + variant
    base = torch.arange(length * 8, dtype=torch.float32).reshape(1, 1, length, 8)
    query = (base % 13 - 6) / 8
    key = (base % 7 - 3) / 8
    value = (base % 17 - 8) / 8
    mask = torch.ones(length, length, dtype=torch.bool).tril()
    return query, key, value, mask


def run(inputs, device):
    target = torch.device(device)
    if target.type == "cuda":
        query, key, value, mask = (x.to(device) for x in inputs)
        result = attend(query.half(), key.half(), value.half(), mask).float()
    elif target.type == "cpu":
        result = attend(*inputs)
    else:
        raise ValueError("this pipeline accepts cpu or cuda")
    return {"attention": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variant", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    print(run(make_inputs(args.variant), args.device))
