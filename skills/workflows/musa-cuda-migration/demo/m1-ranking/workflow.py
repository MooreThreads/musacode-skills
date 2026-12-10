import argparse

import torch


def make_inputs(variant):
    scores = torch.tensor([[0.25, 4.0, -2.0, 1.75], [1.0, -1.0, 2.0, 0.0]])
    offsets = torch.tensor([0.0, -4.5, 5.5, -0.75]) * variant
    return (scores + offsets).T


def run(scores, device):
    if torch.device(device).type == "cuda":
        scores = scores.cuda()
        keep = torch.tensor([2, 0, 3], dtype=torch.long, device="cuda")
    elif device == "cpu":
        keep = torch.tensor([2, 0, 3], dtype=torch.long)
    else:
        raise ValueError("this script accepts cpu or cuda")
    filtered = torch.index_select(scores, 0, keep)
    values, positions = filtered.max(dim=0)
    return {"values": values, "indices": keep.gather(0, positions)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variant", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    print(run(make_inputs(args.variant), args.device))
