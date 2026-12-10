import argparse

import torch

from .model import SensorScore


def make_inputs(variant):
    return torch.arange((2 + variant) * 3, dtype=torch.float32).reshape(-1, 3) / 4


def run(samples, device):
    model = SensorScore().eval()
    if torch.device(device).type == "cuda":
        model, samples = model.cuda(), samples.cuda()
    elif device != "cpu":
        raise ValueError("this service accepts cpu or cuda")
    with torch.inference_mode():
        scores = model(samples)
    return {"scores": scores, "alerts": scores > 2.0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variant", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    print(run(make_inputs(args.variant), args.device))
