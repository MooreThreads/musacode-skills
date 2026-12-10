import argparse

import torch
import torch.nn.functional as F


def make_inputs(variant):
    height, width = (7, 9) if variant == 0 else (9, 11)
    pixels = (torch.arange(3 * height * width) * (3 + variant) % 251).to(torch.uint8)
    return pixels.reshape(1, 3, height, width)


def run(image, device):
    pixels = image.to(torch.float32) / 255.0
    pixels = F.interpolate(pixels, size=(5, 7), mode="bilinear", align_corners=False)
    pixels = (pixels - 0.5) / 0.25
    if torch.device(device).type == "cuda":
        pixels = pixels.cuda()
    elif device != "cpu":
        raise ValueError("this script accepts cpu or cuda")
    weights = pixels.new_tensor([[1.0, 0.5, -0.5], [-1.0, 2.0, 0.25]])
    logits = pixels.mean(dim=(-2, -1)) @ weights.T
    return {"logits": logits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variant", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    print(run(make_inputs(args.variant), args.device))
