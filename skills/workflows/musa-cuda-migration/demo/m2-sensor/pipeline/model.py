import torch


class SensorScore(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.tensor([0.5, 1.0, -1.0]))
        self.weight = torch.nn.Parameter(torch.tensor([0.25, -0.5, 2.0]))

    def forward(self, samples):
        options = {"device": "cuda"} if samples.is_cuda else {}
        correction = torch.tensor([1.0, 0.0, -1.0], **options)
        score = (samples - self.center + correction) * self.weight
        return score.sum(dim=-1)
