import torch
from torch import nn


class Criterion(nn.Module):
    def __init__(self, weight, keep=0.0):
        super().__init__()
        self.weight = weight
        self.keep = keep
        centers = 150 * 2 ** (torch.arange(15) / 3)
        freq = torch.arange(257) * 16000 / 512
        self.register_buffer(
            "bands",
            (
                (freq[:, None] >= centers / 2 ** (1 / 6))
                & (freq[:, None] < centers * 2 ** (1 / 6))
            ).float(),
        )
        self.register_buffer("hann", torch.hann_window(400))

    def features(self, x):
        z = torch.fft.rfft(x.unfold(1, 400, 200) * self.hann, 512, norm="ortho").abs()
        return (z.square() @ self.bands + 1e-7).sqrt()
