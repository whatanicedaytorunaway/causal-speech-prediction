import torch
from torch_pesq import PesqLoss

from waveform.training.models.forecast import Auditory


class PerceptualLoss(Auditory):
    def __init__(self, bark, elc, *, proxy_weight):
        self.proxy_weight = proxy_weight
        super().__init__(bark, elc)
        self.proxy = PesqLoss(1.0, sample_rate=16000).requires_grad_(False)

    def forward(self, y, t):
        loss, elc = super().forward(y, t)
        d = self.proxy.pre_filter.device
        # Tiny shared floor avoids undefined divisions in silent segments.
        floor = 1.0e-7 * torch.sin(torch.arange(t.shape[-1], device=t.device) * 0.171)
        ref = (t + floor).to(d)
        deg = (y + floor).to(d)
        p = self.proxy(ref, deg).float().to(t.device)
        return loss + self.proxy_weight * p.mean(), elc
