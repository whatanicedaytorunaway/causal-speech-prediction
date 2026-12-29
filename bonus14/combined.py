from forecast import *
from torch_pesq import PesqLoss


class Combined(Auditory):
    def __init__(self, bark, elc):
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
        return loss + 0.22 * p.mean(), elc
