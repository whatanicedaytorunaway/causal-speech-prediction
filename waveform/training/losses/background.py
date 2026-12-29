import torch
from torch.nn import functional as F


def auxiliary(x):
    win = torch.hann_window(512, device=x.device)
    z = torch.stft(x, 512, 128, window=win, return_complex=True)
    power = z.abs().square()
    smoothed = F.avg_pool1d(power, 5, 1, 2, count_include_pad=False)
    floor = smoothed.sort(dim=-1).values[:, :, : max(1, z.size(-1) // 8)].mean(-1, True)
    g = (1 - 1.2 * floor / (0.6 * smoothed + 0.4 * power + 1e-9)).clamp(0.1, 1).sqrt()
    return torch.istft(z * g, 512, 128, window=win, length=x.size(1))
