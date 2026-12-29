"""Offline training-only augmentation. The external noise has no dependence on target audio."""

import torch


def add_noise(x, donors, step):
    # Draw stationary spectra from the lowest-power 100 ms of unrelated training crops.
    # Random phases avoid importing another speaker's words.
    b, n = x.shape
    frames = donors.unfold(-1, 1600, 800)
    idx = frames.square().mean(-1).argmin(1)
    noise = frames[torch.arange(len(frames), device=x.device), idx]
    spec = (
        torch.fft.rfft(noise * torch.hann_window(1600, device=x.device)).abs().square()
    )
    smooth = torch.nn.functional.avg_pool1d(spec[:, None], 21, 1, 10).sqrt()
    gain = torch.nn.functional.interpolate(
        smooth, size=n // 2 + 1, mode="linear", align_corners=True
    )[:, 0]
    gen = torch.Generator(device=x.device).manual_seed(840000 + step)
    z = torch.randn((b, n), generator=gen, device=x.device)
    color = torch.rand((b, 1), generator=gen, device=x.device)
    z = torch.fft.irfft(
        torch.fft.rfft(z) * (gain + 0.05 * gain.mean(-1, True) + 1e-8) ** color, n=n
    )
    # The scaling is independent of future speech and fixed for the entire training example.
    rms = 0.00008 * torch.exp(3.8 * torch.rand((b, 1), generator=gen, device=x.device))
    on = (torch.arange(b, device=x.device) < b // 2).float()[:, None]
    return x + on * rms * z / (z.square().mean(1, True) + 1.0e-12).sqrt()
