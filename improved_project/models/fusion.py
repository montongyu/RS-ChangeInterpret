import torch
from torch import nn


class AbsoluteDifference(nn.Module):
    def forward(self, f1, f2):
        return (f2 - f1).abs()


class DirectionalFusion(nn.Module):
    """方向感知双时相融合：[F1, F2, F2-F1, |F2-F1|] -> 1x1 Conv + GN + LeakyReLU（借鉴 CoDeRNet Sec. 3.2）。"""

    def __init__(self, in_channels, out_channels=None, mode='directional'):
        super().__init__()
        out_channels = out_channels or in_channels
        if mode not in ('abs_diff', 'directional'):
            raise ValueError(f'未知的融合模式: {mode}')
        self.mode = mode
        if mode == 'abs_diff':
            self.proj = (nn.Identity() if in_channels == out_channels else
                         nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False),
                                       nn.GroupNorm(min(8, out_channels), out_channels),
                                       nn.LeakyReLU(0.01, inplace=True)))
        else:
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels * 4, out_channels, 1, bias=False),
                nn.GroupNorm(min(8, out_channels), out_channels),
                nn.LeakyReLU(0.01, inplace=True),
            )

    def forward(self, f1, f2):
        if self.mode == 'abs_diff':
            return self.proj((f2 - f1).abs())
        diff = f2 - f1
        return self.proj(torch.cat([f1, f2, diff, diff.abs()], dim=1))
