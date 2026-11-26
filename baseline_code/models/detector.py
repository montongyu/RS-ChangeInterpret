from torch import nn
from torch.nn import functional as F


class Detector(nn.Module):
    def __init__(self, channels=512):
        super().__init__()
        self.coarse = nn.Sequential(nn.Conv2d(channels, 128, 3, padding=1),
                                    nn.GroupNorm(8, 128), nn.ReLU(inplace=True))
        self.refine = nn.Sequential(nn.Conv2d(128, 32, 3, padding=1),
                                    nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))

    def forward(self, features, output_size):
        x = self.coarse(features)
        x = F.interpolate(x, size=(max(1, output_size[0] // 4), max(1, output_size[1] // 4)),
                          mode='bilinear', align_corners=False)
        # 输出 [B,1,H,W] logits，BCEWithLogitsLoss 前不做 sigmoid。
        return F.interpolate(self.refine(x), size=output_size, mode='bilinear', align_corners=False)
