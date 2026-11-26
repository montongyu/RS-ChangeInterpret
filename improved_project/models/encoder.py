import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


def channel_exchange_pair(f1, f2):
    """零参数双时相半通道交换（借鉴 Changer / Change3D），提前对齐两时相光照与季节差异。"""
    half = f1.size(1) // 2
    out1 = torch.cat([f1[:, :half], f2[:, half:]], dim=1)
    out2 = torch.cat([f2[:, :half], f1[:, half:]], dim=1)
    return out1, out2


class SharedEncoder(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.out_channels = 512

    def forward(self, x):
        # [N,3,H,W] -> [N,512,ceil(H/32),ceil(W/32)]
        return self.features(x)


class MultiScaleSharedEncoder(nn.Module):
    """输出 ResNet18 四个阶段特征（1/4, 1/8, 1/16, 1/32），可选 Stage2/3 零参数通道交换。"""

    def __init__(self, pretrained=False, channel_exchange=False):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1  # 64,  1/4
        self.layer2 = backbone.layer2  # 128, 1/8
        self.layer3 = backbone.layer3  # 256, 1/16
        self.layer4 = backbone.layer4  # 512, 1/32
        self.stage_channels = (64, 128, 256, 512)
        self.channel_exchange = channel_exchange

    def forward_pair(self, t1, t2):
        # 拼在 batch 维一次过共享层，保证 BN 统计量不受 T1/T2 顺序影响
        x = self.stem(torch.cat([t1, t2], dim=0))
        x = self.layer1(x)
        f1_1, f2_1 = x.chunk(2, dim=0)

        x = self.layer2(x)
        f1_2, f2_2 = x.chunk(2, dim=0)
        if self.channel_exchange:
            e1, e2 = channel_exchange_pair(f1_2, f2_2)
            x = torch.cat([e1, e2], dim=0)

        x = self.layer3(x)
        f1_3, f2_3 = x.chunk(2, dim=0)
        if self.channel_exchange:
            e1, e2 = channel_exchange_pair(f1_3, f2_3)
            x = torch.cat([e1, e2], dim=0)

        x = self.layer4(x)
        f1_4, f2_4 = x.chunk(2, dim=0)
        return [(f1_1, f2_1), (f1_2, f2_2), (f1_3, f2_3), (f1_4, f2_4)]
