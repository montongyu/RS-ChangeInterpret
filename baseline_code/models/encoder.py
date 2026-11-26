import numpy as np
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


class SharedEncoder(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.out_channels = 512

    def forward(self, x):
        # [N,3,H,W] -> [N,512,ceil(H/32),ceil(W/32)]
        return self.features(x)
