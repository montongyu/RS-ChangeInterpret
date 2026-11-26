from torch import nn


class AbsoluteDifference(nn.Module):
    def forward(self, f1, f2):
        return (f2 - f1).abs()
