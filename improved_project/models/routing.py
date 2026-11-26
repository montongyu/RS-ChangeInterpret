"""置信度分解路由模块 CoDeR（借鉴 CoDeRNet Sec. 3.4: M = (1 - C_t) * C_s）。"""
from torch import nn


class CoDeRBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.est_target = nn.Conv2d(channels, 1, kernel_size=1)
        self.est_source = nn.Conv2d(channels, 1, kernel_size=1)
        self.adapter = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, target_feat, source_feat):
        c_t = self.est_target(target_feat).sigmoid()  # 接收方自身充分度 [B, 1, H, W]
        c_s = self.est_source(source_feat).sigmoid()  # 发送方证据可靠性 [B, 1, H, W]
        routing_mask = (1.0 - c_t) * c_s              # 软合取路由掩码 [B, 1, H, W]
        updated = target_feat + routing_mask * self.adapter(source_feat)
        return updated, {'c_target': c_t, 'c_source': c_s, 'routing_mask': routing_mask}
