import torch
from torch import nn
from torch.nn import functional as F


class Detector(nn.Module):
    def __init__(self, channels=512, num_classes=1):
        super().__init__()
        self.coarse = nn.Sequential(nn.Conv2d(channels, 128, 3, padding=1),
                                    nn.GroupNorm(8, 128), nn.ReLU(inplace=True))
        self.refine = nn.Sequential(nn.Conv2d(128, 32, 3, padding=1),
                                    nn.ReLU(inplace=True), nn.Conv2d(32, num_classes, 1))

    def forward(self, features, output_size):
        x = self.coarse(features)
        x = F.interpolate(x, size=(max(1, output_size[0] // 4), max(1, output_size[1] // 4)),
                          mode='bilinear', align_corners=False)
        # 输出 [B,num_classes,H,W] logits，损失函数前不做 sigmoid/softmax。
        return F.interpolate(self.refine(x), size=output_size, mode='bilinear', align_corners=False)


class ConvBlock(nn.Module):
    """nnU-Net 风格双卷积解码块：3x3 Conv + GroupNorm + LeakyReLU(0.01) x2。"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        groups = min(8, out_ch)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class HAAMBlock(nn.Module):
    """混合自适应注意力解码块（借鉴 AAU-Net）：多尺度通道自适应选择 + 空间自适应门控。"""

    def __init__(self, in_ch, out_ch, reduction=4):
        super().__init__()
        groups = min(8, out_ch)
        mid_ch = max(8, out_ch // reduction)
        # 1. 通道自适应块：3x3 标准卷积 + 3x3 空洞卷积(dilation=2) 动态加权
        self.ch_branch1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.ch_branch2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.ch_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, mid_ch, 1, bias=False),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(mid_ch, out_ch, 1),
            nn.Sigmoid(),
        )
        # 2. 空间自适应块：1x1 局部点特征 + 3x3 邻域特征 空间门控融合
        self.sp_branch1 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.sp_branch2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.sp_gate = nn.Sequential(
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_ch, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b1 = self.ch_branch1(x)
        b2 = self.ch_branch2(x)
        w_c = self.ch_gate(b1 + b2)
        out_c = w_c * b1 + (1.0 - w_c) * b2

        s1 = self.sp_branch1(out_c)
        s2 = self.sp_branch2(out_c)
        w_s = self.sp_gate(s1 + s2)
        return w_s * s1 + (1.0 - w_s) * s2


class NNUNetStyleDecoder(nn.Module):
    """4 级跳跃连接 + nnU-Net 风格解码块（可选 conv 或 haam）+ 训练期多尺度深监督（1/4, 1/8 辅助头）。"""

    def __init__(self, stage_channels=(64, 128, 256, 512), decoder_channels=(64, 128, 256),
                 num_classes=1, deep_supervision=True, decoder_block='conv'):
        super().__init__()
        if decoder_block not in ('conv', 'haam'):
            raise ValueError(f'未知的 decoder_block: {decoder_block}，可选 conv 或 haam')
        block_cls = HAAMBlock if decoder_block == 'haam' else ConvBlock
        c1, c2, c3, c4 = stage_channels
        d1, d2, d3 = decoder_channels
        self.deep_supervision = deep_supervision
        self.dec3 = block_cls(c4 + c3, d3)  # 1/16
        self.dec2 = block_cls(d3 + c2, d2)  # 1/8
        self.dec1 = block_cls(d2 + c1, d1)  # 1/4
        self.final_refine = nn.Sequential(
            nn.Conv2d(d1, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(32, num_classes, 1),
        )
        if deep_supervision:
            self.aux_head_1_4 = nn.Conv2d(d1, num_classes, 1)
            self.aux_head_1_8 = nn.Conv2d(d2, num_classes, 1)

    def forward(self, multi_scale_feats, output_size):
        f1, f2, f3, f4 = multi_scale_feats
        x = F.interpolate(f4, size=f3.shape[-2:], mode='bilinear', align_corners=False)
        x3 = self.dec3(torch.cat([x, f3], dim=1))

        x = F.interpolate(x3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        x2 = self.dec2(torch.cat([x, f2], dim=1))

        x = F.interpolate(x2, size=f1.shape[-2:], mode='bilinear', align_corners=False)
        x1 = self.dec1(torch.cat([x, f1], dim=1))

        up = F.interpolate(x1, size=output_size, mode='bilinear', align_corners=False)
        main_logits = self.final_refine(up)
        # feats：解码器各级中间特征，供描述分支做多尺度跨任务交互（d16: 1/16, d8: 1/8, d4: 1/4）
        feats = {'d16': x3, 'd8': x2, 'd4': x1}
        if self.deep_supervision and self.training:
            return {'logits': main_logits, 'aux': [self.aux_head_1_4(x1), self.aux_head_1_8(x2)], 'feats': feats}
        return {'logits': main_logits, 'aux': [], 'feats': feats}
