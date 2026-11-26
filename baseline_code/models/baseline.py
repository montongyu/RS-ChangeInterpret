import numpy as np
import torch
from torch import nn
from .encoder import SharedEncoder
from .fusion import AbsoluteDifference
from .detector import Detector
from .captioner import Captioner


class Baseline(nn.Module):
    def __init__(self, vocab_size, embedding_dim=256, hidden_dim=256, pretrained=False):
        super().__init__()
        self.encoder = SharedEncoder(pretrained)
        self.fusion = AbsoluteDifference()
        self.detector = Detector()
        self.captioner = Captioner(vocab_size, embedding_dim, hidden_dim)

    def encode_pair(self, t1, t2):
        if t1.shape != t2.shape:
            raise ValueError('T1/T2 形状必须相同')
        # 拼在 batch 维仅为一次共享权重计算；两时刻仍各自产生特征。
        # 同一组 BatchNorm 统计量还可避免 T1/T2 顺序影响 running stats。
        f1, f2 = self.encoder(torch.cat([t1, t2], dim=0)).chunk(2, dim=0)
        return self.fusion(f1, f2)

    def forward(self, t1, t2, input_tokens):
        features = self.encode_pair(t1, t2)
        return self.detector(features, t1.shape[-2:]), self.captioner(features, input_tokens)

    @torch.no_grad()
    def predict(self, t1, t2, vocab, max_length=40, threshold=0.5):
        if self.training:
            raise RuntimeError('推理前请先 model.eval()')
        features = self.encode_pair(t1, t2)
        probability = self.detector(features, t1.shape[-2:]).sigmoid()
        ids = self.captioner.greedy(features, vocab.start_id, vocab.end_id, max_length)
        return {'probabilities': probability, 'masks': probability.ge(threshold),
                'captions': [vocab.decode(row) for row in ids.tolist()], 'token_ids': ids}
