"""统一改进模型：支持全部消融开关（方向融合、通道交换、nnU-Net 解码+深监督+3类监督、CoDeR 路由、Self-Attention/Transformer）。"""
import torch
from torch import nn
from torch.nn import functional as F

from .encoder import MultiScaleSharedEncoder
from .fusion import DirectionalFusion
from .detector import Detector, NNUNetStyleDecoder
from .captioner import AttentionCaptioner
from .routing import CoDeRBlock
from utils.losses import detection_foreground_prob


class ImprovedModel(nn.Module):
    DECODER_CHANNELS = (64, 128, 256)
    MS_LEVEL_CHANNELS = {'d4': 64, 'd8': 128, 'd16': 256}

    def __init__(self, vocab_size, embedding_dim=256, hidden_dim=256, pretrained=False,
                 channel_exchange=True, fusion_mode='directional',
                 detector_type='nnunet', decoder_block='conv', num_classes=3, deep_supervision=True,
                 use_coder_routing=True, use_self_attn=True, mask_guided_attn=True,
                 semantic_prob_inject=False,
                 caption_decoder='gru', num_attn_layers=1, num_heads=4,
                 num_decoder_layers=2, dropout=0.1,
                 caption_multiscale=False, caption_ms_level='d8', caption_ms_grid=16,
                 caption_ms_detach=False):
        super().__init__()
        self.detector_type = detector_type
        self.num_classes = num_classes
        self.use_coder_routing = use_coder_routing
        self.mask_guided_attn = mask_guided_attn
        self.semantic_prob_inject = semantic_prob_inject
        self.caption_multiscale = caption_multiscale
        self.caption_ms_level = caption_ms_level
        self.caption_ms_detach = caption_ms_detach
        if caption_multiscale:
            if detector_type != 'nnunet':
                raise ValueError('caption_multiscale 需要 nnunet 解码器提供多级中间特征')
            if caption_ms_level not in self.MS_LEVEL_CHANNELS:
                raise ValueError(f'未知的 caption_ms_level: {caption_ms_level}，可选 {list(self.MS_LEVEL_CHANNELS)}')

        self.encoder = MultiScaleSharedEncoder(pretrained=pretrained, channel_exchange=channel_exchange)
        stage_channels = self.encoder.stage_channels  # (64, 128, 256, 512)
        self.fusions = nn.ModuleList([
            DirectionalFusion(ch, ch, mode=fusion_mode) for ch in stage_channels
        ])

        # 分支专属轻量投影接口（借鉴 CoDeRNet Sec. 3.3），仅在最深两层做非对称路由时分离空间
        if use_coder_routing:
            self.seg_proj_s2 = nn.Conv2d(stage_channels[1], stage_channels[1], 1)
            self.cap_proj_s2 = nn.Conv2d(stage_channels[1], stage_channels[1], 1)
            self.seg_proj_s4 = nn.Conv2d(stage_channels[3], stage_channels[3], 1)
            self.cap_proj_s4 = nn.Conv2d(stage_channels[3], stage_channels[3], 1)
            # 非对称双向 CoDeR：cap->seg 在高分辨率 1/8 (Stage 2)，seg->cap 在低分辨率 1/32 (Stage 4)
            self.coder_cap_to_seg = CoDeRBlock(stage_channels[1])
            self.coder_seg_to_cap = CoDeRBlock(stage_channels[3])

        if detector_type == 'nnunet':
            self.detector = NNUNetStyleDecoder(
                stage_channels=stage_channels, decoder_channels=self.DECODER_CHANNELS,
                num_classes=num_classes, deep_supervision=deep_supervision,
                decoder_block=decoder_block)
        elif detector_type == 'coarse':
            self.detector = Detector(channels=stage_channels[-1], num_classes=num_classes)
        else:
            raise ValueError(f'未知的 detector_type: {detector_type}')

        self.captioner = AttentionCaptioner(
            vocab_size=vocab_size, embedding_dim=embedding_dim, hidden_dim=hidden_dim,
            channels=stage_channels[-1], decoder_type=caption_decoder,
            use_self_attn=use_self_attn, mask_guided=mask_guided_attn,
            semantic_prob_inject=semantic_prob_inject,
            num_semantic_classes=num_classes if num_classes > 1 else 2,
            num_attn_layers=num_attn_layers, num_heads=num_heads,
            num_decoder_layers=num_decoder_layers, dropout=dropout,
            ms_channels=self.MS_LEVEL_CHANNELS[caption_ms_level] if caption_multiscale else None,
            ms_grid=caption_ms_grid)

    def encode_and_route(self, t1, t2):
        if t1.shape != t2.shape:
            raise ValueError('T1/T2 形状必须相同')
        pairs = self.encoder.forward_pair(t1, t2)
        fused = [fusion(f1, f2) for fusion, (f1, f2) in zip(self.fusions, pairs)]
        seg_feats = list(fused)
        cap_feat = fused[3]
        routing_info = {}
        if self.use_coder_routing:
            s2_seg = self.seg_proj_s2(fused[1])
            s2_cap = self.cap_proj_s2(fused[1])
            seg_feats[1], info_c2s = self.coder_cap_to_seg(s2_seg, s2_cap)

            s4_seg = self.seg_proj_s4(fused[3])
            s4_cap = self.cap_proj_s4(fused[3])
            cap_feat, info_s2c = self.coder_seg_to_cap(s4_cap, s4_seg)
            routing_info = {'cap_to_seg': info_c2s, 'seg_to_cap': info_s2c}
        return seg_feats, cap_feat, routing_info

    def run_detection(self, seg_feats, output_size):
        if self.detector_type == 'nnunet':
            return self.detector(seg_feats, output_size)
        return {'logits': self.detector(seg_feats[-1], output_size), 'aux': []}

    def _semantic_probs(self, det_out):
        logits = det_out['logits'] if isinstance(det_out, dict) else det_out
        if logits.size(1) > 1:
            return F.softmax(logits, dim=1)
        p = logits.sigmoid()
        return torch.cat([1.0 - p, p], dim=1)

    def _caption_ms_features(self, det_out):
        """取检测解码器的指定层级特征送入描述分支；caption_ms_detach=True 时阻断描述梯度回传检测解码器。"""
        if not self.caption_multiscale:
            return None
        feat = det_out['feats'][self.caption_ms_level]
        return feat.detach() if self.caption_ms_detach else feat

    def forward(self, t1, t2, input_tokens):
        seg_feats, cap_feat, _ = self.encode_and_route(t1, t2)
        det_out = self.run_detection(seg_feats, t1.shape[-2:])
        change_prob = detection_foreground_prob(det_out) if self.mask_guided_attn else None
        sem_probs = self._semantic_probs(det_out) if self.semantic_prob_inject else None
        caption_logits = self.captioner(cap_feat, input_tokens, change_prob=change_prob, semantic_probs=sem_probs,
                                        ms_features=self._caption_ms_features(det_out))
        return det_out, caption_logits

    @torch.no_grad()
    def predict(self, t1, t2, vocab, max_length=40, threshold=0.5, beam_size=1, length_penalty=0.6):
        if self.training:
            raise RuntimeError('推理前请先 model.eval()')
        seg_feats, cap_feat, routing_info = self.encode_and_route(t1, t2)
        det_out = self.run_detection(seg_feats, t1.shape[-2:])
        probability = detection_foreground_prob(det_out)
        guide_prob = probability if self.mask_guided_attn else None
        sem_probs = self._semantic_probs(det_out) if self.semantic_prob_inject else None
        ms_features = self._caption_ms_features(det_out)
        if beam_size > 1:
            ids = self.captioner.beam_search(
                cap_feat, vocab.start_id, vocab.end_id, max_length,
                beam_size=beam_size, length_penalty=length_penalty,
                change_prob=guide_prob, semantic_probs=sem_probs, ms_features=ms_features)
        else:
            ids = self.captioner.greedy(
                cap_feat, vocab.start_id, vocab.end_id, max_length,
                change_prob=guide_prob, semantic_probs=sem_probs, ms_features=ms_features)
        result = {
            'probabilities': probability,
            'masks': probability.ge(threshold),
            'captions': [vocab.decode(row) for row in ids.tolist()],
            'token_ids': ids,
        }
        if self.num_classes > 1:
            result['class_masks'] = det_out['logits'].argmax(dim=1)
        if getattr(self.captioner, '_last_attn_map', None) is not None:
            result['attn_map'] = F.interpolate(
                self.captioner._last_attn_map, size=t1.shape[-2:], mode='bilinear', align_corners=False)
        if 'seg_to_cap' in routing_info:
            result['routing_mask'] = F.interpolate(
                routing_info['seg_to_cap']['routing_mask'], size=t1.shape[-2:], mode='bilinear', align_corners=False)
        return result
