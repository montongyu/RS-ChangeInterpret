import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    config.setdefault('model_type', 'baseline')
    config.setdefault('scheduler', 'none')
    config.setdefault('min_lr', 1e-6)
    config.setdefault('overall_iou_weight', 0.5)
    config.setdefault('geometric_aug', False)
    config.setdefault('detection_loss', 'bce')
    config.setdefault('loss_norm', 'none')
    config.setdefault('label_smoothing', 0.0)
    config.setdefault('optimizer', 'adam')
    config.setdefault('beam_size', 1)
    config.setdefault('length_penalty', 0.6)
    config.setdefault('fixed_unchanged_caption', False)
    config.setdefault('hard_gate_pixels', 0)
    config.setdefault('hard_gate_caption', 'the scene is the same as before')
    # per_sample 为旧实现（复现已有实验）；新实验推荐 batch_fg，详见 utils/losses.py
    config.setdefault('dice_mode', 'per_sample')
    if config['dice_mode'] not in ('per_sample', 'batch_fg'):
        raise ValueError(f'不支持的 dice_mode: {config["dice_mode"]}，可选 per_sample 或 batch_fg')
    for key in ('batch_size', 'epochs', 'max_caption_length', 'torch_threads'):
        if config[key] < 1:
            raise ValueError(f'{key} 必须为正数')
    if config['num_workers'] < 0 or not 0 < config['mask_threshold'] < 1:
        raise ValueError('num_workers >= 0，预测阈值必须在 (0,1)')
    if config['learning_rate'] <= 0 or config['caption_weight'] < 0 or config['min_lr'] < 0:
        raise ValueError('learning_rate > 0，caption_weight >= 0，min_lr >= 0')
    if config['scheduler'] not in ('none', 'cosine'):
        raise ValueError(f'不支持的 scheduler: {config["scheduler"]}，可选 none 或 cosine')
    if not 0.0 <= config['overall_iou_weight'] <= 1.0:
        raise ValueError('overall_iou_weight 必须在 [0, 1]')
    return config


def setup_runtime(config):
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.set_num_threads(config.get('torch_threads', 4))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return resolve_device(config['device'])


def resolve_device(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('指定了 CUDA，但当前 PyTorch 无可用 CUDA；请使用 --device cpu')
    return device


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def build_model(config, vocab, initialize_pretrained=False):
    model_type = config.get('model_type', 'baseline')
    if model_type == 'baseline':
        from models import Baseline
        # 加载 checkpoint 时不触发预训练权重下载。
        return Baseline(len(vocab), config['embedding_dim'], config['hidden_dim'], initialize_pretrained)
    if model_type == 'improved':
        from models import ImprovedModel
        return ImprovedModel(
            vocab_size=len(vocab),
            embedding_dim=config['embedding_dim'],
            hidden_dim=config['hidden_dim'],
            pretrained=initialize_pretrained,
            channel_exchange=config.get('channel_exchange', True),
            fusion_mode=config.get('fusion_mode', 'directional'),
            detector_type=config.get('detector_type', 'nnunet'),
            decoder_block=config.get('decoder_block', 'conv'),
            num_classes=config.get('num_classes', 3),
            deep_supervision=config.get('deep_supervision', True),
            use_coder_routing=config.get('use_coder_routing', True),
            use_self_attn=config.get('use_self_attn', True),
            mask_guided_attn=config.get('mask_guided_attn', True),
            semantic_prob_inject=config.get('semantic_prob_inject', False),
            caption_decoder=config.get('caption_decoder', 'gru'),
            num_attn_layers=config.get('num_attn_layers', 1),
            num_heads=config.get('num_heads', 4),
            num_decoder_layers=config.get('num_decoder_layers', 2),
            dropout=config.get('dropout', 0.1),
            caption_multiscale=config.get('caption_multiscale', False),
            caption_ms_level=config.get('caption_ms_level', 'd8'),
            caption_ms_grid=config.get('caption_ms_grid', 16),
            caption_ms_detach=config.get('caption_ms_detach', False),
        )
    raise ValueError(f'未知的 model_type: {model_type}')
