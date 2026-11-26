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
    raise ValueError(f'未知的 model_type: {model_type}')
