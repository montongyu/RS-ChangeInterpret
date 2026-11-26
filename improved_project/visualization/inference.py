"""模型真实加载与单样本推理引擎，同时支持 Baseline 与 ImprovedModel。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import image_tensor, binary_mask
from utils.checkpoint import load_for_inference
from utils.runtime import resolve_device


def discover_checkpoints():
    """自动搜索本地已有 Baseline / Improved 权重文件。"""
    workspace = PROJECT_ROOT.parent
    candidates = [
        ('Baseline (ResNet18 + GRU)', workspace / 'baseline_code/outputs/baseline_v1/best_overall.pt'),
        ('Baseline (本地目录)', PROJECT_ROOT / 'outputs/baseline_v1/best_overall.pt'),
        ('Improved (Transformer · 主模型)', PROJECT_ROOT / 'outputs/improved_transformer/best_overall.pt'),
        ('Improved (GRU)', PROJECT_ROOT / 'outputs/improved_gru/best_overall.pt'),
        ('Ablation 1 (方向感知+增强)', PROJECT_ROOT / 'outputs/ablation_1_directional/best_overall.pt'),
        ('Ablation 2 (nnU-Net+深监督)', PROJECT_ROOT / 'outputs/ablation_2_nnunet_ds/best_overall.pt'),
        ('Ablation 3 (视觉 Self-Attn)', PROJECT_ROOT / 'outputs/ablation_3_self_attn/best_overall.pt'),
    ]
    found = {}
    for label, path in candidates:
        if path.is_file():
            found[label] = str(path)
    return found


def discover_test_metrics():
    """汇总所有已完成的测试集 metrics.json，用于全局对比图与指标卡片。"""
    workspace = PROJECT_ROOT.parent
    candidates = [
        ('Baseline (ResNet18 + GRU)', workspace / 'baseline_code/outputs/baseline_v1/eval_test/metrics.json'),
        ('Baseline', PROJECT_ROOT / 'outputs/baseline_v1/eval_test/metrics.json'),
        ('Ablation 1 (+方向融合)', PROJECT_ROOT / 'outputs/ablation_1_directional/eval_test/metrics.json'),
        ('Ablation 2 (+nnU-Net/DS)', PROJECT_ROOT / 'outputs/ablation_2_nnunet_ds/eval_test/metrics.json'),
        ('Ablation 3 (+Self-Attn)', PROJECT_ROOT / 'outputs/ablation_3_self_attn/eval_test/metrics.json'),
        ('Improved (GRU)', PROJECT_ROOT / 'outputs/improved_gru/eval_test/metrics.json'),
        ('Improved (Transformer)', PROJECT_ROOT / 'outputs/improved_transformer/eval_test/metrics.json'),
    ]
    rows = []
    seen_paths = set()
    for label, path in candidates:
        if path.is_file() and str(path.resolve()) not in seen_paths:
            seen_paths.add(str(path.resolve()))
            data = json.loads(path.read_text(encoding='utf-8'))
            data['_label'] = label
            data['_dir'] = str(path.parent.parent)
            rows.append(data)
    return rows


def discover_samples():
    """优先加载完整 LEVIR-MCI 测试集；若本机未放 2.6GB 数据集，则自动加载已保存的 eval_test/samples 案例。"""
    workspace = PROJECT_ROOT.parent
    for data_root in [PROJECT_ROOT / 'data/LEVIR-MCI-dataset', workspace / 'baseline_code/data/LEVIR-MCI-dataset']:
        json_path = data_root / 'LevirCCcaptions.json'
        if json_path.is_file():
            raw = json.loads(json_path.read_text(encoding='utf-8'))
            samples = []
            for row in raw['images']:
                if row['split'] != 'test':
                    continue
                name = row['filename']
                samples.append({
                    'id': Path(name).stem,
                    'name': name,
                    't1': str(data_root / 'images/test/A' / name),
                    't2': str(data_root / 'images/test/B' / name),
                    'gt_mask': str(data_root / 'images/test/label' / name),
                    'references': [s.get('raw', ' '.join(s.get('tokens', []))).strip() for s in row['sentences']],
                    'source': 'full_dataset',
                })
            if samples:
                return samples, '完整 LEVIR-MCI 测试集 (1,929 组)'

    # 回退：扫描已保存的 eval_test/samples（无需完整数据集即可开箱演示！）
    sample_dirs = [
        PROJECT_ROOT / 'outputs/improved_transformer/eval_test/samples',
        PROJECT_ROOT / 'outputs/improved_gru/eval_test/samples',
        workspace / 'baseline_code/outputs/baseline_v1/eval_test/samples',
    ]
    for sdir in sample_dirs:
        if not sdir.is_dir():
            continue
        samples = []
        for sub in sorted(sdir.iterdir()):
            if not sub.is_dir():
                continue
            t1, t2, gt, cap_f = sub / 't1.png', sub / 't2.png', sub / 'gt_mask.png', sub / 'captions.json'
            if t1.is_file() and t2.is_file() and gt.is_file() and cap_f.is_file():
                meta = json.loads(cap_f.read_text(encoding='utf-8'))
                samples.append({
                    'id': sub.name,
                    'name': meta.get('name', sub.name + '.png'),
                    't1': str(t1),
                    't2': str(t2),
                    'gt_mask': str(gt),
                    'references': meta.get('references', []),
                    'source': 'saved_samples',
                })
        if samples:
            return samples, f'本地已保存测试集案例 ({len(samples)} 组)'
    return [], '未找到测试集样本'


def load_model_bundle(checkpoint_path, device_name='auto'):
    device = resolve_device(device_name)
    model, vocab, checkpoint = load_for_inference(checkpoint_path, device)
    return {
        'model': model,
        'vocab': vocab,
        'config': checkpoint['config'],
        'epoch': checkpoint.get('epoch', '?'),
        'device': device,
        'path': str(checkpoint_path),
    }


def load_gt_binary(gt_path, target_size=None):
    with Image.open(gt_path) as m:
        if target_size is not None and m.size != target_size:
            m = m.resize(target_size, Image.Resampling.NEAREST)
        arr = np.asarray(m)
        if arr.ndim == 3:
            arr = arr[..., 0]
        # 兼容 0/128/255 原始标注与已二值化的 0/255 图
        if np.isin(np.unique(arr), [0, 128, 255]).all():
            return (arr > 0).astype(np.uint8)
        return (arr > 127).astype(np.uint8)


@torch.no_grad()
def run_inference(bundle, t1_img, t2_img, threshold=0.5):
    model = bundle['model']
    vocab = bundle['vocab']
    config = bundle['config']
    device = bundle['device']

    orig_w, orig_h = t1_img.size
    if t2_img.size != (orig_w, orig_h):
        t2_img = t2_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR)

    t1_tensor = image_tensor(t1_img, config['image_size']).unsqueeze(0).to(device)
    t2_tensor = image_tensor(t2_img, config['image_size']).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    out = model.predict(t1_tensor, t2_tensor, vocab,
                        max_length=config.get('max_caption_length', 40),
                        threshold=threshold)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    prob = F.interpolate(out['probabilities'], size=(orig_h, orig_w), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
    mask = (prob >= threshold).astype(np.uint8)

    result = {
        'probability': prob,
        'mask': mask,
        'caption': out['captions'][0],
        'elapsed_ms': elapsed_ms,
        'model_type': config.get('model_type', 'baseline'),
        'caption_decoder': config.get('caption_decoder', 'gru'),
        'epoch': bundle['epoch'],
    }
    if 'class_masks' in out:
        cls_m = F.interpolate(out['class_masks'].unsqueeze(1).float(), size=(orig_h, orig_w), mode='nearest')[0, 0].long().cpu().numpy()
        result['class_mask'] = cls_m
    if 'attn_map' in out:
        attn = F.interpolate(out['attn_map'], size=(orig_h, orig_w), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        result['attn_map'] = attn
    if 'routing_mask' in out:
        rm = F.interpolate(out['routing_mask'], size=(orig_h, orig_w), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        result['routing_mask'] = rm
    return result
