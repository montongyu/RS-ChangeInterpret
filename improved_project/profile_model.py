"""模型复杂度与训练成本统计：参数量（分模块）、FLOPs、推理延迟、单步训练耗时与显存。

对应任务书方向 6/8：「Params / FLOPs / Inference Time 与 IoU / BLEU 之间的权衡」以及
「Caption Decoder 的描述质量、参数量和训练成本」。

用法示例：
  # 统计默认的一组配置（随机初始化权重即可，复杂度与权重无关）
  python profile_model.py --device cuda
  # 指定配置 / checkpoint
  python profile_model.py --configs configs/improved.yaml configs/improved_transformer.yaml --device cuda
  python profile_model.py --checkpoints outputs/improved_transformer/best_overall.pt --device cuda

说明：
  * FLOPs 使用 torch.utils.flop_counter.FlopCounterMode 在 CPU 上统计一次 teacher-forcing 前向
    （1 对 256x256 图像 + 长度为 --caption-tokens 的描述），1 次乘加记 2 FLOPs，同时给出 GMACs。
    在 CPU 上统计是为了让 GRU 被分解为矩阵乘后计入（CUDA 的 cuDNN RNN 内核无法被计数）。
  * 推理延迟为 batch=1 的端到端 model.predict（检测 + 自回归描述），描述固定解码
    --decode-steps 步（屏蔽 END），使 GRU / Transformer 在相同长度下可比。
  * 训练耗时为随机数据上 forward + loss + backward + AdamW step 的平均时间，不含数据读取；
    「估计每轮时间」= ceil(--train-samples / batch) x 单步耗时。
"""
import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np  # noqa: F401  先加载 NumPy，避免 Anaconda OpenMP 加载顺序冲突
import torch
from torch.nn import functional as F

from utils.runtime import load_config, build_model, resolve_device, write_json
from utils.checkpoint import read_checkpoint
from utils.losses import compute_detection_loss, combine_multitask_loss

DEFAULT_CONFIGS = [
    'configs/baseline.yaml',
    'configs/ablation_1_directional.yaml',
    'configs/ablation_2_nnunet_ds.yaml',
    'configs/ablation_3_self_attn.yaml',
    'configs/improved.yaml',
    'configs/improved_transformer.yaml',
    'configs/improved_transformer_dicefix_mscap.yaml',
]
CAPTION_DECODER_PREFIXES = ('captioner.embedding', 'captioner.gru', 'captioner.transformer',
                            'captioner.emb_to_hidden', 'captioner.pos_embed_1d', 'captioner.out_norm',
                            'captioner.output')


class _ProfileVocab:
    """仅用于计时的最小词表：END 设为不可能出现的 id，保证固定解码步数。"""

    def __init__(self, size):
        self.size = size
        self.pad_id, self.start_id, self.end_id, self.unk_id = 0, 1, -1, 3

    def __len__(self):
        return self.size

    def decode(self, ids):
        return ' '.join(str(i) for i in ids)


def _count(params):
    return sum(p.numel() for p in params)


def param_breakdown(model):
    groups = {}
    for name, module in model.named_children():
        key = 'routing' if name.startswith(('seg_proj', 'cap_proj', 'coder_')) else name
        groups[key] = groups.get(key, 0) + _count(module.parameters())
    named = dict(model.named_parameters())
    cap_dec = sum(p.numel() for n, p in named.items() if n.startswith(CAPTION_DECODER_PREFIXES))
    cap_total = groups.get('captioner', 0)
    return {
        'total': _count(model.parameters()),
        'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'groups': groups,
        'captioner_visual': cap_total - cap_dec,
        'captioner_decoder': cap_dec,
    }


def count_flops(model, image_size, caption_tokens, vocab_size):
    from torch.utils.flop_counter import FlopCounterMode
    cpu_model = copy.deepcopy(model).cpu().eval()
    t1 = torch.randn(1, 3, image_size, image_size)
    t2 = torch.randn(1, 3, image_size, image_size)
    tokens = torch.randint(4, max(5, vocab_size), (1, caption_tokens))
    tokens[:, 0] = 1
    counter = FlopCounterMode(display=False, depth=1)
    # 保持 autograd 开启：避免 nn.MultiheadAttention 在 no_grad 下走融合快速路径而漏计 FLOPs
    with torch.enable_grad(), counter:
        cpu_model(t1, t2, tokens)
    total = counter.get_total_flops()
    by_module = {}
    try:
        for name, ops in counter.get_flop_counts().items():
            parts = name.split('.')
            if len(parts) == 2:
                by_module[parts[1]] = by_module.get(parts[1], 0) + sum(ops.values())
    except Exception:  # 不同 torch 版本的层级命名可能不同，分模块统计失败时只给总量
        by_module = {}
    return total, by_module


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def measure_latency(model, device, image_size, vocab_size, decode_steps, beam_size, warmup, iters):
    model.eval()
    vocab = _ProfileVocab(vocab_size)
    t1 = torch.randn(1, 3, image_size, image_size, device=device)
    t2 = torch.randn(1, 3, image_size, image_size, device=device)
    kwargs = {'max_length': decode_steps}
    if beam_size > 1 and 'beam_size' in model.predict.__code__.co_varnames:
        kwargs['beam_size'] = beam_size
    times = []
    with torch.no_grad():
        for i in range(warmup + iters):
            _sync(device)
            start = time.perf_counter()
            model.predict(t1, t2, vocab, **kwargs)
            _sync(device)
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(times)), float(np.mean(times))


def measure_train_step(model, config, device, image_size, vocab_size, batch_size, caption_tokens, warmup, iters):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    g = torch.Generator().manual_seed(0)
    t1 = torch.randn(batch_size, 3, image_size, image_size, generator=g).to(device)
    t2 = torch.randn(batch_size, 3, image_size, image_size, generator=g).to(device)
    mask_cls = torch.randint(0, 3, (batch_size, image_size, image_size), generator=g).to(device)
    tokens = torch.randint(4, max(5, vocab_size), (batch_size, caption_tokens), generator=g).to(device)
    tokens[:, 0] = 1
    batch = {'mask': (mask_cls > 0).float().unsqueeze(1), 'mask_cls': mask_cls, 'tokens': tokens}
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for i in range(warmup + iters):
        _sync(device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        det_out, cap_logits = model(t1, t2, tokens[:, :-1])
        det_loss = compute_detection_loss(det_out, batch, loss_type=config.get('detection_loss', 'bce'),
                                          dice_mode=config.get('dice_mode', 'per_sample'))
        cap_loss = F.cross_entropy(cap_logits.reshape(-1, cap_logits.size(-1)), tokens[:, 1:].reshape(-1),
                                   ignore_index=0, label_smoothing=config.get('label_smoothing', 0.0))
        loss = combine_multitask_loss(det_loss, cap_loss, config.get('caption_weight', 1.0),
                                      config.get('loss_norm', 'none'))
        loss.backward()
        optimizer.step()
        _sync(device)
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000.0)
    peak = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == 'cuda' else None
    return float(np.median(times)), peak


def load_targets(args):
    targets = []
    for path in args.checkpoints or []:
        ckpt = read_checkpoint(path)
        targets.append((Path(path).parent.name, dict(ckpt['config']), len(ckpt['vocabulary']['words'])))
    configs = args.configs if (args.configs or not args.checkpoints) else []
    for path in configs or DEFAULT_CONFIGS:
        if not Path(path).is_file():
            print(f'跳过不存在的配置：{path}')
            continue
        targets.append((Path(path).stem, load_config(path), args.vocab_size))
    return targets


def main():
    parser = argparse.ArgumentParser(description='统计参数量 / FLOPs / 推理延迟 / 训练成本')
    parser.add_argument('--configs', nargs='*')
    parser.add_argument('--checkpoints', nargs='*')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--vocab-size', type=int, default=500,
                        help='仅用 config 统计时的词表大小（LEVIR-MCI 在 min_freq=2 时约 500）')
    parser.add_argument('--image-size', type=int, default=256)
    parser.add_argument('--caption-tokens', type=int, default=14, help='FLOPs/训练统计用的描述长度（含 START）')
    parser.add_argument('--decode-steps', type=int, default=12, help='推理计时的固定解码步数')
    parser.add_argument('--beam-size', type=int, default=1)
    parser.add_argument('--train-batch-size', type=int, default=16)
    parser.add_argument('--train-samples', type=int, default=6815, help='LEVIR-MCI 训练集样本数')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--skip-train', action='store_true', help='不测训练耗时（CPU 上较慢）')
    parser.add_argument('--output-dir', default='results/profile')
    args = parser.parse_args()

    device = resolve_device(args.device)
    torch.manual_seed(0)
    rows = []
    for name, config, vocab_size in load_targets(args):
        config = dict(config)
        model = build_model(config, _ProfileVocab(vocab_size), initialize_pretrained=False).to(device)
        params = param_breakdown(model)
        flops, flops_by_module = count_flops(model, args.image_size, args.caption_tokens, vocab_size)
        lat_median, lat_mean = measure_latency(model, device, args.image_size, vocab_size, args.decode_steps,
                                               args.beam_size, args.warmup, args.iters)
        row = {'name': name, 'model_type': config.get('model_type', 'baseline'),
               'caption_decoder': config.get('caption_decoder', 'gru'),
               'caption_multiscale': bool(config.get('caption_multiscale', False)),
               'vocab_size': vocab_size, 'params': params,
               'gflops': flops / 1e9, 'gmacs': flops / 2e9,
               'gflops_by_module': {k: v / 1e9 for k, v in flops_by_module.items()},
               'latency_ms_median': lat_median, 'latency_ms_mean': lat_mean,
               'fps': 1000.0 / lat_median if lat_median > 0 else None}
        if not args.skip_train:
            step_ms, peak = measure_train_step(model, config, device, args.image_size, vocab_size,
                                               args.train_batch_size, args.caption_tokens,
                                               max(1, args.warmup // 2), max(3, args.iters // 2))
            steps = math.ceil(args.train_samples / args.train_batch_size)
            row.update({'train_step_ms': step_ms, 'train_batch_size': args.train_batch_size,
                        'est_epoch_minutes': step_ms * steps / 60000.0, 'peak_train_memory_mb': peak})
        rows.append(row)
        print(f"{name}: params={params['total'] / 1e6:.2f}M GFLOPs={row['gflops']:.2f} "
              f"latency={lat_median:.1f}ms" + (f" train_step={row['train_step_ms']:.0f}ms" if 'train_step_ms' in row else ''),
              flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    output = Path(args.output_dir)
    meta = {'device': str(device), 'torch': torch.__version__, 'image_size': args.image_size,
            'caption_tokens': args.caption_tokens, 'decode_steps': args.decode_steps, 'beam_size': args.beam_size,
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
    write_json(output / 'profile.json', {'meta': meta, 'rows': rows})

    lines = [f"设备：{meta['gpu'] or meta['device']}，torch {meta['torch']}，输入 {args.image_size}x{args.image_size}，"
             f"推理固定解码 {args.decode_steps} 步，beam={args.beam_size}", '',
             '| 模型 | 总参数(M) | Encoder | Detector | Captioner(视觉/解码) | 路由 | GFLOPs | 推理延迟(ms) | FPS '
             '| 训练单步(ms) | 估计每轮(min) | 峰值显存(MB) |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        g, p = r['params']['groups'], r['params']
        m = lambda v: f'{v / 1e6:.2f}' if v else '-'
        lines.append('| {} | {:.2f} | {} | {} | {} ({}/{}) | {} | {:.2f} | {:.1f} | {:.1f} | {} | {} | {} |'.format(
            r['name'], p['total'] / 1e6, m(g.get('encoder', 0)), m(g.get('detector', 0)),
            m(g.get('captioner', 0)), m(p['captioner_visual']), m(p['captioner_decoder']), m(g.get('routing', 0)),
            r['gflops'], r['latency_ms_median'], r['fps'] or 0,
            f"{r['train_step_ms']:.0f}" if 'train_step_ms' in r else '-',
            f"{r['est_epoch_minutes']:.1f}" if 'est_epoch_minutes' in r else '-',
            f"{r['peak_train_memory_mb']:.0f}" if r.get('peak_train_memory_mb') else '-'))
    (output / 'profile.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print(f'\n已写入 {output / "profile.json"} 与 {output / "profile.md"}')


if __name__ == '__main__':
    main()
