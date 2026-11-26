"""联合训练入口；默认不会访问测试集进行评价。"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
import yaml
from dataset import load_records, LevirMCIDataset, make_loader
from utils.vocabulary import Vocabulary
from utils.runtime import load_config, setup_runtime, build_model, write_json
from utils.checkpoint import read_checkpoint, save_checkpoint, restore_rng, carry_best_checkpoints
from utils.engine import run_epoch
from utils.plotting import plot_history


def parse_args():
    parser = argparse.ArgumentParser(description='训练 ResNet18 + 差分 + 检测卷积/GRU Baseline')
    parser.add_argument('--config', default='configs/baseline.yaml')
    parser.add_argument('--resume', help='从保存的 epoch 末尾恢复；以 checkpoint 中的配置为基础')
    for key, kind in [('data-root', str), ('output-dir', str), ('device', str), ('epochs', int),
                      ('batch-size', int), ('image-size', int), ('num-workers', int),
                      ('limit-train', int), ('limit-val', int)]:
        parser.add_argument('--' + key, type=kind)
    parser.add_argument('--save-samples', type=int, default=4, help='每轮保存前 N 个验证样本')
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = read_checkpoint(args.resume) if args.resume else None
    config = dict(checkpoint['config']) if checkpoint else load_config(args.config)
    for key in ('data_root', 'output_dir', 'device', 'epochs', 'batch_size', 'image_size',
                'num_workers', 'limit_train', 'limit_val'):
        value = getattr(args, key)
        if value is not None:
            # 恢复时可换运行设备/位置和增加总轮数；不悄悄改变实验定义。
            if checkpoint and key in ('batch_size', 'image_size', 'limit_train', 'limit_val') and value != config.get(key):
                raise ValueError(f'恢复训练不能改变 {key}，请新建实验输出目录')
            config[key] = value
    if config['batch_size'] < 1 or config['epochs'] < 1 or config['num_workers'] < 0:
        raise ValueError('batch_size/epochs 必须为正，num_workers 必须非负')
    device = setup_runtime(config)
    output = Path(config['output_dir'])
    if not checkpoint and (output / 'last.pt').exists():
        raise FileExistsError(f'{output}/last.pt 已存在，请 --resume 或使用新的 --output-dir')
    if checkpoint and (output / 'last.pt').exists() and Path(args.resume).resolve().parent != output.resolve():
        raise FileExistsError('新的恢复输出目录已有另一个实验的 last.pt，请选择空目录')
    records = load_records(config['data_root'], config['captions_file'])
    digest = hashlib.sha256((Path(config['data_root']) / config['captions_file']).read_bytes()).hexdigest()
    if checkpoint and config.get('dataset_json_sha256') != digest:
        raise ValueError('描述标注与 checkpoint 不同，不能直接恢复训练')
    config['dataset_json_sha256'] = digest
    vocab = Vocabulary.from_dict(checkpoint['vocabulary']) if checkpoint else Vocabulary.build(
        [r for r in records if r['split'] == 'train'], config['min_word_freq'], config['max_vocab_size'])
    train_data = LevirMCIDataset(records, 'train', vocab, config['image_size'], config['max_caption_length'],
                                config['train_caption_selection'], config.get('limit_train'),
                                geometric_aug=config.get('geometric_aug', False),
                                fixed_unchanged_caption=config.get('fixed_unchanged_caption', False))
    val_data = LevirMCIDataset(records, 'val', vocab, config['image_size'], config['max_caption_length'],
                              'first', config.get('limit_val'), geometric_aug=False)
    output.mkdir(parents=True, exist_ok=True)
    if checkpoint:
        carry_best_checkpoints(args.resume, output, checkpoint)
    config['resolved_device'] = str(device)
    (output / 'config.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    vocab.save(output / 'vocabulary.json')
    generator = torch.Generator().manual_seed(config['seed'])
    val_generator = torch.Generator().manual_seed(config['seed'] + 1)
    train_loader = make_loader(train_data, config, shuffle=True, generator=generator)
    val_loader = make_loader(val_data, config, generator=val_generator)
    model = build_model(config, vocab, initialize_pretrained=config['pretrained'] and not checkpoint).to(device)
    opt_cls = torch.optim.AdamW if config.get('optimizer', 'adam').lower() == 'adamw' else torch.optim.Adam
    optimizer = opt_cls(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config['epochs'], eta_min=config.get('min_lr', 1e-6))
        if config.get('scheduler', 'none') == 'cosine' else None)
    start, best, history = 1, {'iou': -1.0, 'bleu4': -1.0, 'overall': -1.0}, []
    if checkpoint:
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if scheduler is not None and checkpoint.get('scheduler') is not None:
            scheduler.load_state_dict(checkpoint['scheduler'])
        start, history = checkpoint['epoch'] + 1, checkpoint['history']
        best = {'iou': checkpoint['best'].get('iou', -1.0),
                'bleu4': checkpoint['best'].get('bleu4', -1.0),
                'overall': checkpoint['best'].get('overall', -1.0)}
        restore_rng(checkpoint['rng'], generator)
    if start > config['epochs']:
        raise ValueError(f'已完成 {start - 1} 轮；请把 --epochs 设置为更大的总轮数')
    write_json(output / 'run_info.json', {'device': str(device), 'torch': torch.__version__,
        'model_type': config.get('model_type', 'baseline'),
        'train_samples': len(train_data), 'val_samples': len(val_data), 'vocab_size': len(vocab),
        'limited_run': bool(config.get('limit_train') or config.get('limit_val')),
        'test_used_for_selection': False, 'dataset_json_sha256': digest})
    print(f'device={device}, model={config.get("model_type", "baseline")}, '
          f'train={len(train_data)}, val={len(val_data)}, vocabulary={len(vocab)}', flush=True)
    for epoch in range(start, config['epochs'] + 1):
        current_lr = optimizer.param_groups[0]['lr']
        train_result, _ = run_epoch(model, train_loader, config, vocab, device, optimizer=optimizer)
        val_result, predictions = run_epoch(model, val_loader, config, vocab, device,
            sample_dir=output / 'samples' / f'epoch_{epoch:03d}', save_samples=args.save_samples)
        if scheduler is not None:
            scheduler.step()
        row = {'epoch': epoch, 'lr': current_lr, **{'train_' + k: v for k, v in train_result.items()},
               **{'val_' + k: v for k, v in val_result.items()}}
        history.append(row)
        better_iou = val_result['iou'] > best['iou']
        better_bleu = val_result['bleu4'] > best['bleu4']
        better_overall = val_result['overall'] > best['overall']
        best = {'iou': max(best['iou'], val_result['iou']),
                'bleu4': max(best['bleu4'], val_result['bleu4']),
                'overall': max(best['overall'], val_result['overall'])}
        write_json(output / 'history.json', history)
        (output / 'history.jsonl').write_text(''.join(__import__('json').dumps(r) + '\n' for r in history), encoding='utf-8')
        write_json(output / 'val_predictions.json', predictions)
        plot_history(history, output / 'curves')
        for name, save in [('last.pt', True), ('best_iou.pt', better_iou),
                           ('best_bleu4.pt', better_bleu), ('best_overall.pt', better_overall)]:
            if save:
                save_checkpoint(output / name, model, optimizer, config, vocab, epoch, best, history,
                                generator, scheduler=scheduler)
        print(f'epoch={epoch} lr={current_lr:.2e} train_loss={train_result["loss"]:.4f} '
              f'val_loss={val_result["loss"]:.4f} val_IoU={val_result["iou"]:.4f} '
              f'val_BLEU4={val_result["bleu4"]:.4f} val_overall={val_result["overall"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
