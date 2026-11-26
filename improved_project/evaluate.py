import argparse
from pathlib import Path
import numpy as np
from dataset import load_records, LevirMCIDataset, make_loader
from utils.runtime import resolve_device, setup_runtime, write_json
from utils.checkpoint import load_for_inference
from utils.engine import run_epoch


def main(argv=None, default_split='val'):
    parser = argparse.ArgumentParser(description='自主生成描述并计算整个指定划分的指标')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', choices=['val', 'test'], default=default_split)
    parser.add_argument('--data-root')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--limit', type=int, help='只用于流程检查，非全量评价')
    parser.add_argument('--save-samples', type=int, default=20)
    parser.add_argument('--beam-size', type=int, help='束搜索宽度（>1 启用 Beam Search，1 为 Greedy）')
    parser.add_argument('--length-penalty', type=float, help='Beam Search 长度惩罚指数，默认 0.6')
    parser.add_argument('--hard-gate-pixels', type=int, help='推理期检测硬门控像素阈值（>0 启用，需仅在 val 上标定）')
    parser.add_argument('--hard-gate-caption', type=str, help='硬门控触发时输出的无变化标准句')
    parser.add_argument('--output-dir', help='默认 checkpoint 同目录 / eval_<split>')
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    model, vocab, checkpoint = load_for_inference(args.checkpoint, device)
    config = dict(checkpoint['config'])
    config['device'], config['num_workers'] = str(device), args.num_workers
    if args.data_root:
        config['data_root'] = args.data_root
    if args.batch_size is not None:
        config['batch_size'] = args.batch_size
    if args.beam_size is not None:
        config['beam_size'] = args.beam_size
    if args.length_penalty is not None:
        config['length_penalty'] = args.length_penalty
    if args.hard_gate_pixels is not None:
        config['hard_gate_pixels'] = args.hard_gate_pixels
    if args.hard_gate_caption is not None:
        config['hard_gate_caption'] = args.hard_gate_caption
    beam_size = int(config.get('beam_size', 1))
    hard_gate_pixels = int(config.get('hard_gate_pixels', 0))
    setup_runtime(config)
    records = load_records(config['data_root'], config['captions_file'])
    data = LevirMCIDataset(records, args.split, vocab, config['image_size'],
                          config['max_caption_length'], 'first', args.limit)
    result, predictions = run_epoch(model, make_loader(data, config), config, vocab, device,
        sample_dir=Path(args.output_dir or Path(args.checkpoint).parent / ('eval_' + args.split)) / 'samples',
        save_samples=args.save_samples)
    result.update({'split': args.split, 'limited_run': args.limit is not None,
                   'checkpoint': str(Path(args.checkpoint).resolve()), 'checkpoint_epoch': checkpoint['epoch'],
                   'checkpoint_from_limited_training': bool(config.get('limit_train') or config.get('limit_val')),
                   'generation': f'beam_{beam_size}' if beam_size > 1 else 'greedy',
                   'beam_size': beam_size, 'length_penalty': float(config.get('length_penalty', 0.6)),
                   'hard_gate_pixels': hard_gate_pixels,
                   'bleu_scale': '0-1', 'image_size': config['image_size']})
    output = Path(args.output_dir or Path(args.checkpoint).parent / ('eval_' + args.split))
    write_json(output / 'metrics.json', result)
    write_json(output / 'predictions.json', predictions)
    print(__import__('json').dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
