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
                   'generation': 'greedy', 'bleu_scale': '0-1', 'image_size': config['image_size']})
    output = Path(args.output_dir or Path(args.checkpoint).parent / ('eval_' + args.split))
    write_json(output / 'metrics.json', result)
    write_json(output / 'predictions.json', predictions)
    print(__import__('json').dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
