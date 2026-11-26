"""独立检查真实 DataLoader（可选 Windows 多进程），不进行训练或输出实验分数。"""
import argparse
import numpy as np
from dataset import load_records, LevirMCIDataset, make_loader
from utils.vocabulary import Vocabulary
from utils.runtime import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='data/LEVIR-MCI-dataset')
    parser.add_argument('--num-workers', type=int, default=0)
    args = parser.parse_args()
    records = load_records(args.data_root)
    vocab = Vocabulary.build([r for r in records if r['split'] == 'train'])
    # 一个真实空变化样本和一个真实有变化样本，仍均来自 train。
    selected = [next(r for r in records if r['split'] == 'train' and r['changeflag'] == flag) for flag in (0, 1)]
    data = LevirMCIDataset(selected, 'train', vocab, caption_selection='first')
    batch = next(iter(make_loader(data, {'batch_size': 2, 'num_workers': args.num_workers, 'device': 'cpu'})))
    assert batch['t1'].shape == (2, 3, 256, 256)
    assert batch['mask'].shape == (2, 1, 256, 256)
    assert batch['mask'][0].sum() == 0 and batch['mask'][1].sum() > 0
    assert all(len(refs) == 5 for refs in batch['references'])
    report = {'real_data': True, 'num_workers': args.num_workers,
              'names': batch['names'], 'shapes': {k: list(batch[k].shape) for k in ('t1', 't2', 'mask', 'tokens')},
              'mask_values': batch['mask'].unique().tolist(), 'mask_pixels': batch['mask'].sum((1, 2, 3)).tolist(),
              'reference_counts': [len(refs) for refs in batch['references']], 'vocab_size': len(vocab)}
    write_json(f'outputs/verification/real_batch_workers_{args.num_workers}.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
