"""全量扫描真实图像/Mask 编码，保存随机样本和可审计的 JSON 报告。"""
import argparse
import collections
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from dataset import load_records, binary_mask, LevirMCIDataset, make_loader
from utils.vocabulary import Vocabulary
from utils.runtime import write_json


def main():
    parser = argparse.ArgumentParser(description='检查真实 LEVIR-MCI 数据，不改写原标注')
    parser.add_argument('--data-root', default='data/LEVIR-MCI-dataset')
    parser.add_argument('--captions-file', default='LevirCCcaptions.json')
    parser.add_argument('--output-dir', default='outputs/data_audit')
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    records = load_records(args.data_root, args.captions_file)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter(r['split'] for r in records)
    report = {'data_root': str(Path(args.data_root).resolve()), 'records': len(records), 'splits': dict(counts),
              'all_triplets_present': True, 'all_triplets_decoded': False,
              'mask_modes': {}, 'image_modes': {}, 'sizes': {}, 'label_values': {},
              'per_split': {}, 'caption_counts': dict(collections.Counter(len(r['captions']) for r in records)),
              'json_structure': 'dict.images -> split, filepath, filename, sentences[{raw,tokens}], changeflag',
              'mask_mapping': {'0': 'unchanged', '128': 'road change', '255': 'building change'},
              'binary_rule': 'exact membership in {128,255}; unknown values rejected',
              'mapping_sources': [
                  'local dataset: images/train/readme.txt',
                  'https://github.com/Chen-Yang-Liu/Change-Agent/blob/main/Multi_change/data/LEVIR_MCI.py',
                  'https://github.com/Chen-Yang-Liu/Change-Agent/blob/main/Multi_change/predict.py'],
              'changeflag_mismatches': []}
    modes, image_modes, sizes, hist = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    per_split = {s: {'label_values': collections.Counter(), 'empty_masks': 0, 'nonempty_masks': 0} for s in counts}
    for index, r in enumerate(records):
        with Image.open(r['t1']) as a, Image.open(r['t2']) as b, Image.open(r['mask']) as m:
            a.load(); b.load(); m.load()
            if a.size != b.size or a.size != m.size:
                raise ValueError(f'尺寸不匹配：{r["name"]}')
            image_modes.update([a.mode, b.mode]); modes.update([m.mode]); sizes.update([str(a.size)])
            binary = binary_mask(m)
            array = np.asarray(m)
            values, n = np.unique(array[..., 0] if array.ndim == 3 else array, return_counts=True)
            h = {str(int(v)): int(c) for v, c in zip(values, n)}
            hist.update(h); per_split[r['split']]['label_values'].update(h)
            has_change = bool(binary.any())
            per_split[r['split']]['nonempty_masks' if has_change else 'empty_masks'] += 1
            if r['changeflag'] is not None and int(r['changeflag']) != int(has_change):
                report['changeflag_mismatches'].append(r['name'])
        if (index + 1) % 2000 == 0:
            print(f'Checked {index + 1}/{len(records)} real triplets', flush=True)
    report.update({'all_triplets_decoded': True, 'mask_modes': dict(modes), 'image_modes': dict(image_modes),
                   'sizes': dict(sizes), 'label_values': dict(hist), 'per_split': per_split})
    by_name = {r['name']: r for r in records}
    mismatch_counts = collections.Counter((by_name[name]['split'], by_name[name]['changeflag'])
                                         for name in report['changeflag_mismatches'])
    report['changeflag_mismatch_summary'] = {
        'total': len(report['changeflag_mismatches']),
        'per_split': {split: {'flag0_nonempty_mask': mismatch_counts[(split, 0)],
                             'flag1_empty_mask': mismatch_counts[(split, 1)]} for split in counts},
        'policy': 'keep original captions and pixel GT; never derive masks from changeflag'}
    # 探索样本只从 train 抽取，避免通过测试案例调模型。
    selected = random.Random(args.seed).sample([r for r in records if r['split'] == 'train'], min(args.samples, counts['train']))
    sample_report = []
    for r in selected:
        with Image.open(r['t1']) as a, Image.open(r['t2']) as b, Image.open(r['mask']) as m:
            a, b = a.convert('RGB'), b.convert('RGB')
            target = Image.fromarray(binary_mask(m).astype(np.uint8) * 255).convert('RGB')
            diff = Image.fromarray(np.abs(np.array(a).astype(np.int16) - np.array(b).astype(np.int16)).astype(np.uint8))
            panels = [a, b, m.convert('RGB'), target, diff]
            size = a.width
            canvas = Image.new('RGB', (5 * size, a.height + 24), 'white')
            draw = ImageDraw.Draw(canvas)
            for j, (image, title) in enumerate(zip(panels, ['T1', 'T2', 'GT raw 0/128/255', 'GT binary', 'Absolute RGB diff'])):
                canvas.paste(image, (j * size, 24)); draw.text((j * size + 4, 4), title, fill='black')
            canvas.save(output / (Path(r['name']).stem + '.png'))
            sample_report.append({'name': r['name'], 'split': r['split'], 'references': r['captions']})
    report['samples'] = sample_report
    vocab = Vocabulary.build([r for r in records if r['split'] == 'train'])
    data = LevirMCIDataset(records, 'train', vocab, caption_selection='first', limit=2)
    batch = next(iter(make_loader(data, {'batch_size': 2, 'num_workers': 0, 'device': 'cpu'})))
    report['real_batch'] = {'shapes': {key: list(batch[key].shape) for key in ('t1', 't2', 'mask', 'tokens')},
                            'mask_unique': batch['mask'].unique().tolist(),
                            'reference_counts': [len(refs) for refs in batch['references']],
                            'names': batch['names'], 'vocabulary_size_train_only': len(vocab)}
    write_json(output / 'audit.json', report)
    print(f'Audit complete: {output / "audit.json"}; splits={dict(counts)}, labels={dict(hist)}, '
          f'changeflag/mask disagreements={len(report["changeflag_mismatches"])}', flush=True)


if __name__ == '__main__':
    main()
