"""LEVIR-MCI：严格沿用发布者 split，不自动重划分或猜测 Mask。"""
import json
import random
from pathlib import Path

import numpy as np  # 先加载 NumPy，避免当前 Anaconda 的 OpenMP 加载顺序冲突
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_records(data_root, captions_file='LevirCCcaptions.json', check_files=True):
    root = Path(data_root)
    path = root / captions_file
    if not path.is_file():
        raise FileNotFoundError(f'缺少描述标注：{path.resolve()}；请解压 LEVIR-MCI 数据集')
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('images'), list):
        raise ValueError('需要真实 LEVIR-MCI JSON 结构：{"images": [...]}')
    records, seen = [], set()
    for row in data['images']:
        split, name = row['split'], row['filename']
        if split not in ('train', 'val', 'test') or row.get('filepath', split) != split:
            raise ValueError(f'未知或冲突的数据划分：{row}')
        if Path(name).name != name or name in seen:
            raise ValueError(f'非法文件名或跨划分重复名称：{name}')
        seen.add(name)
        captions = []
        for sent in row['sentences']:
            text = sent.get('raw', ' '.join(sent.get('tokens', []))).strip()
            if not text:
                raise ValueError(f'空描述：{name}')
            captions.append(text)
        if not captions:
            raise ValueError(f'缺少描述：{name}')
        paths = {key: root / 'images' / split / folder / name
                 for key, folder in [('t1', 'A'), ('t2', 'B'), ('mask', 'label')]}
        if check_files:
            for p in paths.values():
                if not p.is_file():
                    raise FileNotFoundError(f'缺少配对文件：{p.resolve()}')
        records.append({'split': split, 'name': name, 'captions': captions,
                        'changeflag': row.get('changeflag'), **paths})
    for split in ('train', 'val', 'test'):
        if not any(r['split'] == split for r in records):
            raise ValueError(f'JSON 缺少 {split} 划分；不会自动从其他集合划分')
    return records


def binary_mask(image):
    """已核实：0 背景，128 道路变化，255 建筑变化；只接受这些精确值。"""
    array = np.asarray(image)
    if image.mode not in ('RGB', 'L'):
        raise ValueError(f'未经确认的 Mask 模式 {image.mode}，请先审计编码')
    if array.ndim == 3:
        if not np.all(array == array[..., :1]):
            raise ValueError('Mask RGB 通道不相等，不能擅自转换成灰度')
        array = array[..., 0]
    values = np.unique(array)
    if not np.isin(values, [0, 128, 255]).all():
        raise ValueError(f'Mask 含未知类别 {values.tolist()}，请重新核实转换规则')
    return np.isin(array, [128, 255]).astype(np.float32)


def image_tensor(image, size):
    image = image.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


class LevirMCIDataset(Dataset):
    def __init__(self, records, split, vocab, image_size=256, max_caption_length=40,
                 caption_selection='random', limit=None):
        if split not in ('train', 'val', 'test') or caption_selection not in ('random', 'first'):
            raise ValueError('非法 split 或 caption_selection')
        if image_size < 64 or max_caption_length < 1 or (limit is not None and limit < 1):
            raise ValueError('image_size >= 64，句长/样本限制必须为正')
        self.records = [r for r in records if r['split'] == split]
        if limit is not None:
            # 固定取已有 split 内前 N 个，只用于流程检查，不生成新划分。
            self.records = self.records[:limit]
        if not self.records:
            raise ValueError(f'{split} 为空')
        self.split, self.vocab, self.size = split, vocab, image_size
        self.max_length, self.selection = max_caption_length, caption_selection

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        with Image.open(r['t1']) as a, Image.open(r['t2']) as b, Image.open(r['mask']) as m:
            if a.size != b.size or a.size != m.size:
                raise ValueError(f'图像与 Mask 尺寸不一致：{r["name"]}')
            t1, t2 = image_tensor(a, self.size), image_tensor(b, self.size)
            target = binary_mask(m)  # 先检查原图全部编码，防止缩放丢掉非法值
            mask = Image.fromarray(target.astype(np.uint8)).resize(
                (self.size, self.size), Image.Resampling.NEAREST)
            mask = torch.from_numpy(np.array(mask, dtype=np.float32)).unsqueeze(0)
        # 初版不做翻转/旋转；描述可能包含 left/right/top/bottom。
        caption = random.choice(r['captions']) if self.split == 'train' and self.selection == 'random' else r['captions'][0]
        return {'t1': t1, 't2': t2, 'mask': mask,
                'tokens': torch.tensor(self.vocab.encode(caption, self.max_length), dtype=torch.long),
                'references': r['captions'].copy(), 'name': r['name']}


def collate_fn(batch):
    return {**{k: torch.stack([s[k] for s in batch]) for k in ('t1', 't2', 'mask')},
            'tokens': pad_sequence([s['tokens'] for s in batch], batch_first=True, padding_value=0),
            'references': [s['references'] for s in batch], 'names': [s['name'] for s in batch]}


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, config, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=config['batch_size'], shuffle=shuffle,
                      num_workers=config['num_workers'], collate_fn=collate_fn,
                      worker_init_fn=seed_worker, generator=generator,
                      pin_memory=str(config['device']).startswith('cuda'), drop_last=False)
