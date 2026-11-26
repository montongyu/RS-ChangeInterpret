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
    return (multiclass_mask(image) > 0).astype(np.float32)


def multiclass_mask(image):
    """已核实：0 背景，128 -> 1 道路变化，255 -> 2 建筑变化；拒绝任何未知像素值。"""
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
    out = np.zeros_like(array, dtype=np.uint8)
    out[array == 128] = 1
    out[array == 255] = 2
    return out


def image_tensor(image, size):
    image = image.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


class LevirMCIDataset(Dataset):
    def __init__(self, records, split, vocab, image_size=256, max_caption_length=40,
                 caption_selection='random', limit=None, geometric_aug=False,
                 fixed_unchanged_caption=False):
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
        self.geometric_aug = bool(geometric_aug and split == 'train')
        self.fixed_unchanged_caption = bool(fixed_unchanged_caption and split == 'train')

    @staticmethod
    def _canonical_unchanged_caption(captions):
        # 优先选用样本自带的标准长句，否则选用词数最长的自带参考句，避免短模板触发 BLEU 简短惩罚。
        for c in captions:
            if ' '.join(c.lower().strip(' .').split()) == 'the scene is the same as before':
                return c
        return max(captions, key=lambda s: len(s.split()))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from utils.augmentation import apply_geometric_aug
        r = self.records[index]
        captions = r['captions'].copy()
        with Image.open(r['t1']) as a, Image.open(r['t2']) as b, Image.open(r['mask']) as m:
            if a.size != b.size or a.size != m.size:
                raise ValueError(f'图像与 Mask 尺寸不一致：{r["name"]}')
            cls_array = multiclass_mask(m)  # 先检查原图全部编码，防止缩放丢掉非法值
            a_rgb, b_rgb = a.convert('RGB'), b.convert('RGB')
            m_cls_img = Image.fromarray(cls_array)
            if self.geometric_aug:
                a_rgb, b_rgb, m_cls_img, captions = apply_geometric_aug(a_rgb, b_rgb, m_cls_img, captions)
            t1, t2 = image_tensor(a_rgb, self.size), image_tensor(b_rgb, self.size)
            resized_cls = np.array(m_cls_img.resize((self.size, self.size), Image.Resampling.NEAREST), dtype=np.int64)
            mask = torch.from_numpy((resized_cls > 0).astype(np.float32)).unsqueeze(0)
            mask_cls = torch.from_numpy(resized_cls)
        if self.fixed_unchanged_caption and not bool((resized_cls > 0).any()):
            caption = self._canonical_unchanged_caption(captions)
        elif self.split == 'train' and self.selection == 'random':
            caption = random.choice(captions)
        else:
            caption = captions[0]
        return {'t1': t1, 't2': t2, 'mask': mask, 'mask_cls': mask_cls,
                'tokens': torch.tensor(self.vocab.encode(caption, self.max_length), dtype=torch.long),
                'references': captions, 'name': r['name']}


def collate_fn(batch):
    out = {k: torch.stack([s[k] for s in batch]) for k in ('t1', 't2', 'mask')}
    if 'mask_cls' in batch[0]:
        out['mask_cls'] = torch.stack([s['mask_cls'] for s in batch])
    out['tokens'] = pad_sequence([s['tokens'] for s in batch], batch_first=True, padding_value=0)
    out['references'] = [s['references'] for s in batch]
    out['names'] = [s['name'] for s in batch]
    return out


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, config, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=config['batch_size'], shuffle=shuffle,
                      num_workers=config['num_workers'], collate_fn=collate_fn,
                      worker_init_fn=seed_worker, generator=generator,
                      pin_memory=str(config['device']).startswith('cuda'), drop_last=False)
