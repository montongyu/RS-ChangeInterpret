"""训练与评价共用的确定性英文分词，不依赖 NLTK 下载资源。"""
import json
import re
from collections import Counter
from pathlib import Path


def tokenize(text):
    # 小写；只保留英文字母/数字，词内撇号保留，其他标点作为分隔符。
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower())


class Vocabulary:
    SPECIAL = ['<PAD>', '<START>', '<END>', '<UNK>']

    def __init__(self, words=None):
        self.words = list(words) if words is not None else self.SPECIAL.copy()
        if self.words[:4] != self.SPECIAL or len(set(self.words)) != len(self.words):
            raise ValueError('词表的前四项必须为 PAD/START/END/UNK，且不能重复')
        self.word_to_id = {w: i for i, w in enumerate(self.words)}
        self.pad_id, self.start_id, self.end_id, self.unk_id = range(4)

    def __len__(self):
        return len(self.words)

    @classmethod
    def build(cls, train_records, min_freq=2, max_size=10000):
        if min_freq < 1 or max_size < 4:
            raise ValueError('min_freq >= 1，max_size >= 4')
        if not train_records or any(r['split'] != 'train' for r in train_records):
            raise ValueError('词表必须仅使用非空训练集建立')
        counts = Counter(w for r in train_records for c in r['captions'] for w in tokenize(c))
        # 频次相同时按字典序，保证不同运行的 id 相同。
        words = [w for w, n in sorted(counts.items(), key=lambda p: (-p[1], p[0])) if n >= min_freq]
        return cls(cls.SPECIAL + words[:max_size - 4])

    def encode(self, text, max_length):
        return [self.start_id] + [self.word_to_id.get(w, self.unk_id)
                                 for w in tokenize(text)[:max_length]] + [self.end_id]

    def decode(self, ids):
        words = []
        for i in ids:
            i = int(i)
            if i == self.end_id:
                break
            if i not in (self.pad_id, self.start_id):
                words.append(self.words[i])
        return ' '.join(words)

    def to_dict(self):
        return {'words': self.words, 'tokenizer': 'lowercase_regex_alnum_internal_apostrophe_v1',
                'built_from': 'train'}

    @classmethod
    def from_dict(cls, value):
        if value.get('tokenizer') != 'lowercase_regex_alnum_internal_apostrophe_v1':
            raise ValueError('checkpoint 分词规则不兼容')
        return cls(value['words'])

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')
