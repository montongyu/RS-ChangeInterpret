"""离线为已有评测结果补算 CIDEr-D（无需 GPU、无需重新推理）。

读取 <eval_dir>/predictions.json 中的预测描述与全部参考描述，计算 corpus / changed / unchanged
CIDEr-D，并写回 <eval_dir>/metrics.json（新增 cider、changed_cider、unchanged_cider 字段），
同时把逐样本 CIDEr 写回 predictions.json 的 caption_metrics。

用法：
  python rescore_captions.py outputs/*/eval_test
  python rescore_captions.py ../baseline_code/outputs/baseline_v1/eval_test
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

from utils.metrics import cider_d
from utils.runtime import write_json
from utils.vocabulary import tokenize


def rescore(eval_dir):
    eval_dir = Path(eval_dir)
    pred_path, metric_path = eval_dir / 'predictions.json', eval_dir / 'metrics.json'
    if not pred_path.is_file():
        print(f'跳过（缺少 predictions.json）：{eval_dir}')
        return None
    predictions = json.loads(pred_path.read_text(encoding='utf-8'))
    refs = [[tokenize(c) for c in p['references']] for p in predictions]
    hyps = [tokenize(p['caption']) for p in predictions]
    corpus, scores = cider_d(refs, hyps)
    changed = [s for s, p in zip(scores, predictions) if p.get('has_change')]
    unchanged = [s for s, p in zip(scores, predictions) if not p.get('has_change')]
    for p, s in zip(predictions, scores):
        p.setdefault('caption_metrics', {})['cider'] = s
    metrics = json.loads(metric_path.read_text(encoding='utf-8')) if metric_path.is_file() else {}
    metrics['cider'] = corpus
    if changed:
        metrics['changed_cider'] = float(np.mean(changed))
    if unchanged:
        metrics['unchanged_cider'] = float(np.mean(unchanged))
    metrics['cider_impl'] = 'CIDEr-D (sigma=6, x10, IDF on evaluated split refs, project tokenizer)'
    write_json(metric_path, metrics)
    write_json(pred_path, predictions)
    return corpus, metrics.get('changed_cider'), metrics.get('unchanged_cider')


def main():
    parser = argparse.ArgumentParser(description='为已有 eval 目录补算 CIDEr-D')
    parser.add_argument('eval_dirs', nargs='+', help='包含 predictions.json 的评测目录，支持通配符')
    args = parser.parse_args()
    dirs = [d for pattern in args.eval_dirs for d in (glob.glob(pattern) or [pattern])]
    print('| 评测目录 | CIDEr | changed CIDEr | unchanged CIDEr |\n|---|---|---|---|')
    for d in dirs:
        result = rescore(d)
        if result:
            c, ch, un = result
            fmt = lambda v: f'{v:.4f}' if v is not None else '-'
            print(f'| {d} | {fmt(c)} | {fmt(ch)} | {fmt(un)} |')


if __name__ == '__main__':
    main()
