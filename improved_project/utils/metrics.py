import math
from collections import defaultdict

import numpy as np
import torch
from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction
from .vocabulary import tokenize


def _ratio(a, b):
    return a / b if b else 0.0


def _lcs_length(a, b):
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for token in a:
        prev = 0
        for j, other in enumerate(b, 1):
            cur = dp[j]
            if token == other:
                dp[j] = prev + 1
            elif dp[j - 1] > cur:
                dp[j] = dp[j - 1]
            prev = cur
    return dp[-1]


def rouge_l_sentence(ref_groups, hyp_tokens):
    if not hyp_tokens or not ref_groups:
        return 0.0
    best = 0.0
    for ref in ref_groups:
        if not ref:
            continue
        lcs = _lcs_length(ref, hyp_tokens)
        if lcs == 0:
            continue
        prec = lcs / len(hyp_tokens)
        rec = lcs / len(ref)
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > best:
            best = f1
    return float(best)


class DetectionMetrics:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, prediction, target):
        p, t = prediction.detach().bool(), target.detach().bool()
        if p.shape != t.shape:
            raise ValueError('检测指标要求 prediction 与 target 同尺寸')
        self.tp += int((p & t).sum().item())
        self.fp += int((p & ~t).sum().item())
        self.fn += int((~p & t).sum().item())
        self.tn += int((~p & ~t).sum().item())

    def compute(self):
        # 整个 split 累计，分母为零时统一返回 0（不将全空 split 记为完美）。
        return {'precision': _ratio(self.tp, self.tp + self.fp),
                'recall': _ratio(self.tp, self.tp + self.fn),
                'f1': _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
                'iou': _ratio(self.tp, self.tp + self.fp + self.fn),
                'tp': self.tp, 'fp': self.fp, 'fn': self.fn, 'tn': self.tn}


def sample_detection_metrics(prediction, target):
    p, t = prediction.detach().bool(), target.detach().bool()
    if p.shape != t.shape:
        raise ValueError('检测指标要求 prediction 与 target 同尺寸')
    tp = int((p & t).sum().item())
    fp = int((p & ~t).sum().item())
    fn = int((~p & t).sum().item())
    tn = int((~p & ~t).sum().item())
    return {'precision': _ratio(tp, tp + fp),
            'recall': _ratio(tp, tp + fn),
            'f1': _ratio(2 * tp, 2 * tp + fp + fn),
            'iou': _ratio(tp, tp + fp + fn),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'has_change': bool(t.any().item())}


def sample_caption_metrics(references, hypothesis):
    refs = [tokenize(c) for c in references]
    hyp = tokenize(hypothesis)
    smooth = SmoothingFunction().method1
    if not hyp:
        return {'bleu1': 0.0, 'bleu4': 0.0, 'rouge_l': 0.0}
    return {'bleu1': float(sentence_bleu(refs, hyp, weights=(1.0, 0, 0, 0), smoothing_function=smooth)),
            'bleu4': float(sentence_bleu(refs, hyp, weights=(0.25,) * 4, smoothing_function=smooth)),
            'rouge_l': rouge_l_sentence(refs, hyp)}


def _ngram_counts(tokens, n=4):
    counts = defaultdict(int)
    for k in range(1, n + 1):
        for i in range(len(tokens) - k + 1):
            counts[tuple(tokens[i:i + k])] += 1
    return counts


def cider_d(references, hypotheses, n=4, sigma=6.0):
    """CIDEr-D（Vedantam et al., CVPR 2015），逐行对齐 pycocoevalcap/cider_scorer.py 的实现。

    references: List[List[List[str]]]，每个样本的多条已分词参考描述；
    hypotheses: List[List[str]]，每个样本的已分词预测。
    文档频率（IDF）在当前评测集合全部参考描述上统计；含 n-gram 截断（clipping）
    与高斯长度惩罚（sigma=6），结果乘 10。返回 (corpus 均值, 逐样本得分列表)。
    注意：官方工具先用 PTB Tokenizer 分词，这里沿用项目统一的 tokenize，数值可能略有差异。
    """
    if not references or len(references) != len(hypotheses):
        raise ValueError('参考描述与预测描述必须非空、逐样本对应')
    crefs = [[_ngram_counts(r, n) for r in refs] for refs in references]
    ctest = [_ngram_counts(h, n) for h in hypotheses]
    doc_freq = defaultdict(float)
    for refs in crefs:
        for ngram in set(g for r in refs for g in r):
            doc_freq[ngram] += 1
    ref_len = math.log(float(len(crefs)))

    def counts2vec(cnts):
        vec = [defaultdict(float) for _ in range(n)]
        norm = [0.0] * n
        length = 0
        for ngram, tf in cnts.items():
            df = math.log(max(1.0, doc_freq[ngram]))
            k = len(ngram) - 1
            vec[k][ngram] = float(tf) * (ref_len - df)
            norm[k] += vec[k][ngram] ** 2
            if k == 1:  # 与官方实现一致：长度取二元组计数
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    def sim(vec_h, vec_r, norm_h, norm_r, len_h, len_r):
        delta = float(len_h - len_r)
        val = np.zeros(n)
        for k in range(n):
            for ngram in vec_h[k]:
                # CIDEr-D clipping：min(hyp, ref) * ref
                val[k] += min(vec_h[k][ngram], vec_r[k][ngram]) * vec_r[k][ngram]
            if norm_h[k] != 0 and norm_r[k] != 0:
                val[k] /= (norm_h[k] * norm_r[k])
            val[k] *= math.e ** (-(delta ** 2) / (2 * sigma ** 2))
        return val

    scores = []
    for test, refs in zip(ctest, crefs):
        vec, norm, length = counts2vec(test)
        score = np.zeros(n)
        for ref in refs:
            vec_r, norm_r, length_r = counts2vec(ref)
            score += sim(vec, vec_r, norm, norm_r, length, length_r)
        score_avg = float(np.mean(score)) / max(1, len(refs)) * 10.0
        scores.append(score_avg)
    return float(np.mean(scores)), scores


def caption_metrics(references, hypotheses, return_per_sample=False):
    if not references or len(references) != len(hypotheses):
        raise ValueError('参考描述与预测描述必须非空、逐样本对应')
    refs = [[tokenize(c) for c in group] for group in references]
    hyps = [tokenize(c) for c in hypotheses]
    smooth = SmoothingFunction().method1
    # 真正 corpus-level，多参考；method1 对零高阶 n-gram 加 epsilon=0.1。
    rouge_l = float(np.mean([rouge_l_sentence(r, h) for r, h in zip(refs, hyps)]))
    cider, cider_scores = cider_d(refs, hyps)
    result = {'bleu1': float(corpus_bleu(refs, hyps, weights=(1.0, 0, 0, 0), smoothing_function=smooth)),
              'bleu4': float(corpus_bleu(refs, hyps, weights=(0.25,) * 4, smoothing_function=smooth)),
              'rouge_l': rouge_l,
              'cider': cider}
    return (result, cider_scores) if return_per_sample else result
