"""可视化图像处理工具：Mask 叠加、TP/FP/FN 错误像素图、热力图叠加与无依赖单样本指标计算。"""
import math
from collections import Counter
import numpy as np
from PIL import Image

from utils.vocabulary import tokenize


def _jet_colormap(norm_array):
    """纯 NumPy 实现的平滑热力图着色（0~1 -> RGB uint8），避免运行环境 matplotlib 版本冲突。"""
    x = np.clip(norm_array, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def make_mask_rgb(mask_bin, fg_color=(255, 255, 255), bg_color=(18, 22, 30)):
    h, w = mask_bin.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[:, :] = bg_color
    out[mask_bin > 0] = fg_color
    return Image.fromarray(out)


def make_semantic_mask_rgb(class_mask):
    """3 类语义变化图：0=背景(深灰), 1=道路变化(青色), 2=建筑变化(橙红)。"""
    h, w = class_mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[:, :] = (20, 24, 34)
    out[class_mask == 1] = (0, 206, 209)
    out[class_mask == 2] = (255, 90, 54)
    return Image.fromarray(out)


def make_overlay(base_img, mask_bin, alpha=0.45, color=(255, 56, 56)):
    base = np.asarray(base_img.convert('RGB'), dtype=np.float32)
    mask = (mask_bin > 0)[..., None]
    tint = np.array(color, dtype=np.float32)[None, None, :]
    blended = np.where(mask, base * (1.0 - alpha) + tint * alpha, base)
    return Image.fromarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8))


def make_error_map(pred_bin, gt_bin):
    """TP(绿)=正确检出, FP(红)=误报, FN(蓝)=漏检, TN(深灰)=背景。"""
    p = pred_bin > 0
    g = gt_bin > 0
    tp = p & g
    fp = p & (~g)
    fn = (~p) & g
    tn = (~p) & (~g)

    h, w = p.shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[tn] = (24, 28, 38)
    canvas[tp] = (46, 204, 113)   # 绿：正确检出
    canvas[fp] = (231, 76, 60)    # 红：误报
    canvas[fn] = (52, 152, 219)   # 蓝：漏检

    stats = {
        'tp': int(tp.sum()),
        'fp': int(fp.sum()),
        'fn': int(fn.sum()),
        'tn': int(tn.sum()),
    }
    return Image.fromarray(canvas), stats


def make_heatmap_overlay(base_img, heat_array, alpha=0.55, normalize=True):
    arr = np.asarray(heat_array, dtype=np.float32)
    if normalize:
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo + 1e-8) if hi > lo else np.zeros_like(arr)
    heat_rgb = _jet_colormap(arr)
    base = np.asarray(base_img.convert('RGB'), dtype=np.float32)
    if heat_rgb.shape[:2] != base.shape[:2]:
        heat_rgb = np.asarray(
            Image.fromarray(heat_rgb).resize((base.shape[1], base.shape[0]), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    else:
        heat_rgb = heat_rgb.astype(np.float32)
    blended = base * (1.0 - alpha) + heat_rgb * alpha
    return Image.fromarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8))


def _lcs_len(a, b):
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for tok in a:
        prev = 0
        for j, other in enumerate(b, 1):
            cur = dp[j]
            if tok == other:
                dp[j] = prev + 1
            elif dp[j - 1] > cur:
                dp[j] = dp[j - 1]
            prev = cur
    return dp[-1]


def _pure_sentence_bleu(refs, hyp, max_n=4):
    """纯 Python 平滑 BLEU（method1 等价），防止旧版本 NLTK 在 Python 3.12+ 下崩溃。"""
    if not hyp:
        return 0.0
    # brevity penalty：取与 hyp 长度最接近的参考长度
    hyp_len = len(hyp)
    closest_ref_len = min((len(r) for r in refs), key=lambda rl: (abs(rl - hyp_len), rl))
    bp = 1.0 if hyp_len > closest_ref_len else math.exp(1.0 - closest_ref_len / max(1, hyp_len))

    log_sum = 0.0
    for n in range(1, max_n + 1):
        hyp_ngrams = Counter(tuple(hyp[i:i + n]) for i in range(max(0, hyp_len - n + 1)))
        total = sum(hyp_ngrams.values())
        if total == 0:
            p_n = 0.1 / max(1, hyp_len)
        else:
            max_ref = Counter()
            for r in refs:
                r_ngrams = Counter(tuple(r[i:i + n]) for i in range(max(0, len(r) - n + 1)))
                for k, v in r_ngrams.items():
                    if v > max_ref[k]:
                        max_ref[k] = v
            clipped = sum(min(cnt, max_ref[k]) for k, cnt in hyp_ngrams.items())
            p_n = (clipped / total) if clipped > 0 else (0.1 / total)
        log_sum += math.log(max(p_n, 1e-12)) / max_n
    return float(bp * math.exp(log_sum))


def compute_sample_metrics(pred_bin, gt_bin, pred_caption, references):
    p, g = pred_bin > 0, gt_bin > 0
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    tn = int((~p & ~g).sum())
    ratio = lambda a, b: a / b if b else 0.0
    det = {
        'precision': ratio(tp, tp + fp),
        'recall': ratio(tp, tp + fn),
        'f1': ratio(2 * tp, 2 * tp + fp + fn),
        'iou': ratio(tp, tp + fp + fn),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'has_change': bool(g.any()),
    }
    refs_tok = [tokenize(r) for r in references] if references else []
    hyp_tok = tokenize(pred_caption)
    if refs_tok and hyp_tok:
        b1 = _pure_sentence_bleu(refs_tok, hyp_tok, max_n=1)
        b4 = _pure_sentence_bleu(refs_tok, hyp_tok, max_n=4)
        best_rl = 0.0
        for r in refs_tok:
            lcs = _lcs_len(r, hyp_tok)
            if lcs > 0:
                pr, rc = lcs / len(hyp_tok), lcs / len(r)
                best_rl = max(best_rl, 2 * pr * rc / (pr + rc))
        cap = {'bleu1': b1, 'bleu4': b4, 'rouge_l': float(best_rl)}
    else:
        cap = {'bleu1': 0.0, 'bleu4': 0.0, 'rouge_l': 0.0}
    return {**det, **cap}
