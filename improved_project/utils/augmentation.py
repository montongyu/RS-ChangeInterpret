"""几何数据增强与方位词同步重映射（借鉴 CoDeRNet Table 10）。"""
import random
import re
from PIL import Image

# 先替换两词组合方位短语，再替换单词，用占位符避免循环替换冲突。
_HFLIP_RULES = [
    ('upper left', 'upper right'), ('upper right', 'upper left'),
    ('lower left', 'lower right'), ('lower right', 'lower left'),
    ('top left', 'top right'), ('top right', 'top left'),
    ('bottom left', 'bottom right'), ('bottom right', 'bottom left'),
    ('left', 'right'), ('right', 'left'),
]

_VFLIP_RULES = [
    ('upper left', 'lower left'), ('lower left', 'upper left'),
    ('upper right', 'lower right'), ('lower right', 'upper right'),
    ('top left', 'bottom left'), ('bottom left', 'top left'),
    ('top right', 'bottom right'), ('bottom right', 'top right'),
    ('top', 'bottom'), ('bottom', 'top'),
    ('upper', 'lower'), ('lower', 'upper'),
]

_ROT90_CCW_RULES = [
    ('top left', 'bottom left'), ('bottom left', 'bottom right'),
    ('bottom right', 'top right'), ('top right', 'top left'),
    ('upper left', 'lower left'), ('lower left', 'lower right'),
    ('lower right', 'upper right'), ('upper right', 'upper left'),
    ('top', 'left'), ('left', 'bottom'), ('bottom', 'right'), ('right', 'top'),
    ('upper', 'left'), ('lower', 'right'),
]


def _apply_rules(text, rules):
    lowered = text.lower()
    placeholders = {}
    out = lowered
    for idx, (src, dst) in enumerate(rules):
        token = f'__dir_{idx}__'
        pattern = re.compile(r'\b' + re.escape(src) + r'\b')
        if pattern.search(out):
            out = pattern.sub(token, out)
            placeholders[token] = dst
    for token, dst in placeholders.items():
        out = out.replace(token, dst)
    return out


def remap_caption_direction(text, hflip=False, vflip=False, rot90_k=0):
    """按与图像完全一致的几何变换顺序（先水平/垂直翻转，再逆时针旋转 k*90°）重映射方位词。"""
    out = text
    if hflip:
        out = _apply_rules(out, _HFLIP_RULES)
    if vflip:
        out = _apply_rules(out, _VFLIP_RULES)
    for _ in range(rot90_k % 4):
        out = _apply_rules(out, _ROT90_CCW_RULES)
    return out


def apply_geometric_aug(t1, t2, mask, captions, rng=None):
    """对 (T1, T2, Mask) 做同步翻转与 90° 倍数旋转，并重映射全部参考描述中的方位词。"""
    r = rng if rng is not None else random
    hflip = r.random() < 0.5
    vflip = r.random() < 0.5
    rot90_k = r.randint(0, 3)

    def _transform_img(img):
        if hflip:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if vflip:
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if rot90_k == 1:
            img = img.transpose(Image.Transpose.ROTATE_90)
        elif rot90_k == 2:
            img = img.transpose(Image.Transpose.ROTATE_180)
        elif rot90_k == 3:
            img = img.transpose(Image.Transpose.ROTATE_270)
        return img

    t1, t2, mask = _transform_img(t1), _transform_img(t2), _transform_img(mask)
    if hflip or vflip or rot90_k:
        captions = [remap_caption_direction(c, hflip=hflip, vflip=vflip, rot90_k=rot90_k) for c in captions]
    return t1, t2, mask, captions
