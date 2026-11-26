"""检测与多任务联合损失：支持 BCE、BCE+Dice、3类 CE+Dice、深监督与 Stop-Gradient 量级归一化。"""
import torch
from torch.nn import functional as F


DICE_MODES = ('per_sample', 'batch_fg')


def _check_dice_mode(dice_mode):
    if dice_mode not in DICE_MODES:
        raise ValueError(f'未知的 dice_mode: {dice_mode}，可选 {DICE_MODES}')


def bce_dice_loss(logits, target_bin, eps=1e-6, dice_mode='per_sample'):
    """二值 BCE + Dice。

    dice_mode:
      - per_sample（旧实现，保留以复现已有实验）：逐样本 Dice 再平均。
        GT 为空的样本 inter=0，Dice≈0，loss 恒约为 1，只会把概率往 0 硬压。
      - batch_fg（修正版）：整个 batch 的前景像素汇总后计算一次 Dice；
        若整个 batch 都没有前景，则 Dice 项为 0，只保留 BCE。
    """
    _check_dice_mode(dice_mode)
    bce = F.binary_cross_entropy_with_logits(logits, target_bin)
    prob = logits.sigmoid()
    if dice_mode == 'per_sample':
        inter = (prob * target_bin).sum(dim=(1, 2, 3))
        denom = prob.sum(dim=(1, 2, 3)) + target_bin.sum(dim=(1, 2, 3))
        dice = 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()
        return bce + dice
    gt_sum = target_bin.sum()
    if gt_sum.item() == 0:
        return bce
    inter = (prob * target_bin).sum()
    denom = prob.sum() + gt_sum
    return bce + 1.0 - (2.0 * inter + eps) / (denom + eps)


def ce_dice_loss(logits, target_cls, eps=1e-6, dice_mode='per_sample'):
    """多类 CE + 软 Dice。logits: [B, C, H, W]，target_cls: [B, H, W]，类别 0 为背景。

    dice_mode:
      - per_sample（旧实现）：逐样本、逐类别（含背景）Dice 后宏平均。
        缺席类别的 Dice≈0 贡献约 1 的常数 loss；背景 Dice 恒≈1 又稀释了前景信号。
      - batch_fg（修正版）：仅对前景类（1..C-1）在 batch 维汇总计算 Dice，
        并只对本 batch 中 GT 实际出现的类别求平均；若 batch 内没有任何前景，Dice 项为 0。
    """
    _check_dice_mode(dice_mode)
    ce = F.cross_entropy(logits, target_cls)
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(target_cls, num_classes=logits.size(1)).permute(0, 3, 1, 2).to(probs.dtype)
    if dice_mode == 'per_sample':
        inter = (probs * one_hot).sum(dim=(2, 3))
        denom = probs.sum(dim=(2, 3)) + one_hot.sum(dim=(2, 3))
        dice = 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()
        return ce + dice
    probs_fg, onehot_fg = probs[:, 1:], one_hot[:, 1:]
    gt_per_class = onehot_fg.sum(dim=(0, 2, 3))            # [C-1]
    present = gt_per_class > 0
    if not bool(present.any()):
        return ce
    inter = (probs_fg * onehot_fg).sum(dim=(0, 2, 3))
    denom = probs_fg.sum(dim=(0, 2, 3)) + gt_per_class
    dice_per_class = (2.0 * inter + eps) / (denom + eps)
    return ce + 1.0 - dice_per_class[present].mean()


def _single_scale_det_loss(logits, target_bin, target_cls, loss_type, dice_mode='per_sample'):
    if logits.size(1) == 1:
        if loss_type == 'bce':
            return F.binary_cross_entropy_with_logits(logits, target_bin)
        if loss_type in ('bce_dice', 'ce_dice'):
            return bce_dice_loss(logits, target_bin, dice_mode=dice_mode)
        raise ValueError(f'未知的检测损失类型: {loss_type}')
    # 多分类（3 类：0背景 / 1道路 / 2建筑）
    if loss_type == 'ce':
        return F.cross_entropy(logits, target_cls)
    if loss_type in ('ce_dice', 'bce_dice'):
        return ce_dice_loss(logits, target_cls, dice_mode=dice_mode)
    raise ValueError(f'未知的多类检测损失类型: {loss_type}')


def compute_detection_loss(det_out, batch, loss_type='bce', ds_weights=(1.0, 0.5, 0.25),
                           dice_mode='per_sample'):
    """同时支持单张量输出和含深监督 aux 列表的字典输出。"""
    target_bin = batch['mask']
    target_cls = batch.get('mask_cls')
    if isinstance(det_out, dict):
        main_logits = det_out['logits']
        aux_list = det_out.get('aux', [])
    else:
        main_logits = det_out
        aux_list = []

    total = ds_weights[0] * _single_scale_det_loss(main_logits, target_bin, target_cls, loss_type, dice_mode)
    weight_sum = ds_weights[0]
    for idx, aux_logits in enumerate(aux_list):
        w = ds_weights[idx + 1] if (idx + 1) < len(ds_weights) else ds_weights[-1]
        size = aux_logits.shape[-2:]
        sub_bin = F.interpolate(target_bin, size=size, mode='nearest')
        sub_cls = (F.interpolate(target_cls.unsqueeze(1).float(), size=size, mode='nearest').squeeze(1).long()
                   if target_cls is not None else None)
        total = total + w * _single_scale_det_loss(aux_logits, sub_bin, sub_cls, loss_type, dice_mode)
        weight_sum += w
    return total / weight_sum


def detection_foreground_prob(det_out):
    """将单通道二分类 logits 或 3 通道语义 logits 统一转为二值变化前景概率 [B, 1, H, W]。"""
    logits = det_out['logits'] if isinstance(det_out, dict) else det_out
    if logits.size(1) == 1:
        return logits.sigmoid()
    probs = F.softmax(logits, dim=1)
    # 类别 0 为未变化背景，前景概率 = 1 - P(bg) = P(road) + P(building)
    return (1.0 - probs[:, 0:1]).clamp(0.0, 1.0)


def combine_multitask_loss(det_loss, cap_loss, caption_weight=1.0, loss_norm='none', eps=1e-8):
    if loss_norm == 'stop_grad':
        # CoDeRNet Sec. 3.6：利用 stop-gradient 自动对齐两任务损失量级
        return det_loss / (det_loss.detach() + eps) + caption_weight * cap_loss / (cap_loss.detach() + eps)
    if loss_norm == 'none':
        return det_loss + caption_weight * cap_loss
    raise ValueError(f'未知的 loss_norm: {loss_norm}')
