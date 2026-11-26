from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw
from dataset import MEAN, STD
from .metrics import DetectionMetrics, caption_metrics, sample_detection_metrics, sample_caption_metrics
from .losses import compute_detection_loss, detection_foreground_prob, combine_multitask_loss
from .runtime import write_json


def losses(mask_logits, caption_logits, batch, pad_id):
    # 保留原始 Baseline 签名，供已有单元测试兼容。
    targets = batch['tokens'][:, 1:]
    detection_sum = F.binary_cross_entropy_with_logits(mask_logits, batch['mask'], reduction='sum')
    caption_sum = F.cross_entropy(caption_logits.reshape(-1, caption_logits.size(-1)),
                                 targets.reshape(-1), ignore_index=pad_id, reduction='sum')
    return detection_sum, caption_sum, batch['mask'].numel(), int(targets.ne(pad_id).sum().item())


def save_case(directory, batch, index, prediction, caption):
    directory = Path(directory) / Path(batch['names'][index]).stem
    directory.mkdir(parents=True, exist_ok=True)
    panels = []
    for key in ('t1', 't2'):
        array = batch[key][index].detach().cpu().permute(1, 2, 0).numpy()
        array = np.clip(np.rint((array * np.array(STD) + np.array(MEAN)) * 255), 0, 255).astype(np.uint8)
        image = Image.fromarray(array)
        image.save(directory / f'{key}.png')
        panels.append(image)
    for key, array in [('gt_mask', batch['mask'][index, 0]), ('pred_mask', prediction[0])]:
        image = Image.fromarray(array.detach().cpu().numpy().astype(np.uint8) * 255)
        image.save(directory / f'{key}.png')
        panels.append(image.convert('RGB'))
    size = max(256, panels[0].width)
    canvas = Image.new('RGB', (size * 4, size + 24), 'white')
    draw = ImageDraw.Draw(canvas)
    for j, (panel, name) in enumerate(zip(panels, ['T1', 'T2', 'GT binary mask', 'Pred binary mask'])):
        panel = panel.resize((size, size), Image.Resampling.BILINEAR if j < 2 else Image.Resampling.NEAREST)
        canvas.paste(panel, (j * size, 24))
        draw.text((j * size + 4, 4), name, fill='black')
    canvas.save(directory / 'comparison.png')
    write_json(directory / 'captions.json', {'name': batch['names'][index],
               'references': batch['references'][index], 'prediction': caption})


def run_epoch(model, loader, config, vocab, device, optimizer=None, sample_dir=None, save_samples=0):
    training = optimizer is not None
    model.train(training)
    total_d = total_c = 0.0
    total_samples_for_d = total_tokens = sample_count = 0
    metric = DetectionMetrics()
    all_refs, hypotheses, predictions = [], [], []
    saved = 0
    det_loss_type = config.get('detection_loss', 'bce')
    loss_norm = config.get('loss_norm', 'none')
    label_smoothing = config.get('label_smoothing', 0.0) if training else 0.0

    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            if training:
                optimizer.zero_grad(set_to_none=True)

            input_tokens = batch['tokens'][:, :-1]
            targets = batch['tokens'][:, 1:]
            det_out, caption_logits = model(batch['t1'], batch['t2'], input_tokens)

            det_loss = compute_detection_loss(det_out, batch, loss_type=det_loss_type,
                                              dice_mode=config.get('dice_mode', 'per_sample'))
            cap_tokens = int(targets.ne(vocab.pad_id).sum().item())
            cap_loss = F.cross_entropy(
                caption_logits.reshape(-1, caption_logits.size(-1)),
                targets.reshape(-1),
                ignore_index=vocab.pad_id,
                label_smoothing=label_smoothing,
            )
            loss = combine_multitask_loss(
                det_loss, cap_loss,
                caption_weight=config['caption_weight'],
                loss_norm=loss_norm if training else 'none',
            )
            if not torch.isfinite(loss):
                raise RuntimeError('出现非有限 loss，停止训练并检查数据/学习率')
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
                optimizer.step()

            bs = len(batch['names'])
            total_d += det_loss.detach().item() * bs
            total_c += cap_loss.detach().item() * cap_tokens
            total_samples_for_d += bs
            total_tokens += cap_tokens
            sample_count += bs

            if not training:
                beam_size = int(config.get('beam_size', 1))
                length_penalty = float(config.get('length_penalty', 0.6))
                if beam_size > 1 and hasattr(model, 'captioner') and hasattr(model.captioner, 'beam_search'):
                    pred_out = model.predict(batch['t1'], batch['t2'], vocab,
                                             max_length=config['max_caption_length'],
                                             threshold=config['mask_threshold'],
                                             beam_size=beam_size,
                                             length_penalty=length_penalty)
                else:
                    pred_out = model.predict(batch['t1'], batch['t2'], vocab,
                                             max_length=config['max_caption_length'],
                                             threshold=config['mask_threshold'])
                mask = pred_out['masks']
                captions = list(pred_out['captions'])
                hard_gate_px = int(config.get('hard_gate_pixels', 0))
                if hard_gate_px > 0:
                    gate_text = config.get('hard_gate_caption', 'the scene is the same as before')
                    for i in range(len(captions)):
                        if int(mask[i].sum().item()) < hard_gate_px:
                            captions[i] = gate_text
                metric.update(mask, batch['mask'])
                all_refs.extend(batch['references'])
                hypotheses.extend(captions)
                for i, caption in enumerate(captions):
                    det = sample_detection_metrics(mask[i], batch['mask'][i])
                    cap = sample_caption_metrics(batch['references'][i], caption)
                    predictions.append({'name': batch['names'][i], 'caption': caption,
                                        'references': batch['references'][i],
                                        'has_change': det['has_change'],
                                        'detection': det, 'caption_metrics': cap})
                    if sample_dir is not None and saved < save_samples:
                        save_case(sample_dir, batch, i, mask[i], caption)
                        saved += 1

    if not sample_count:
        raise ValueError('DataLoader 没有产出任何样本')
    result = {'detection_loss': total_d / total_samples_for_d,
              'caption_loss': total_c / max(1, total_tokens),
              'samples': sample_count, 'caption_target_tokens': total_tokens}
    result['loss'] = result['detection_loss'] + config['caption_weight'] * result['caption_loss']
    if not training:
        result.update(metric.compute())
        cap_result, cider_per_sample = caption_metrics(all_refs, hypotheses, return_per_sample=True)
        result.update(cap_result)
        for pred, score in zip(predictions, cider_per_sample):
            # 逐样本 CIDEr-D 使用整个 split 的文档频率，与 corpus CIDEr 同口径
            pred['caption_metrics']['cider'] = score
        w = config.get('overall_iou_weight', 0.5)
        result['overall'] = w * result['iou'] + (1.0 - w) * result['bleu4']
        changed_idx = [i for i, p in enumerate(predictions) if p['has_change']]
        unchanged_idx = [i for i, p in enumerate(predictions) if not p['has_change']]
        result['changed_samples'] = len(changed_idx)
        result['unchanged_samples'] = len(unchanged_idx)
        for prefix, indices in [('changed', changed_idx), ('unchanged', unchanged_idx)]:
            if indices:
                sub = caption_metrics([all_refs[i] for i in indices], [hypotheses[i] for i in indices])
                # 子集 CIDEr 取全量 IDF 下逐样本得分的均值，避免子集重算文档频率导致口径不一致
                sub['cider'] = float(np.mean([cider_per_sample[i] for i in indices]))
                for k, v in sub.items():
                    result[f'{prefix}_{k}'] = v
    return result, predictions
