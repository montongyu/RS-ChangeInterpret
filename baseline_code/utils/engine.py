from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw
from dataset import MEAN, STD
from .metrics import DetectionMetrics, caption_metrics, sample_detection_metrics, sample_caption_metrics
from .runtime import write_json


def losses(mask_logits, caption_logits, batch, pad_id):
    # Teacher Forcing 对齐：tokens[:-1] 输入，tokens[1:] 是下一词标签。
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
    # 小分辨率 smoke 仍导出可读的 256 像素展示，不改变独立保存的原始输入尺寸。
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
    total_pixels = total_tokens = sample_count = 0
    metric = DetectionMetrics()
    all_refs, hypotheses, predictions = [], [], []
    saved = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            if training:
                optimizer.zero_grad(set_to_none=True)
            # 验证仍可用 Teacher Forcing 计算 loss，但 BLEU 必须另外自主生成。
            features = model.encode_pair(batch['t1'], batch['t2'])
            mask_logits = model.detector(features, batch['t1'].shape[-2:])
            caption_logits = model.captioner(features, batch['tokens'][:, :-1])
            d, c, pixels, tokens = losses(mask_logits, caption_logits, batch, vocab.pad_id)
            loss = d / pixels + config['caption_weight'] * c / tokens
            if not torch.isfinite(loss):
                raise RuntimeError('出现非有限 loss，停止训练并检查数据/学习率')
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
                optimizer.step()
            total_d += d.detach().item()
            total_c += c.detach().item()
            total_pixels += pixels
            total_tokens += tokens
            sample_count += len(batch['names'])
            if not training:
                mask = mask_logits.sigmoid().ge(config['mask_threshold'])
                metric.update(mask, batch['mask'])
                ids = model.captioner.greedy(features, vocab.start_id, vocab.end_id, config['max_caption_length'])
                captions = [vocab.decode(row) for row in ids.tolist()]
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
    result = {'detection_loss': total_d / total_pixels, 'caption_loss': total_c / total_tokens,
              'samples': sample_count, 'caption_target_tokens': total_tokens}
    result['loss'] = result['detection_loss'] + config['caption_weight'] * result['caption_loss']
    if not training:
        result.update(metric.compute())
        result.update(caption_metrics(all_refs, hypotheses))
        w = config.get('overall_iou_weight', 0.5)
        result['overall'] = w * result['iou'] + (1.0 - w) * result['bleu4']
        changed_idx = [i for i, p in enumerate(predictions) if p['has_change']]
        unchanged_idx = [i for i, p in enumerate(predictions) if not p['has_change']]
        result['changed_samples'] = len(changed_idx)
        result['unchanged_samples'] = len(unchanged_idx)
        for prefix, indices in [('changed', changed_idx), ('unchanged', unchanged_idx)]:
            if indices:
                sub = caption_metrics([all_refs[i] for i in indices], [hypotheses[i] for i in indices])
                for k, v in sub.items():
                    result[f'{prefix}_{k}'] = v
    return result, predictions
