import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from dataset import image_tensor
from utils.runtime import resolve_device, setup_runtime, write_json
from utils.checkpoint import load_for_inference


def predict_pair(model, vocab, config, t1_path, t2_path, device, threshold=None, beam_size=None, length_penalty=None):
    with Image.open(t1_path) as a, Image.open(t2_path) as b:
        if a.size != b.size:
            raise ValueError('T1/T2 原始尺寸必须一致，并事先完成配准')
        original_size = a.size
        t1 = image_tensor(a, config['image_size']).unsqueeze(0).to(device)
        t2 = image_tensor(b, config['image_size']).unsqueeze(0).to(device)
    threshold = config['mask_threshold'] if threshold is None else threshold
    if not 0 < threshold < 1:
        raise ValueError('预测阈值必须在 (0,1)')
    beam_size = int(config.get('beam_size', 1) if beam_size is None else beam_size)
    length_penalty = float(config.get('length_penalty', 0.6) if length_penalty is None else length_penalty)
    if beam_size > 1 and hasattr(model, 'captioner') and hasattr(model.captioner, 'beam_search'):
        result = model.predict(t1, t2, vocab, config['max_caption_length'], threshold,
                               beam_size=beam_size, length_penalty=length_penalty)
    else:
        result = model.predict(t1, t2, vocab, config['max_caption_length'], threshold)
    # 对连续概率图恢复原图尺寸后再阈值化；GT 的缩放则始终是最近邻。
    probability = F.interpolate(result['probabilities'], size=original_size[::-1], mode='bilinear', align_corners=False)
    array = probability[0, 0].cpu().numpy()
    return {'probability': array, 'mask': (array >= threshold).astype(np.uint8),
            'caption': result['captions'][0], 'threshold': threshold,
            'beam_size': beam_size, 'length_penalty': length_penalty}


def main():
    parser = argparse.ArgumentParser(description='对一对遥感图像同时预测变化 Mask 和英文描述')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--t1', required=True)
    parser.add_argument('--t2', required=True)
    parser.add_argument('--output-dir', default='outputs/prediction')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--beam-size', type=int, help='束搜索宽度（>1 启用 Beam Search，1 为 Greedy）')
    parser.add_argument('--length-penalty', type=float, help='Beam Search 长度惩罚指数，默认 0.6')
    args = parser.parse_args()
    device = resolve_device(args.device)
    model, vocab, checkpoint = load_for_inference(args.checkpoint, device)
    setup_runtime({**checkpoint['config'], 'device': str(device)})
    result = predict_pair(model, vocab, checkpoint['config'], args.t1, args.t2, device,
                          args.threshold, args.beam_size, args.length_penalty)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'probability.npy', result['probability'])
    Image.fromarray(np.rint(result['probability'] * 255).astype(np.uint8)).save(output / 'probability.png')
    Image.fromarray(result['mask'] * 255).save(output / 'mask.png')
    write_json(output / 'caption.json', {'caption': result['caption'], 'threshold': result['threshold'],
               't1': str(args.t1), 't2': str(args.t2), 'checkpoint_epoch': checkpoint['epoch'],
               'checkpoint_from_limited_training': bool(checkpoint['config'].get('limit_train') or checkpoint['config'].get('limit_val'))})
    print(f'Caption: {result["caption"]}\nSaved to {output.resolve()}')


if __name__ == '__main__':
    main()
