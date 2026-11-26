import random
import shutil
from pathlib import Path

import numpy as np
import torch
from .vocabulary import Vocabulary
from .runtime import build_model


def capture_rng(generator):
    state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [state[0], state[1].tolist(), *state[2:]],
            'torch': torch.get_rng_state(), 'loader': generator.get_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state, generator):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'].cpu())
    generator.set_state(state['loader'].cpu())
    if torch.cuda.is_available() and state['cuda']:
        if len(state['cuda']) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def save_checkpoint(path, model, optimizer, config, vocab, epoch, best, history, generator, scheduler=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'format_version': 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
               'scheduler': scheduler.state_dict() if scheduler is not None else None,
               'config': config, 'vocabulary': vocab.to_dict(), 'epoch': epoch,
               'best': best, 'history': history, 'rng': capture_rng(generator)}
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def read_checkpoint(path, device='cpu'):
    # 只保存张量和基本 Python 类型，可使用 weights_only=True 安全加载。
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('format_version') != 1:
        raise ValueError('不支持该 checkpoint 格式')
    return checkpoint


def load_for_inference(path, device):
    checkpoint = read_checkpoint(path, 'cpu')
    vocab = Vocabulary.from_dict(checkpoint['vocabulary'])
    model = build_model(checkpoint['config'], vocab).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model, vocab, checkpoint


def carry_best_checkpoints(resume_path, output_dir, checkpoint):
    """更换恢复输出目录时，保留可核对的历史最优权重，避免平分时文件丢失。"""
    source, output = Path(resume_path).resolve().parent, Path(output_dir).resolve()
    if source == output:
        return
    for key, filename in [('iou', 'best_iou.pt'), ('bleu4', 'best_bleu4.pt'), ('overall', 'best_overall.pt')]:
        if key not in checkpoint['best']:
            continue
        candidate, target = source / filename, output / filename
        if target.exists():
            continue
        if candidate.is_file():
            prior = read_checkpoint(candidate)
            # 从较早 checkpoint 恢复时，不复制原目录中后来才训练得到的最优模型。
            if prior['epoch'] <= checkpoint['epoch'] and prior['history'] and (
                    prior['history'][-1]['val_' + key] == checkpoint['best'][key]):
                shutil.copy2(candidate, target)
                continue
        print(f'提示：无法找到可核对的历史 {filename}；历史最优值仍保留，'
              '请保留原实验目录，新目录仅在指标严格提高时保存该文件。', flush=True)
