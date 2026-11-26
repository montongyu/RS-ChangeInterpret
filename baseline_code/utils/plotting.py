from pathlib import Path
import numpy as np


def plot_history(history, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    epochs = [row['epoch'] for row in history]
    for filename, keys, title in [
        ('loss.png', ['train_loss', 'val_loss', 'train_detection_loss', 'val_detection_loss',
                      'train_caption_loss', 'val_caption_loss'], 'Loss'),
        ('iou.png', ['val_iou', 'val_f1'], 'Validation detection'),
        ('bleu.png', ['val_bleu1', 'val_bleu4', 'val_rouge_l'], 'Validation caption metrics (0-1)')]:
        present = [key for key in keys if all(key in row for row in history)]
        if not present:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        for key in present:
            ax.plot(epochs, [row[key] for row in history], label=key, marker='o')
        ax.set(xlabel='Epoch', title=title)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(path / filename, dpi=130)
        plt.close(fig)
