"""针对 ImprovedModel 及全部新增改进模块的功能单元测试。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset import multiclass_mask
from models import ImprovedModel
from utils.augmentation import remap_caption_direction
from utils.checkpoint import save_checkpoint, load_for_inference
from utils.losses import (compute_detection_loss, combine_multitask_loss, detection_foreground_prob,
                          ce_dice_loss, bce_dice_loss)
from utils.metrics import caption_metrics, cider_d
from utils.runtime import load_config, build_model, setup_runtime
from utils.vocabulary import Vocabulary


class ImprovedModuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = Vocabulary(Vocabulary.SPECIAL + ['a', 'building', 'road', 'appears', 'left', 'right'])

    def test_multiclass_mask_mapping(self):
        arr = np.array([[0, 128, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(multiclass_mask(Image.fromarray(arr)), [[0, 1, 2]])

    def test_directional_caption_remapping(self):
        s = 'a building appeared in the upper left corner and a road on the right'
        self.assertEqual(
            remap_caption_direction(s, hflip=True),
            'a building appeared in the upper right corner and a road on the left',
        )
        self.assertEqual(
            remap_caption_direction('a house on the top left', vflip=True),
            'a house on the bottom left',
        )
        self.assertEqual(
            remap_caption_direction('a road on the left was removed', rot90_k=1),
            'a road on the bottom was removed',
        )
        # 旋转 4 次（360 度）回到原句
        self.assertEqual(
            remap_caption_direction('a building at the upper left', rot90_k=4),
            'a building at the upper left',
        )

    def test_all_configs_build_and_forward_backward(self):
        cfg_dir = Path('configs')
        for name in ('ablation_1_directional.yaml', 'ablation_2_nnunet_ds.yaml',
                     'ablation_3_self_attn.yaml', 'improved.yaml', 'improved_transformer.yaml',
                     'improved_transformer_dicefix.yaml', 'improved_transformer_dicefix_mscap.yaml'):
            cfg = load_config(cfg_dir / name)
            cfg['embedding_dim'] = 32
            cfg['hidden_dim'] = 32
            cfg['pretrained'] = False
            cfg['device'] = 'cpu'
            setup_runtime(cfg)
            model = build_model(cfg, self.vocab, initialize_pretrained=False)
            self.assertIsInstance(model, ImprovedModel)

            t1 = torch.randn(2, 3, 64, 64)
            t2 = torch.randn(2, 3, 64, 64)
            mask_cls = torch.randint(0, 3, (2, 64, 64))
            mask_bin = (mask_cls > 0).float().unsqueeze(1)
            tokens = torch.tensor([[1, 4, 5, 7, 2], [1, 4, 6, 2, 0]])
            batch = {'t1': t1, 't2': t2, 'mask': mask_bin, 'mask_cls': mask_cls, 'tokens': tokens}

            model.train()
            det_out, cap_logits = model(t1, t2, tokens[:, :-1])
            expected_ch = cfg.get('num_classes', 1)
            self.assertEqual(det_out['logits'].shape, (2, expected_ch, 64, 64))
            if cfg.get('deep_supervision', False) and cfg.get('detector_type') == 'nnunet':
                self.assertEqual(len(det_out['aux']), 2)
            self.assertEqual(cap_logits.shape, (2, 4, len(self.vocab)))

            det_loss = compute_detection_loss(det_out, batch, loss_type=cfg['detection_loss'],
                                              dice_mode=cfg['dice_mode'])
            cap_loss = torch.nn.functional.cross_entropy(
                cap_logits.reshape(-1, len(self.vocab)), tokens[:, 1:].reshape(-1), ignore_index=0)
            total = combine_multitask_loss(det_loss, cap_loss, cfg['caption_weight'], cfg['loss_norm'])
            self.assertTrue(torch.isfinite(total))
            total.backward()

            # 推理与前景概率合并检查
            model.eval()
            pred = model.predict(t1, t2, self.vocab, max_length=6)
            self.assertEqual(pred['probabilities'].shape, (2, 1, 64, 64))
            self.assertTrue((pred['probabilities'] >= 0).all() and (pred['probabilities'] <= 1).all())
            self.assertEqual(pred['masks'].dtype, torch.bool)
            self.assertEqual(len(pred['captions']), 2)
            if cfg.get('use_self_attn', False):
                self.assertIn('attn_map', pred)
                self.assertEqual(pred['attn_map'].shape, (2, 1, 64, 64))
            if cfg.get('use_coder_routing', False):
                self.assertIn('routing_mask', pred)
                self.assertEqual(pred['routing_mask'].shape, (2, 1, 64, 64))

    def test_improved_checkpoint_roundtrip(self):
        for cfg_name in ('configs/improved.yaml', 'configs/improved_transformer_dicefix_mscap.yaml'):
            cfg = load_config(cfg_name)
            cfg['embedding_dim'] = 32
            cfg['hidden_dim'] = 32
            cfg['pretrained'] = False
            cfg['device'] = 'cpu'
            model = build_model(cfg, self.vocab, initialize_pretrained=False).eval()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            generator = torch.Generator().manual_seed(42)
            t1, t2 = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)
            expected = model.predict(t1, t2, self.vocab, max_length=6)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'improved.pt'
                save_checkpoint(path, model, optimizer, cfg, self.vocab, 1,
                                {'iou': 0.5, 'bleu4': 0.4, 'overall': 0.45}, [], generator)
                restored, vocab, _ = load_for_inference(path, 'cpu')
                actual = restored.predict(t1, t2, vocab, max_length=6)
                torch.testing.assert_close(actual['probabilities'], expected['probabilities'], rtol=0, atol=0)
                self.assertEqual(actual['captions'], expected['captions'])

    # ---------------- Dice 修正 ----------------
    def test_batch_fg_dice_ignores_absent_classes(self):
        torch.manual_seed(0)
        logits = torch.randn(4, 3, 16, 16, requires_grad=True)
        empty = torch.zeros(4, 16, 16, dtype=torch.long)
        ce = torch.nn.functional.cross_entropy(logits, empty)
        # batch 内没有任何前景：修正版只剩 CE；旧版会额外加上约 2/3 的缺席类常数项
        torch.testing.assert_close(ce_dice_loss(logits, empty, dice_mode='batch_fg'), ce)
        self.assertGreater(ce_dice_loss(logits, empty, dice_mode='per_sample').item(), ce.item() + 0.5)
        # 较自信的预测（只有建筑类出现，logits=6 时主类概率约 99.5%）：
        # batch_fg 跳过缺席的道路类，loss 接近 0；per_sample 对缺席类仍计入接近 1 的 Dice 惩罚
        target = torch.zeros(2, 16, 16, dtype=torch.long)
        target[0, 4:8, 4:8] = 2
        confident = torch.nn.functional.one_hot(target, 3).permute(0, 3, 1, 2).float() * 6.0
        loss = ce_dice_loss(confident, target, dice_mode='batch_fg')
        self.assertLess(loss.item(), 0.05)
        self.assertGreater(ce_dice_loss(confident, target, dice_mode='per_sample').item(), 0.3)
        ce_dice_loss(logits, target.repeat(2, 1, 1), dice_mode='batch_fg').backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_batch_fg_binary_dice_and_deep_supervision(self):
        logits = torch.full((2, 1, 8, 8), -20.0)
        empty = torch.zeros(2, 1, 8, 8)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, empty)
        torch.testing.assert_close(bce_dice_loss(logits, empty, dice_mode='batch_fg'), bce)
        with self.assertRaises(ValueError):
            bce_dice_loss(logits, empty, dice_mode='unknown')
        det_out = {'logits': torch.randn(2, 3, 16, 16), 'aux': [torch.randn(2, 3, 4, 4), torch.randn(2, 3, 2, 2)]}
        mask_cls = torch.zeros(2, 16, 16, dtype=torch.long)
        mask_cls[1, :8, :8] = 1
        batch = {'mask': (mask_cls > 0).float().unsqueeze(1), 'mask_cls': mask_cls}
        loss = compute_detection_loss(det_out, batch, loss_type='ce_dice', dice_mode='batch_fg')
        self.assertTrue(torch.isfinite(loss))

    # ---------------- CIDEr-D ----------------
    def test_cider_d_properties(self):
        refs = [['a building appears on the left', 'one house is built on the left side'],
                ['the scene is the same as before', 'nothing has changed'],
                ['a road is built across the bareland', 'a new road appears']]
        hyps_good = ['a building appears on the left', 'the scene is the same as before', 'a road is built']
        hyps_bad = ['the scene is the same as before', 'a road is built', 'a building appears on the left']
        tok = lambda groups: [[c.split() for c in g] for g in groups]
        good_mean, per_sample = cider_d(tok(refs), [h.split() for h in hyps_good])
        bad_mean, _ = cider_d(tok(refs), [h.split() for h in hyps_bad])
        self.assertGreater(good_mean, bad_mean)
        self.assertEqual(len(per_sample), 3)
        self.assertAlmostEqual(good_mean, float(np.mean(per_sample)))
        self.assertEqual(cider_d(tok(refs), [[], [], []])[0], 0.0)
        # 若环境中的 nltk 兼容当前 Python 版本，也验证 caption_metrics 返回 cider
        try:
            good = caption_metrics(refs, hyps_good)
            _, scores = caption_metrics(refs, hyps_good, return_per_sample=True)
            self.assertIn('cider', good)
            self.assertAlmostEqual(good['cider'], good_mean)
            self.assertEqual(len(scores), 3)
        except TypeError as exc:
            if '_normalize' not in str(exc):
                raise

    # ---------------- 多尺度描述记忆 ----------------
    def test_multiscale_caption_memory(self):
        cfg = load_config('configs/improved_transformer_dicefix_mscap.yaml')
        cfg.update({'embedding_dim': 32, 'hidden_dim': 32, 'pretrained': False, 'device': 'cpu'})
        model = build_model(cfg, self.vocab, initialize_pretrained=False)
        self.assertTrue(model.captioner.use_multiscale)
        t1, t2 = torch.randn(2, 3, 128, 128), torch.randn(2, 3, 128, 128)
        tokens = torch.tensor([[1, 4, 5, 7, 2], [1, 4, 6, 2, 0]])
        model.train()
        det_out, logits = model(t1, t2, tokens[:, :-1])
        self.assertEqual(logits.shape, (2, 4, len(self.vocab)))
        self.assertIn('d8', det_out['feats'])
        # 描述损失的梯度应能回传到检测解码器（未 detach）
        model.zero_grad()
        logits.sum().backward()
        self.assertIsNotNone(model.detector.dec2.block[0].weight.grad)
        self.assertGreater(model.detector.dec2.block[0].weight.grad.abs().sum().item(), 0)
        # 视觉 token 数 = 64 + 16*16
        vis, prob_tokens, attn = model.captioner.encode_visual(
            torch.randn(2, 512, 4, 4), torch.rand(2, 1, 128, 128), None, torch.randn(2, 128, 16, 16))
        self.assertEqual(vis.shape, (2, 64 + 256, 32))
        self.assertEqual(prob_tokens.shape, (2, 64 + 256))
        self.assertEqual(attn.shape, (2, 1, 16, 16))
        self.assertAlmostEqual(attn.sum(dim=(1, 2, 3))[0].item(), 1.0, places=4)
        model.eval()
        for beam in (1, 3):
            pred = model.predict(t1, t2, self.vocab, max_length=6, beam_size=beam)
            self.assertEqual(len(pred['captions']), 2)
            self.assertEqual(pred['attn_map'].shape, (2, 1, 128, 128))
        # detach 选项：描述梯度不进入检测解码器
        cfg['caption_ms_detach'] = True
        model = build_model(cfg, self.vocab, initialize_pretrained=False).train()
        _, logits = model(t1, t2, tokens[:, :-1])
        logits.sum().backward()
        self.assertIsNone(model.detector.dec2.block[0].weight.grad)
        # 旧 checkpoint 配置（无该字段）不应创建任何多尺度参数
        old = build_model(load_config('configs/improved_transformer.yaml'), self.vocab)
        self.assertFalse(any('ms_' in n for n, _ in old.named_parameters()))


if __name__ == '__main__':
    unittest.main()
