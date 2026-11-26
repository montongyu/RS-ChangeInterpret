"""人工构造张量仅用于功能断言；不将这些数值作为真实实验指标。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from dataset import binary_mask, collate_fn
from models import Baseline
from utils.vocabulary import Vocabulary, tokenize
from utils.metrics import DetectionMetrics, caption_metrics
from utils.engine import losses
from utils.runtime import load_config, setup_runtime
from utils.checkpoint import save_checkpoint, load_for_inference, restore_rng, carry_best_checkpoints


class DataAndMetricTests(unittest.TestCase):
    def test_mask_mapping_and_reject_unknown(self):
        gray = np.array([[0, 128, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(binary_mask(Image.fromarray(gray)), [[0, 1, 1]])
        np.testing.assert_array_equal(binary_mask(Image.fromarray(np.repeat(gray[..., None], 3, axis=2))), [[0, 1, 1]])
        for invalid in [Image.fromarray(np.array([[1]], dtype=np.uint8)),
                        Image.fromarray(np.array([[[255, 0, 0]]], dtype=np.uint8))]:
            with self.assertRaises(ValueError):
                binary_mask(invalid)

    def test_train_only_vocab_and_tokenization(self):
        vocab = Vocabulary.build([{'split': 'train', 'captions': ["A road, isn't new."]}], min_freq=1)
        self.assertEqual(tokenize("A ROAD, isn't new."), ['a', 'road', "isn't", 'new'])
        self.assertEqual(vocab.encode('unseen', 3), [1, 3, 2])
        with self.assertRaises(ValueError):
            Vocabulary.build([{'split': 'val', 'captions': ['valonly']}])

    def test_detection_global_and_empty(self):
        metric = DetectionMetrics()
        self.assertEqual(metric.compute()['iou'], 0)
        metric.update(torch.tensor([1, 1, 0, 0]), torch.tensor([1, 0, 1, 0]))
        metric.update(torch.zeros(4), torch.zeros(4))
        result = metric.compute()
        self.assertEqual((result['tp'], result['fp'], result['fn'], result['tn']), (1, 1, 1, 5))
        self.assertAlmostEqual(result['iou'], 1 / 3)
        self.assertAlmostEqual(result['f1'], 0.5)

    def test_corpus_bleu_multiple_references(self):
        result = caption_metrics([['one new building is constructed', 'a road is now visible']], ['a road is now visible'])
        self.assertAlmostEqual(result['bleu1'], 1)
        self.assertAlmostEqual(result['bleu4'], 1)
        self.assertAlmostEqual(result['rouge_l'], 1)
        empty = caption_metrics([['a road appears']], [''])
        self.assertEqual(empty['bleu4'], 0)
        self.assertEqual(empty['rouge_l'], 0)

    def test_collate_padding_and_all_references(self):
        common = {'t1': torch.zeros(3, 64, 64), 't2': torch.zeros(3, 64, 64), 'mask': torch.zeros(1, 64, 64)}
        batch = collate_fn([{**common, 'tokens': torch.tensor([1, 4, 2]), 'references': ['a', 'b'], 'name': 'one'},
                            {**common, 'tokens': torch.tensor([1, 2]), 'references': ['c', 'd'], 'name': 'two'}])
        self.assertEqual(batch['tokens'].tolist(), [[1, 4, 2], [1, 2, 0]])
        self.assertEqual(batch['references'], [['a', 'b'], ['c', 'd']])

    def test_carry_best_checkpoint_to_new_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / 'source', Path(directory) / 'target'
            source.mkdir(); target.mkdir()
            minimal = {'format_version': 1, 'epoch': 1,
                       'history': [{'val_iou': 0.4, 'val_bleu4': 0.2, 'val_overall': 0.3}],
                       'best': {'iou': 0.4, 'bleu4': 0.2, 'overall': 0.3}}
            for name in ('best_iou.pt', 'best_bleu4.pt', 'best_overall.pt'):
                torch.save(minimal, source / name)
            carry_best_checkpoints(source / 'last.pt', target, minimal)
            self.assertTrue((target / 'best_iou.pt').is_file())
            self.assertTrue((target / 'best_bleu4.pt').is_file())
            self.assertTrue((target / 'best_overall.pt').is_file())


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config('configs/baseline.yaml')
        setup_runtime({**cls.config, 'device': 'cpu'})
        cls.vocab = Vocabulary(Vocabulary.SPECIAL + ['a', 'road', 'appears'])

    def test_update_alignment_greedy_checkpoint(self):
        config = {**self.config, 'embedding_dim': 16, 'hidden_dim': 16, 'device': 'cpu', 'max_caption_length': 5}
        model = Baseline(len(self.vocab), 16, 16)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        batch = {'t1': torch.randn(2, 3, 65, 67), 't2': torch.randn(2, 3, 65, 67),
                 'mask': torch.randint(0, 2, (2, 1, 65, 67)).float(),
                 'tokens': torch.tensor([[1, 4, 5, 6, 2], [1, 4, 2, 0, 0]])}
        mask_logits, caption_logits = model(batch['t1'], batch['t2'], batch['tokens'][:, :-1])
        self.assertEqual(mask_logits.shape, (2, 1, 65, 67))
        self.assertEqual(caption_logits.shape, (2, 4, len(self.vocab)))
        self.assertEqual(batch['tokens'][:, 1:].tolist(), [[4, 5, 6, 2], [4, 2, 0, 0]])
        d, c, pixels, tokens = losses(mask_logits, caption_logits, batch, 0)
        self.assertEqual(tokens, 6)
        loss = d / pixels + c / tokens
        self.assertTrue(torch.isfinite(loss))
        before = {key: param.detach().clone() for key, param in model.named_parameters()
                  if key in ('encoder.features.0.weight', 'detector.refine.2.weight', 'captioner.output.weight')}
        loss.backward()
        for key, param in model.named_parameters():
            if key in before:
                self.assertIsNotNone(param.grad)
                self.assertGreater(param.grad.abs().sum().item(), 0)
        optimizer.step()
        for key, param in model.named_parameters():
            if key in before:
                self.assertFalse(torch.equal(before[key], param))
        model.eval()
        expected = model.predict(batch['t1'], batch['t2'], self.vocab, 5)
        self.assertLessEqual(expected['token_ids'].shape[1], 5)
        self.assertEqual(expected['masks'].dtype, torch.bool)
        generator = torch.Generator().manual_seed(42)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            save_checkpoint(path, model, optimizer, config, self.vocab, 1, {'iou': 0, 'bleu4': 0}, [], generator)
            restored, vocab, checkpoint = load_for_inference(path, 'cpu')
            actual = restored.predict(batch['t1'], batch['t2'], vocab, 5)
            torch.testing.assert_close(actual['probabilities'], expected['probabilities'], rtol=0, atol=0)
            self.assertEqual(actual['captions'], expected['captions'])
            restore_rng(checkpoint['rng'], generator)
            fresh_optimizer = torch.optim.Adam(restored.parameters())
            fresh_optimizer.load_state_dict(checkpoint['optimizer'])
            self.assertTrue(fresh_optimizer.state)
        # 强制输出 END，验证首步结束而非总跑满最大长度。
        with torch.no_grad():
            model.captioner.output.weight.zero_()
            model.captioner.output.bias.fill_(-10)
            model.captioner.output.bias[self.vocab.end_id] = 10
        ended = model.predict(batch['t1'], batch['t2'], self.vocab, 5)
        self.assertEqual(ended['token_ids'].tolist(), [[2], [2]])
        self.assertEqual(ended['captions'], ['', ''])

    def test_validation_uses_generation(self):
        from utils.engine import run_epoch
        model = Baseline(len(self.vocab), 16, 16).eval()
        mask = torch.zeros(2, 1, 64, 64)
        mask[0, 0, :8, :8] = 1.0
        batch = {'t1': torch.randn(2, 3, 64, 64), 't2': torch.randn(2, 3, 64, 64),
                 'mask': mask, 'tokens': torch.tensor([[1, 4, 2], [1, 4, 2]]),
                 'names': ['one', 'two'], 'references': [['a road appears'], ['a road appears']]}
        with patch.object(model.captioner, 'greedy', return_value=torch.tensor([[4, 5, 6, 2], [4, 5, 6, 2]])) as greedy:
            result, predictions = run_epoch(model, [batch], self.config, self.vocab, 'cpu')
        self.assertEqual(greedy.call_count, 1)
        self.assertEqual([p['caption'] for p in predictions], ['a road appears'] * 2)
        self.assertIn('overall', result)
        self.assertIn('rouge_l', result)
        self.assertEqual((result['changed_samples'], result['unchanged_samples']), (1, 1))
        self.assertIn('changed_bleu4', result)
        self.assertIn('unchanged_bleu4', result)
        self.assertTrue(predictions[0]['has_change'])
        self.assertFalse(predictions[1]['has_change'])
        self.assertIn('iou', predictions[0]['detection'])
        self.assertIn('rouge_l', predictions[0]['caption_metrics'])

    def test_build_model_dispatch_and_scheduler_checkpoint(self):
        from utils.runtime import build_model
        model = build_model({'model_type': 'baseline', 'embedding_dim': 16, 'hidden_dim': 16}, self.vocab)
        self.assertIsInstance(model, Baseline)
        with self.assertRaises(ValueError):
            build_model({'model_type': 'unknown', 'embedding_dim': 16, 'hidden_dim': 16}, self.vocab)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)
        optimizer.step()
        scheduler.step()
        generator = torch.Generator().manual_seed(42)
        config = {**self.config, 'embedding_dim': 16, 'hidden_dim': 16, 'device': 'cpu'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sched.pt'
            save_checkpoint(path, model, optimizer, config, self.vocab, 1,
                            {'iou': 0, 'bleu4': 0, 'overall': 0}, [], generator, scheduler=scheduler)
            _, _, ckpt = load_for_inference(path, 'cpu')
            self.assertIsNotNone(ckpt['scheduler'])
            fresh_opt = torch.optim.Adam(model.parameters(), lr=1e-4)
            fresh_sched = torch.optim.lr_scheduler.CosineAnnealingLR(fresh_opt, T_max=10, eta_min=1e-6)
            fresh_sched.load_state_dict(ckpt['scheduler'])
            self.assertEqual(fresh_sched.last_epoch, scheduler.last_epoch)


if __name__ == '__main__':
    unittest.main()
