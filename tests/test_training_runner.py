import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import tempfile
from pathlib import Path
import unittest
import torch
from xbdmodel import masked_loss
from xbdtrain import seed_all, train_epoch, save_checkpoint, load_checkpoint, validate


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Conv2d(3, 5, 1)

    def forward(self, x):
        y = self.head(x)
        return dict(localization_logits=y[:, :1], damage_logits=y[:, 1:])


def synthetic_batch(valid=True, seed=1, size=8, channels=3):
    generator = torch.Generator().manual_seed(seed)
    labels = (torch.arange(size * size).reshape(1, size, size) % 5).long()
    eligible = torch.full_like(labels, valid, dtype=torch.bool)
    return dict(image=torch.rand(1, channels, size, size, generator=generator),
                damage=labels, building=(labels > 0).float(), damage_valid=eligible,
                localization_valid=eligible, joint_valid=eligible)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_partial_accumulation_matches_mean_loss_update(self):
        seed_all(9)
        model = TinyModel(); reference = TinyModel()
        reference.load_state_dict(model.state_dict())
        a = torch.optim.SGD(model.parameters(), lr=.01)
        b = torch.optim.SGD(reference.parameters(), lr=.01)
        batches = [synthetic_batch(seed=1), synthetic_batch(seed=2)]
        mean = sum(masked_loss(reference(x['image']), x)['total'] for x in batches) / 2
        mean.backward(); b.step()
        report = train_epoch(model, [batches[0], synthetic_batch(False), batches[1]], a,
                             torch.amp.GradScaler('cuda', enabled=False), torch.device('cpu'), accumulation=8)
        self.assertEqual(report['optimizer_updates'], 1)
        self.assertEqual(report['ignored_microbatches'], 1)
        for x, y in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(x, y, rtol=1e-6, atol=1e-7)

    def test_empty_epoch_does_not_apply_adamw_decay(self):
        model = TinyModel()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=.1, weight_decay=.5)
        with self.assertRaisesRegex(ValueError, 'no supervised'):
            train_epoch(model, [synthetic_batch(False)], optimizer,
                        torch.amp.GradScaler('cuda', enabled=False), torch.device('cpu'))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, original[key]))
        self.assertEqual(len(optimizer.state), 0)

    def test_epoch_checkpoint_resume_reproduces_next_update(self):
        seed_all(17)
        model = TinyModel(); optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        batch = synthetic_batch()
        train_epoch(model, [batch], optimizer, scaler, torch.device('cpu'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pt'
            save_checkpoint(path, model, optimizer, scaler, 1, .25, {'frozen': 'v1'})
            expected_random = torch.rand(4)
            train_epoch(model, [batch], optimizer, scaler, torch.device('cpu'))
            expected = {k: v.clone() for k, v in model.state_dict().items()}
            other = TinyModel(); opt = torch.optim.AdamW(other.parameters(), lr=.001)
            epoch, best = load_checkpoint(path, other, opt, scaler, {'frozen': 'v1'})
            self.assertEqual((epoch, best), (1, .25))
            self.assertTrue(torch.equal(torch.rand(4), expected_random))
            train_epoch(other, [batch], opt, scaler, torch.device('cpu'))
            for key, value in other.state_dict().items():
                self.assertTrue(torch.equal(value, expected[key]))
            with self.assertRaisesRegex(ValueError, 'changed'):
                load_checkpoint(path, other, opt, scaler, {'frozen': 'v2'})

    def test_test_data_rejected_before_read(self):
        class TestDataset:
            split = 'test'
            augment = False
        with self.assertRaisesRegex(ValueError, 'validation'):
            validate(TinyModel(), TestDataset(), torch.device('cpu'))

    def test_validation_reconstructs_and_counts_each_parent_once(self):
        import numpy as np
        from xbddata import grid, crop_pad
        class ValidationDataset:
            split = 'validation'
            augment = False
            parents = {'a': {'width': 7, 'height': 5}}
            rows = list(grid('a', 'validation', 'g', 7, 5, 4))
            def __getitem__(self, index):
                return {'image': crop_pad(np.zeros((3, 5, 7), np.float32), self.rows[index])}
            def _parent(self, parent):
                masks = {key: np.ones((5, 7), np.uint8) for key in
                         ('post_damage', 'post_damage_valid', 'post_building', 'post_localization_valid', 'joint_valid')}
                return {}, masks
        model = TinyModel()
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.copy_(torch.tensor([10., 10., 0., 0., 0.]))
        report = validate(model, ValidationDataset(), torch.device('cpu'))
        self.assertEqual(report['parents_scored'], 1)
        self.assertEqual(report['damage_per_class'][1]['support_pixels'], 35)
        self.assertEqual(report['damage_per_class'][1]['f1'], 1)


if __name__ == '__main__':
    unittest.main()
