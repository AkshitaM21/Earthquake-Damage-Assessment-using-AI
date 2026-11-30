import unittest
import torch
from xbdmodel import DamageUNet, build_model, masked_loss, decode, PixelMetrics


def batch(labels):
    labels = torch.tensor(labels, dtype=torch.long).reshape(1, 2, 3)
    valid = labels != 255
    return dict(damage=labels, damage_valid=valid,
                building=((labels > 0) & valid).float(),
                localization_valid=valid.clone(), joint_valid=torch.ones_like(valid))


class ModelSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_models_shapes_backward_and_no_batchnorm(self):
        for mode, channels in [('post', 3), ('paired', 6)]:
            torch.manual_seed(2026)
            model = DamageUNet(mode)
            self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()))
            outputs = model(torch.rand(1, channels, 33, 35))
            self.assertEqual(outputs['damage_logits'].shape, (1, 4, 33, 35))
            self.assertEqual(outputs['localization_logits'].shape, (1, 1, 33, 35))
            sum(x.square().mean() for x in outputs.values()).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_masked_logits_do_not_affect_loss_or_gradient(self):
        targets = batch([0, 1, 2, 3, 4, 255])
        loc = torch.zeros(1, 1, 2, 3, requires_grad=True)
        damage = torch.zeros(1, 4, 2, 3, requires_grad=True)
        outputs = dict(localization_logits=loc, damage_logits=damage)
        result = masked_loss(outputs, targets)
        self.assertEqual(result['damage_pixels'], 4)
        self.assertEqual(result['localization_pixels'], 5)
        result['total'].backward()
        self.assertEqual(float(loc.grad[0, 0, 1, 2]), 0)
        self.assertEqual(float(damage.grad[:, :, 1, 2].abs().sum()), 0)
        self.assertEqual(float(damage.grad[:, :, 0, 0].abs().sum()), 0)
        changed = {k: v.detach().clone() for k, v in outputs.items()}
        for value in changed.values():
            value[:, :, 1, 2] = 10000
        self.assertAlmostEqual(float(result['total']), float(masked_loss(changed, targets)['total']))

    def test_empty_supervision_and_background(self):
        outputs = dict(localization_logits=torch.zeros(1, 1, 2, 3, requires_grad=True),
                       damage_logits=torch.zeros(1, 4, 2, 3, requires_grad=True))
        result = masked_loss(outputs, batch([255] * 6))
        self.assertFalse(result['has_supervision'])
        self.assertEqual(float(result['total']), 0)
        result['total'].backward()
        self.assertTrue(all(torch.count_nonzero(v.grad) == 0 for v in outputs.values()))
        result = masked_loss(outputs, batch([0] * 6))
        self.assertTrue(result['has_supervision'])
        self.assertGreater(float(result['localization_bce']), 0)
        self.assertEqual(float(result['damage_ce']), 0)

    def test_decode_does_not_use_true_building(self):
        outputs = dict(localization_logits=torch.full((1, 1, 2, 3), -10.),
                       damage_logits=torch.zeros(1, 4, 2, 3))
        outputs['damage_logits'][:, 3] = 10
        self.assertTrue((decode(outputs) == 0).all())
        outputs['localization_logits'].fill_(10)
        self.assertTrue((decode(outputs) == 4).all())

    def test_metrics_perfect_misses_and_false_positives(self):
        targets = batch([0, 1, 2, 3, 4, 255])
        metrics = PixelMetrics()
        metrics.update(torch.tensor([[[0, 1, 2], [3, 4, 4]]]), targets)
        self.assertEqual(metrics.compute()['damage_macro_f1_four_classes'], 1)
        self.assertEqual(int(metrics.damage.sum()), 5)
        metrics = PixelMetrics()
        metrics.update(torch.zeros_like(targets['damage']), targets)
        report = metrics.compute()
        self.assertEqual(report['damage_per_class'][4]['recall'], 0)
        self.assertEqual(report['damage_macro_f1_four_classes'], 0)
        metrics = PixelMetrics()
        metrics.update(torch.full_like(targets['damage'], 4), targets)
        self.assertAlmostEqual(metrics.compute()['damage_per_class'][4]['precision'], .2)

    def test_unknown_building_localization_only(self):
        targets = batch([255] * 6)
        targets['building'].fill_(1)
        targets['localization_valid'].fill_(True)
        metrics = PixelMetrics()
        metrics.update(torch.zeros_like(targets['damage']), targets)
        report = metrics.compute()
        self.assertEqual(report['localization_building']['recall'], 0)
        self.assertIsNone(report['damage_macro_f1_four_classes'])
        outputs = dict(localization_logits=torch.zeros(1, 1, 2, 3), damage_logits=torch.zeros(1, 4, 2, 3))
        result = masked_loss(outputs, targets)
        self.assertEqual(result['damage_pixels'], 0)
        self.assertEqual(result['localization_pixels'], 6)

    def test_joint_coverage_overrides_other_validity(self):
        targets = batch([0, 1, 2, 3, 4, 0])
        targets['joint_valid'].fill_(False)
        outputs = dict(localization_logits=torch.zeros(1, 1, 2, 3), damage_logits=torch.zeros(1, 4, 2, 3))
        self.assertFalse(masked_loss(outputs, targets)['has_supervision'])
        metrics = PixelMetrics()
        metrics.update(torch.ones_like(targets['damage']), targets)
        self.assertEqual(int(metrics.damage.sum() + metrics.localization.sum()), 0)

    def test_ce_class_order_and_weighted_mean(self):
        targets = batch([0, 1, 2, 3, 4, 255])
        logits = torch.zeros(1, 4, 2, 3)
        for flat_index, label in enumerate([0, 1, 2, 3, 4, 255]):
            if 1 <= label <= 4:
                logits[0, label - 1, flat_index // 3, flat_index % 3] = float(label)
        outputs = dict(localization_logits=torch.zeros(1, 1, 2, 3), damage_logits=logits)
        weights = [1., 2., 3., 4.]
        import math
        expected = sum(w * math.log(1 + 3 * math.exp(-w)) for w in weights) / sum(weights)
        self.assertAlmostEqual(float(masked_loss(outputs, targets, weights)['damage_ce']), expected, places=6)
        with self.assertRaises(ValueError):
            masked_loss(outputs, targets, [1, 0, 1, 1])

    def test_config_and_input_contracts(self):
        with self.assertRaises(ValueError):
            build_model({'architecture': 'compact_unet_groupnorm_v1', 'pretrained': True})
        with self.assertRaises(ValueError):
            DamageUNet('other')
        with self.assertRaises(ValueError):
            DamageUNet('post')(torch.zeros(1, 6, 32, 32))

    def test_metrics_add_counts_instead_of_averaging_scores(self):
        targets = batch([0, 1, 2, 3, 4, 255])
        prediction = torch.tensor([[[0, 1, 2], [0, 4, 0]]])
        metrics = PixelMetrics()
        metrics.update(prediction, targets)
        first = metrics.damage.clone()
        metrics.update(prediction, targets)
        self.assertTrue(torch.equal(metrics.damage, first * 2))
        self.assertEqual(metrics.compute()['damage_per_class'][3]['recall'], 0)


if __name__ == '__main__':
    unittest.main()
