"""Compact scratch U-Nets, masked objectives, and pixel diagnostics for xBD.

No downloads, training loops, or dataset access occur on import.
"""
import torch
from torch import nn
from torch.nn import functional as F


def build_model(config):
    """Build only the architecture; proposed optimizer fields are not executed."""
    if config.get('architecture') != 'compact_unet_groupnorm_v1':
        raise ValueError('Unsupported architecture')
    if config.get('pretrained') is not False:
        raise ValueError('This baseline requires explicit pretrained=false')
    return DamageUNet(mode=config['mode'], base_channels=config['base_channels'])


class Block(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(4, outputs), nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(4, outputs), nn.ReLU(inplace=True))


class DamageUNet(nn.Module):
    """Matched post-only/early-fusion models; severity is conditional on building.

Inputs: Bx3xHxW post RGB or Bx6xHxW [pre RGB, post RGB], scaled /255.
Outputs: localization_logits Bx1xHxW and damage_logits Bx4xHxW.
"""
    def __init__(self, mode='paired', base_channels=16):
        super().__init__()
        if mode not in ('paired', 'post'):
            raise ValueError('mode must be paired or post')
        if base_channels < 4 or base_channels % 4:
            raise ValueError('base_channels must be a positive multiple of four')
        self.mode = mode
        self.input_channels = 6 if mode == 'paired' else 3
        widths = [base_channels * 2**i for i in range(5)]
        self.encoder = nn.ModuleList([
            Block(self.input_channels if i == 0 else widths[i-1], width)
            for i, width in enumerate(widths)])
        self.decoder = nn.ModuleList([
            Block(widths[i+1] + widths[i], widths[i]) for i in range(3, -1, -1)])
        self.localization = nn.Conv2d(widths[0], 1, 1)
        self.damage = nn.Conv2d(widths[0], 4, 1)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != self.input_channels:
            raise ValueError('Expected BCHW with the configured input channels')
        if min(image.shape[-2:]) < 16:
            raise ValueError('Spatial dimensions must be at least 16')
        skips = []
        x = image
        for i, block in enumerate(self.encoder):
            if i:
                x = F.max_pool2d(x, 2)
            x = block(x)
            skips.append(x)
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        return {'localization_logits': self.localization(x), 'damage_logits': self.damage(x)}


def masked_loss(outputs, batch, damage_weights=None):
    """BCE + soft Dice + conditional four-class CE, each with unit coefficient.

CE only sees known building pixels (labels 1..4). All-background patches still
    supervise localization. Entirely unsupervised batches require the caller to
    skip the optimizer step (including weight decay); see has_supervision.
    """
    loc = outputs['localization_logits'][:, 0].float()
    severity = outputs['damage_logits'].float()
    target = batch['building'].float()
    valid = batch['localization_valid'].bool() & batch['joint_valid'].bool()
    labels = batch['damage'].long()
    if (loc.shape != target.shape or valid.shape != loc.shape or
            labels.shape != loc.shape or batch['damage_valid'].shape != loc.shape or
            severity.shape != (loc.shape[0], 4, *loc.shape[1:])):
        raise ValueError('Incompatible output or target shapes')
    if ((target[valid] != 0) & (target[valid] != 1)).any():
        raise ValueError('Valid building targets must be binary')
    damage_valid = batch['damage_valid'].bool() & valid
    if ((labels[damage_valid] < 0) | (labels[damage_valid] > 4)).any():
        raise ValueError('Valid damage labels must be 0..4')
    known = damage_valid & (labels >= 1) & (labels <= 4)
    if (target[known] != 1).any():
        raise ValueError('Known severity must belong to a building')
    loc_count, damage_count = int(valid.sum()), int(known.sum())
    # Empty slices retain the graph while ignoring every unsupervised logit.
    zero_loc = loc.reshape(-1)[:0].sum()
    zero_damage = severity.reshape(-1)[:0].sum()
    if loc_count:
        logits, truth = loc[valid], target[valid]
        bce = F.binary_cross_entropy_with_logits(logits, truth)
        probability = logits.sigmoid()
        dice = 1 - (2 * (probability * truth).sum() + 1) / (probability.sum() + truth.sum() + 1)
    else:
        bce = dice = zero_loc
    weights = None
    if damage_weights is not None:
        weights = torch.as_tensor(damage_weights, dtype=torch.float32, device=severity.device)
        if weights.shape != (4,) or not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError('Four finite positive damage weights required')
    ce = (F.cross_entropy(severity.permute(0, 2, 3, 1)[known], labels[known] - 1,
                          weight=weights) if damage_count else zero_damage)
    return {'total': bce + dice + ce, 'localization_bce': bce,
            'localization_dice': dice, 'damage_ce': ce,
            'localization_pixels': loc_count, 'damage_pixels': damage_count,
            'has_supervision': bool(loc_count or damage_count)}


@torch.no_grad()
def decode(outputs, threshold=0.5):
    """Predicted localization gates severity; never use ground-truth footprints."""
    if not 0 < threshold < 1:
        raise ValueError('threshold must be strictly between zero and one')
    building = outputs['localization_logits'][:, 0].sigmoid() >= threshold
    severity = outputs['damage_logits'].argmax(dim=1) + 1
    return torch.where(building, severity, 0)


class PixelMetrics:
    """Aggregate confusion counts, not averaged patch scores. Not official xView2.

    Use reconstructed, unaugmented parent predictions once each. Instances and
    object matching are NOT evaluated by this class.
    """
    def __init__(self):
        self.damage = torch.zeros((5, 5), dtype=torch.int64)
        self.localization = torch.zeros((2, 2), dtype=torch.int64)

    @torch.no_grad()
    def update(self, prediction, batch):
        prediction = torch.as_tensor(prediction).detach().cpu()
        labels = batch['damage'].detach().cpu().long()
        building = batch['building'].detach().cpu()
        lv = batch['localization_valid'].detach().cpu().bool() & batch['joint_valid'].detach().cpu().bool()
        dv = batch['damage_valid'].detach().cpu().bool() & lv
        if any(x.shape != prediction.shape for x in (labels, building, lv, dv)):
            raise ValueError('Metric arrays must have identical shapes')
        if ((prediction < 0) | (prediction > 4) | (prediction != prediction.long())).any():
            raise ValueError('Predictions must be integer classes 0..4')
        if ((labels[dv] < 0) | (labels[dv] > 4)).any():
            raise ValueError('Valid severity targets must be 0..4')
        if ((building[lv] != 0) & (building[lv] != 1)).any():
            raise ValueError('Valid localization targets must be binary')
        prediction = prediction.long()
        self.damage += torch.bincount(5 * labels[dv] + prediction[dv], minlength=25).reshape(5, 5)
        self.localization += torch.bincount(2 * building[lv].long() + (prediction[lv] > 0).long(),
                                            minlength=4).reshape(2, 2)

    def compute(self):
        def per_class(matrix):
            result = []
            for i in range(len(matrix)):
                tp = int(matrix[i, i]); support = int(matrix[i].sum()); predicted = int(matrix[:, i].sum())
                result.append({'support_pixels': support, 'predicted_pixels': predicted,
                               'precision': tp / predicted if predicted else None,
                               'recall': tp / support if support else None,
                               'f1': 2 * tp / (support + predicted) if support + predicted else None,
                               'iou': tp / (support + predicted - tp) if support + predicted - tp else None})
            return result
        damage = per_class(self.damage)
        f1 = [row['f1'] for row in damage[1:]]
        macro = sum(f1) / 4 if all(value is not None for value in f1) else None
        return {'kind': 'custom_pixel_diagnostics_not_official_or_instance_metrics',
                'class_order': ['background', 'no_damage', 'minor', 'major', 'destroyed'],
                'damage_confusion_truth_rows': self.damage.tolist(), 'damage_per_class': damage,
                'damage_macro_f1_four_classes': macro,
                'localization_confusion_truth_rows': self.localization.tolist(),
                'localization_building': per_class(self.localization)[1]}
