"""Training utilities. No dataset access or execution on import."""
import os
import random
from pathlib import Path
import numpy as np
import torch
from xbdmodel import masked_loss, decode, PixelMetrics
from xbddata import reconstruct_parent


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}


def train_epoch(model, loader, optimizer, scaler, device, accumulation=8,
                amp=False, damage_weights=None):
    """Equal weight per supervised microbatch, including a corrected final tail.

    Empty batches do not advance accumulation. AMP overflow steps are counted,
    never reported as successful optimizer updates. Loss logging is a diagnostic
    mean over supervised microbatches, not a full-image objective.
    """
    if accumulation < 1:
        raise ValueError('accumulation must be positive')
    model.train()
    optimizer.zero_grad(set_to_none=True)
    pending = seen = supervised = skipped = updates = overflows = 0
    total = 0.

    def step(count):
        nonlocal updates, overflows
        scaler.unscale_(optimizer)
        # Loss was divided by accumulation, including a possible short tail.
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(accumulation / count)
                if not scaler.is_enabled() and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError('Nonfinite unscaled gradient; aborting')
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old_scale:
            overflows += 1
        else:
            updates += 1
        optimizer.zero_grad(set_to_none=True)

    for batch in loader:
        seen += 1
        tensors = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            outputs = model(tensors['image'])
            losses = masked_loss(outputs, tensors, damage_weights)
        if not losses['has_supervision']:
            skipped += 1
            continue
        if not torch.isfinite(losses['total']):
            raise FloatingPointError('Nonfinite training loss; aborting')
        total += float(losses['total'].detach())
        supervised += 1
        scaler.scale(losses['total'] / accumulation).backward()
        pending += 1
        if pending == accumulation:
            step(pending)
            pending = 0
        if seen % 128 == 0:
            print(f'Microbatches {seen}; updates {updates}; ignored {skipped}', flush=True)
    if pending:
        step(pending)
    if not supervised:
        raise ValueError('Epoch has no supervised microbatches')
    return dict(microbatches=seen, supervised_microbatches=supervised,
                ignored_microbatches=skipped, optimizer_updates=updates,
                amp_overflow_skipped_updates=overflows,
                mean_supervised_microbatch_loss=total / supervised)


@torch.no_grad()
def validate(model, dataset, device, threshold=.5, amp=False):
    """Reconstruct each validation parent exactly once. Test access is rejected."""
    if dataset.split != 'validation' or dataset.augment:
        raise ValueError('Only unaugmented validation is accepted')
    model.eval()
    groups = {}
    for index, row in enumerate(dataset.rows):
        groups.setdefault(row['parent_id'], []).append(index)
    metrics = PixelMetrics()
    for number, (parent_id, indices) in enumerate(groups.items(), 1):
        tiles = []
        for index in indices:
            sample = dataset[index]
            inputs = torch.from_numpy(sample['image']).unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                outputs = model(inputs)
            logits = torch.cat((outputs['localization_logits'], outputs['damage_logits']), dim=1)
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Nonfinite validation logits')
            tiles.append((dataset.rows[index], logits[0].float().cpu().numpy()))
        parent = dataset.parents[parent_id]
        full = torch.from_numpy(reconstruct_parent(tiles, parent['width'], parent['height'])).unsqueeze(0)
        prediction = decode(dict(localization_logits=full[:, :1], damage_logits=full[:, 1:]), threshold)
        _, masks = dataset._parent(parent_id)
        targets = {key: torch.from_numpy(masks[source]).unsqueeze(0) for key, source in
                   [('damage', 'post_damage'), ('damage_valid', 'post_damage_valid'),
                    ('building', 'post_building'), ('localization_valid', 'post_localization_valid'),
                    ('joint_valid', 'joint_valid')]}
        metrics.update(prediction, targets)
        if number % 25 == 0:
            print(f'Validation parents {number}/{len(groups)}', flush=True)
    result = metrics.compute()
    result['parents_scored'] = len(groups)
    if not groups:
        raise ValueError('Empty validation set')
    return result


def save_checkpoint(path, model, optimizer, scaler, epoch, best_score, provenance):
    """Atomic epoch-boundary checkpoint; local trusted project output only."""
    path = Path(path)
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                   epoch=epoch, best_score=best_score, provenance=provenance,
                   torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                   cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, model, optimizer, scaler, provenance):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['provenance'] != provenance:
        raise ValueError('Checkpoint configuration, source, environment or dataset has changed')
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scaler.load_state_dict(state['scaler'])
    torch.set_rng_state(state['torch_rng'])
    random.setstate(state['python_rng'])
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['epoch'], state['best_score']
