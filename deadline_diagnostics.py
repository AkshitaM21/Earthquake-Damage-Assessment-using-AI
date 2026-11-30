"""Bounded training/validation diagnostics. Never opens target test imagery.

Existing checkpoints, configs and reported pilot results remain unchanged.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import default_collate
from xbddata import PatchDataset, TorchPatchDataset
from xbdmodel import build_model, masked_loss, decode, PixelMetrics
from xbdtrain import seed_all, to_device

OUT = Path('outputs/deadline_diagnostics_v1')


def main():
    if OUT.exists():
        raise FileExistsError('Use a new diagnostic output version')
    OUT.mkdir(parents=True)
    torch.set_num_threads(2)
    seed_all(2026)
    device = torch.device('cuda')
    verification = json.loads(Path('data/processed/xbd_v1/verification.json').read_text())
    report = dict(status='running', test_images_loaded=0, diagnostic_only=True,
                  support={split: verification['supervision_pixel_counts'][split]
                           for split in ('train', 'validation')}, checkpoint_diagnostics=[], benchmarks=[])
    def save():
        (OUT / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    save()
    # Fixed randomly selected patches, grouped for bounded I/O, same selection for both modes.
    chosen = {}
    for split in ('train', 'validation'):
        dataset = PatchDataset('data/indexes/xbd_256_v1', split)
        rng = np.random.default_rng(2026)
        chosen[split] = sorted(rng.choice(len(dataset), 32, replace=False).tolist())
    for mode in ('post', 'paired'):
        config = json.loads(Path(f'configs/model_{mode}_v1.json').read_text())
        model = build_model(config).to(device)
        state = torch.load(f'outputs/train_{mode}_pilot_v1/best.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(state['model']); model.eval()
        for split in ('train', 'validation'):
            dataset = PatchDataset(config['index_root'], split, mode=mode)
            adapter = TorchPatchDataset(dataset)
            matrix = torch.zeros((4, 4), dtype=torch.int64)
            metrics = PixelMetrics(); losses = []; identities = []
            started = time.perf_counter()
            with torch.no_grad():
                for index in chosen[split]:
                    sample = adapter[index]; identities.append(sample['patch_id'])
                    batch = to_device(default_collate([sample]), device)
                    with torch.autocast('cuda', dtype=torch.float16):
                        outputs = model(batch['image'])
                    result = masked_loss(outputs, batch)
                    losses.append({k: float(result[k]) for k in ('localization_bce', 'localization_dice', 'damage_ce')})
                    metrics.update(decode(outputs), batch)
                    known = batch['damage_valid'] & (batch['damage'] >= 1) & (batch['damage'] <= 4)
                    truth = batch['damage'][known] - 1
                    predicted = outputs['damage_logits'].argmax(1)[known]
                    matrix += torch.bincount(4 * truth + predicted, minlength=16).reshape(4, 4).cpu()
            report['checkpoint_diagnostics'].append(dict(mode=mode, split=split, patch_ids=identities,
                mean_patch_losses={k: float(np.mean([x[k] for x in losses])) for k in losses[0]},
                ungated_severity_on_true_building_pixels_confusion=matrix.tolist(),
                diagnostic_gated_pixel_metrics=metrics.compute(), seconds=time.perf_counter() - started))
            print(f'Checkpoint diagnostic complete: {mode} {split}', flush=True); save()
        del model, state
    # Isolate GPU compute; these timings exclude disk/loader and use synthetic inputs.
    config = json.loads(Path('configs/model_paired_v1.json').read_text())
    for batch_size in (1, 4, 8):
        seed_all(2026); torch.cuda.empty_cache()
        model = build_model(config).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scaler = torch.amp.GradScaler('cuda')
        labels = (torch.arange(batch_size * 256 * 256).reshape(batch_size, 256, 256) % 5).cuda()
        valid = torch.ones_like(labels, dtype=torch.bool)
        batch = dict(image=torch.rand(batch_size, 6, 256, 256, device=device), damage=labels,
                     building=(labels > 0).float(), damage_valid=valid, localization_valid=valid, joint_valid=valid)
        def step():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = masked_loss(model(batch['image']), batch)['total']
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        for _ in range(3): step()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); started = time.perf_counter()
        for _ in range(8): step()
        torch.cuda.synchronize(); seconds = time.perf_counter() - started
        report['benchmarks'].append(dict(batch_size=batch_size, timed_steps=8, seconds=seconds,
            patches_per_second=8 * batch_size / seconds, peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
            scope='synthetic_GPU_compute_only_not_equivalent_accumulated_objective_or_end_to_end_speed'))
        print('Benchmark batch size', batch_size, flush=True); save()
        del model, optimizer, scaler, batch, labels, valid
    # Select four training patches by label support only from a bounded 256-patch pool.
    dataset = PatchDataset(config['index_root'], 'train', mode='paired')
    adapter = TorchPatchDataset(dataset)
    candidates = list(np.random.default_rng(2026).choice(len(dataset), 256, replace=False))
    selected = {}; best = {label: -1 for label in range(1, 5)}
    for index in sorted(candidates):
        sample = adapter[int(index)]
        for label in range(1, 5):
            count = int(((sample['damage'] == label) & sample['damage_valid']).sum())
            if count > best[label]:
                best[label] = count; selected[label] = sample
    batch = to_device(default_collate([selected[label] for label in range(1, 5)]), device)
    seed_all(2026); model = build_model(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    def score():
        model.eval()
        with torch.no_grad():
            outputs = model(batch['image']); loss = masked_loss(outputs, batch)
            metrics = PixelMetrics(); metrics.update(decode(outputs), batch)
        return dict(loss=float(loss['total']), metrics=metrics.compute())
    initial = score(); started = time.perf_counter()
    for step_number in range(200):
        model.train(); optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            loss = masked_loss(model(batch['image']), batch)['total']
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite tiny learning loss')
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        if (step_number + 1) % 50 == 0: print('Tiny learning diagnostic', step_number + 1, '/200', flush=True)
    report['tiny_learning_check'] = dict(patch_ids=[selected[label]['patch_id'] for label in range(1, 5)],
        target_class_pixels=best, initial=initial, final=score(), optimizer_attempts=200,
        seconds=time.perf_counter()-started, learning_rate=1e-3, batch_size=4,
        note='Training-only memorization check; selected by label counts from fixed 256-patch pool; higher diagnostic learning rate; not validation performance; no weights retained')
    report['status'] = 'complete'; save()
    print('Bounded diagnostics completed; no pilot results overwritten.', flush=True)


if __name__ == '__main__':
    main()
