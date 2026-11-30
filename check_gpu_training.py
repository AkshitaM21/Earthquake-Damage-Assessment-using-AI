"""Synthetic CUDA optimizer/memory probe; never accesses the real dataset."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import json
from pathlib import Path
import time
import torch
from xbdmodel import build_model
from xbdtrain import seed_all, train_epoch
from xbdprep.core import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/gpu_training_check_v1'))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Use a new report directory')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no false passed report')
    torch.set_num_threads(2)
    args.out.mkdir(parents=True)
    results = []
    report = dict(status='running', gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), cuda_runtime=torch.version.cuda,
                  real_images_loaded=0, test_images_loaded=0, accuracy_measured=False,
                  synthetic_optimizer_updates=True, retained_trained_weights=False, cases=results,
                  source_hashes={p: sha256(Path(p)) for p in ['xbdmodel.py', 'xbdtrain.py', 'check_gpu_training.py']})
    for mode in ('post', 'paired'):
        for amp in (False, True):
            seed_all(2026)
            gc.collect(); torch.cuda.empty_cache()
            free_before, total = torch.cuda.mem_get_info()
            torch.cuda.reset_peak_memory_stats()
            config_path = Path(f'configs/model_{mode}_v1.json')
            config = json.loads(config_path.read_text())
            case = dict(mode=mode, amp=amp, config_sha256=sha256(config_path),
                        free_before_mib=free_before / 2**20, total_mib=total / 2**20)
            try:
                model = build_model(config).cuda()
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0001, weight_decay=.0001)
                scaler = torch.amp.GradScaler('cuda', enabled=amp)
                labels = (torch.arange(256 * 256).reshape(1, 256, 256) % 5).long()
                valid = torch.ones_like(labels, dtype=torch.bool)
                batch = dict(image=torch.rand(1, model.input_channels, 256, 256), damage=labels,
                             building=(labels > 0).float(), damage_valid=valid,
                             localization_valid=valid, joint_valid=valid)
                initial = next(model.parameters()).detach().clone()
                torch.cuda.synchronize(); start = time.perf_counter()
                stats = train_epoch(model, [batch] * 16, optimizer, scaler, torch.device('cuda'),
                                    accumulation=8, amp=amp)
                torch.cuda.synchronize()
                if stats['optimizer_updates'] < 1 or torch.equal(initial, next(model.parameters())):
                    raise RuntimeError('No effective synthetic update')
                if not all(torch.isfinite(p).all() for p in model.parameters()):
                    raise RuntimeError('Nonfinite parameters')
                case.update(status='passed', training=stats, elapsed_seconds=time.perf_counter() - start,
                            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            except Exception as error:
                case.update(status='failed', error=repr(error))
            results.append(case)
            print(json.dumps(case), flush=True)
            (args.out / 'checks.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            # Drop all probe objects before the next memory measurement.
            model = optimizer = scaler = initial = batch = None
    report['status'] = 'passed' if all(c['status'] == 'passed' for c in results) else 'has_failures'
    (args.out / 'checks.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if report['status'] != 'passed':
        raise SystemExit('One or more cases failed; inspect checks.json')


if __name__ == '__main__':
    main()
