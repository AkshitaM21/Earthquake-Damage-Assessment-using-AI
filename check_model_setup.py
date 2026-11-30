"""Synthetic CPU model/loss checks only; never opens imagery or trains weights."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import unittest
import torch
from xbdmodel import build_model, masked_loss, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/model_setup_v1'))
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Use a new report directory; previous checks are preserved')
    torch.set_num_threads(2)
    suite = unittest.defaultTestLoader.discover('tests', pattern='test_model_setup.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit('Model tests failed; no passed report written')
    reports = []
    for mode in ('post', 'paired'):
        config_path = Path(f'configs/model_{mode}_v1.json')
        config = json.loads(config_path.read_text())
        torch.manual_seed(config['seed'])
        model = build_model(config).cpu()
        image = torch.rand(1, model.input_channels, 256, 256)
        labels = torch.arange(256 * 256).reshape(1, 256, 256) % 5
        valid = torch.ones_like(labels, dtype=torch.bool)
        valid[:, :8, :] = False
        labels[~valid] = 255
        batch = dict(building=((labels >= 1) & (labels <= 4)).float(), damage=labels,
                     damage_valid=valid, localization_valid=valid, joint_valid=valid)
        started = time.perf_counter()
        outputs = model(image)
        losses = masked_loss(outputs, batch, config['damage_weights'])
        if not torch.isfinite(losses['total']):
            raise RuntimeError('Nonfinite synthetic loss')
        losses['total'].backward()  # Gradients only: no optimizer or parameter update.
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError('Missing or nonfinite gradient')
        elapsed = time.perf_counter() - started
        prediction = decode(outputs, config['localization_threshold'])
        if prediction.shape != labels.shape:
            raise RuntimeError('Output shape mismatch')
        reports.append(dict(mode=mode, parameters=sum(p.numel() for p in model.parameters()),
                            input_shape=list(image.shape), output_shapes={k: list(v.shape) for k, v in outputs.items()},
                            finite_gradients=True, synthetic_cpu_forward_backward_seconds=elapsed,
                            config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest()))
    report = dict(status='passed', tests_run=result.testsRun, device='cpu',
                  python=platform.python_version(), torch=torch.__version__,
                  synthetic_forward_backward_ran=True, optimizer_steps=0,
                  real_images_loaded=0, test_images_loaded=0, pretrained_weights_downloaded=False,
                  accuracy_measured=False, gpu_memory_measured=False, models=reports,
                  source_sha256={name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                                 for name in ('xbdmodel.py', 'tests/test_model_setup.py', 'check_model_setup.py')})
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'checks.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
