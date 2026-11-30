"""Explicit training entry point. Never loads test imagery or tunes on test."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import platform
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader
from xbdprep.core import sha256
from xbddata import PatchDataset, TorchPatchDataset, ParentGroupedSampler
from xbdmodel import build_model
from xbdtrain import seed_all, train_epoch, validate, save_checkpoint, load_checkpoint


def write_json_atomic(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--amp', action='store_true', help='CUDA float16 with dynamic loss scaling')
    parser.add_argument('--resume', action='store_true', help='Resume last completed epoch in --out')
    args = parser.parse_args()
    if args.epochs < 1 or (args.amp and args.device != 'cuda'):
        parser.error('Positive epochs and CUDA for AMP required')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no silent CPU fallback')
    config = json.loads(args.config.read_text())
    proposed = config['training_proposal_not_executed']
    if (proposed['optimizer'] != 'AdamW' or proposed['microbatch_size'] != 1 or
            proposed['num_workers'] != 0 or proposed['effective_batch_size'] < 1 or
            config['patch_size'] != 256 or config['input_scaling'] != 'uint8_divide_by_255' or
            config['loss'] != 'masked_bce_plus_dice_plus_conditional_ce'):
        raise ValueError('Unsupported training configuration')
    if args.resume:
        if not (args.out / 'last.pt').is_file():
            raise FileNotFoundError('No completed epoch checkpoint to resume')
    elif args.out.exists():
        raise FileExistsError('Use a new output directory or --resume')
    seed_all(config['seed'])
    torch.set_num_threads(2)
    device = torch.device(args.device)
    train = PatchDataset(config['index_root'], 'train', mode=config['mode'], augment=True, seed=config['seed'])
    validation = PatchDataset(config['index_root'], 'validation', mode=config['mode'])
    if any(int(row['size']) != config['patch_size'] for row in train.rows + validation.rows):
        raise ValueError('Patch index resolution differs from config')
    index = Path(config['index_root'])
    provenance = dict(config=config, epochs=args.epochs, device=args.device, amp=args.amp,
                      python=platform.python_version(), torch=str(torch.__version__),
                      gpu=torch.cuda.get_device_name() if device.type == 'cuda' else None,
                      selection='maximum_validation_four_severity_pixel_macro_f1_first_tie',
                      source_hashes={p: sha256(Path(p)) for p in
                                     ['train_model.py', 'xbdtrain.py', 'xbdmodel.py', 'xbddata.py', 'xbdprep/core.py']},
                      index_hashes={p: sha256(index / p) for p in ['run.json', 'parents.json', 'train.csv', 'validation.csv']})
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=proposed['learning_rate'], weight_decay=proposed['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    start, best = 0, -1.
    if args.resume:
        start, best = load_checkpoint(args.out / 'last.pt', model, optimizer, scaler, provenance)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json_atomic(args.out / 'resolved.json', provenance)
    write_json_atomic(args.out / 'status.json', dict(status='running', completed_epochs=start))
    try:
        for epoch in range(start, args.epochs):
            started = time.perf_counter()
            train.set_epoch(epoch)
            loader = DataLoader(TorchPatchDataset(train), batch_size=1, num_workers=0,
                                sampler=ParentGroupedSampler(train, shuffle=True),
                                generator=torch.Generator().manual_seed(config['seed'] + epoch))
            print(f'Epoch {epoch + 1}/{args.epochs}', flush=True)
            stats = train_epoch(model, loader, optimizer, scaler, device,
                                accumulation=proposed['effective_batch_size'], amp=args.amp,
                                damage_weights=config['damage_weights'])
            scores = validate(model, validation, device, config['localization_threshold'], args.amp)
            score = scores['damage_macro_f1_four_classes']
            if score is None:
                raise ValueError('Selection metric undefined: no silent alternative metric')
            improved = score > best
            best = max(score, best)
            write_json_atomic(args.out / f'epoch_{epoch + 1:03d}.json',
                              dict(epoch=epoch + 1, training=stats, validation=scores,
                                   elapsed_seconds=time.perf_counter() - started, best_score=best))
            if improved:
                save_checkpoint(args.out / 'best.pt', model, optimizer, scaler, epoch + 1, best, provenance)
            save_checkpoint(args.out / 'last.pt', model, optimizer, scaler, epoch + 1, best, provenance)
            write_json_atomic(args.out / 'status.json', dict(status='running', completed_epochs=epoch + 1))
        write_json_atomic(args.out / 'status.json', dict(status='complete', completed_epochs=args.epochs,
                                                        test_images_loaded=0, best_validation_pixel_macro_f1=best))
    except BaseException as error:
        write_json_atomic(args.out / 'status.json', dict(status='interrupted_or_failed', error=repr(error),
                          recovery='Resume last completed epoch; partial epoch is replayed'))
        raise


if __name__ == '__main__':
    main()
