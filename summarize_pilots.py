"""Read completed pilot artifacts; optionally wait for the already-running jobs.

No imagery, model inference, training, test evaluation or external messages.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent
LEDGER = ROOT / 'outputs' / 'pilot_pair_v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def render(runs):
    """Require completed artifacts and internally consistent update counts."""
    sections = ['# One-epoch pilot results', '',
                'These are development validation pixel metrics after one epoch, not earthquake-test accuracy,',
                'building-level scores, official xView2 scores, or evidence of convergence.',
                'Test images were not evaluated by the runner. Both models use the same frozen split.', '']
    records = []
    for mode in ('post', 'paired'):
        entry = next(r for r in runs if r['mode'] == mode)
        if entry['status'] != 'complete' or entry.get('exit_code') != 0:
            raise ValueError(f'{mode} process not complete')
        directory = ROOT / 'outputs' / f'train_{mode}_pilot_v1'
        status = read(directory / 'status.json')
        epoch = read(directory / 'epoch_001.json')
        resolved = read(directory / 'resolved.json')
        if status['status'] != 'complete' or status['completed_epochs'] != 1 or status['test_images_loaded'] != 0:
            raise ValueError(f'{mode} status does not confirm the planned pilot')
        train, val = epoch['training'], epoch['validation']
        if train['microbatches'] != 33536 or val['parents_scored'] != 540:
            raise ValueError('Unexpected pilot coverage; inspect before reporting')
        if train['supervised_microbatches'] + train['ignored_microbatches'] != train['microbatches']:
            raise ValueError('Inconsistent microbatch counts')
        accumulation = resolved['config']['training_proposal_not_executed']['effective_batch_size']
        if train['optimizer_updates'] + train['amp_overflow_skipped_updates'] != math.ceil(train['supervised_microbatches'] / accumulation):
            raise ValueError('Inconsistent optimizer update accounting')
        hashes = {}
        for name in ('best.pt', 'last.pt'):
            path = directory / name
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError('Missing or empty checkpoint')
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        sections += [f'## {mode} baseline', '',
                     f"- Runtime (training + validation + preceding epoch work): {epoch['elapsed_seconds']/60:.1f} minutes.",
                     f"- Optimizer updates: {train['optimizer_updates']}; AMP overflow skips: {train['amp_overflow_skipped_updates']}.",
                     f"- Ignored microbatches: {train['ignored_microbatches']} of {train['microbatches']}.",
                     f"- Validation four-class pixel macro F1: {val['damage_macro_f1_four_classes']:.6f}.", '',
                     '| Damage class | Truth pixels | Predicted pixels | Precision | Recall | F1 |',
                     '| --- | ---: | ---: | ---: | ---: | ---: |']
        def fmt(value):
            return 'undefined' if value is None else f'{value:.6f}'
        flags = []
        for label, row in zip(val['class_order'][1:], val['damage_per_class'][1:]):
            sections.append(f"| {label} | {row['support_pixels']} | {row['predicted_pixels']} | {fmt(row['precision'])} | {fmt(row['recall'])} | {fmt(row['f1'])} |")
            if row['support_pixels'] and row['recall'] == 0:
                flags.append(f'{label}: zero validation recall despite positive support')
            if not row['predicted_pixels']:
                flags.append(f'{label}: no predicted pixels')
        if train['amp_overflow_skipped_updates']:
            flags.append('AMP skipped updates: inspect numerical stability before final experiments')
        sections += ['', f"Building localization pixel F1: {fmt(val['localization_building']['f1'])}.", '',
                     'Review flags: ' + ('; '.join(flags) if flags else 'No zero-recall/missing-prediction flags; this is not a quality certification.'), '']
        records.append(dict(mode=mode, checkpoint_sha256=hashes, flags=flags, epoch=epoch))
    sections += ['## Interpretation', '',
                 'A one-epoch difference is descriptive only. Do not declare either model superior from this pilot.',
                 'Inspect validation class failures, then freeze a matched training budget and any planned ablations.',
                 'Keep the target test locked. Final building-level evaluation and uncertainty remain outstanding.', '']
    return '\n'.join(sections), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    started = time.monotonic()
    report = LEDGER / 'RESULTS.md'
    while True:
        try:
            runs = read(LEDGER / 'runs.json')
        except json.JSONDecodeError:
            # The ledger writer may be replacing its small JSON file now.
            if not args.watch:
                raise
            time.sleep(1)
            continue
        failures = [run for run in runs if run['status'] == 'failed']
        if failures:
            report.write_text('# Pilot stopped\n\nA pilot failed. No completed comparison is claimed.\n\n'
                              + '\n'.join(f"- {run['mode']}: exit code {run['exit_code']}; inspect {run['mode']}.log."
                                          for run in failures) + '\n', encoding='utf-8')
            raise SystemExit('Pilot failure recorded')
        if len(runs) == 2 and all(run['status'] == 'complete' for run in runs):
            text, records = render(runs)
            report.write_text(text, encoding='utf-8')
            (LEDGER / 'review.json').write_text(json.dumps(dict(status='complete',
                generated_utc=datetime.now(timezone.utc).isoformat(), records=records), indent=2), encoding='utf-8')
            print('Both completed pilot artifacts reviewed: ' + str(report), flush=True)
            return
        if not args.watch:
            raise SystemExit('Pilots still running; no results claimed')
        if time.monotonic() - started > 24 * 3600:
            raise SystemExit('Monitor timeout: inspect training logs; completion not confirmed')
        time.sleep(30)


if __name__ == '__main__':
    main()
