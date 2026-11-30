"""Run the two authorized one-epoch development pilots sequentially, with logs."""
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def main():
    root = Path(__file__).resolve().parent
    ledger = root / 'outputs' / 'pilot_pair_v1'
    targets = [root / 'outputs' / f'train_{mode}_pilot_v1' for mode in ('post', 'paired')]
    if ledger.exists() or any(path.exists() for path in targets):
        raise FileExistsError('Pilot outputs already exist; inspect before retrying')
    ledger.mkdir(parents=True)
    runs = []
    for mode, target in zip(('post', 'paired'), targets):
        command = [sys.executable, '-u', 'train_model.py', '--config',
                   f'configs/model_{mode}_v1.json', '--out', str(target),
                   '--epochs', '1', '--device', 'cuda', '--amp']
        entry = dict(mode=mode, command=command, started_utc=datetime.now(timezone.utc).isoformat(),
                     status='running')
        runs.append(entry)
        (ledger / 'runs.json').write_text(json.dumps(runs, indent=2), encoding='utf-8')
        print(f'Starting {mode} pilot', flush=True)
        with (ledger / f'{mode}.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            for line in process.stdout:
                log.write(line); log.flush()
                print(line, end='', flush=True)
            code = process.wait()
        entry.update(status='complete' if code == 0 else 'failed', exit_code=code,
                     finished_utc=datetime.now(timezone.utc).isoformat())
        (ledger / 'runs.json').write_text(json.dumps(runs, indent=2), encoding='utf-8')
        if code:
            raise SystemExit(f'{mode} failed; preserved logs; paired pilot not started')
    print('Both one-epoch pilots completed. Test data was not evaluated.', flush=True)


if __name__ == '__main__':
    main()
