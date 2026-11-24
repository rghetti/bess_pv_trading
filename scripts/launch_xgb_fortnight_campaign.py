"""Launch separate preflight and replay workers for all 14-day periods."""
import argparse
from datetime import date
import calendar
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bess_pv_trading.simulation.continuous import _atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--farm', type=int, choices=(1, 901), required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--forecasts', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    segments = []
    for year, month in [(2025, n) for n in (10, 11, 12)] + [(2026, n) for n in range(1, 10)]:
        last_day = calendar.monthrange(year, month)[1]
        segments.extend([(date(year, month, 1).isoformat(), date(year, month, 15).isoformat()),
                         (date(year, month, 16).isoformat(), date(year, month, last_day).isoformat())])
    _atomic_json(root / 'campaign.json', {'farm': args.farm, 'segments': segments,
        'state_policy': 'independent_50_percent_initial_soc', 'workers': len(segments),
        'solver_threads_per_worker': 1, 'preflight': 'per_segment'})
    repo = Path(__file__).resolve().parents[1]
    for start, end in segments:
        name = f'xgb_halfmonth_{args.farm}_{start}'
        command = ['/home/rghetti/miniforge3/envs/bess/bin/python', '-u',
            str(repo / 'scripts/run_xgb_fortnight_preflight.py'), '--data-root', str(args.data_root.resolve()),
            '--output', str(root), '--forecasts', str(args.forecasts.resolve()), '--farm', str(args.farm),
            '--start', start, '--end', end]
        log = root / f'{start}.log'
        shell = 'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; '
        shell += shlex.join(command) + ' 2>&1 | tee -a ' + shlex.quote(str(log))
        subprocess.run(['tmux', 'new-session', '-d', '-s', name, '-c', str(repo), shell], check=True)
        subprocess.run(['tmux', 'set-option', '-w', '-t', name, 'remain-on-exit', 'on'], check=True)
        print(f'Launched {name}', flush=True)


if __name__ == '__main__':
    main()
