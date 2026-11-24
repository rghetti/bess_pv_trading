"""Prepare an annual farm archive and launch independent 14-day replays in tmux."""
import argparse
import json
from pathlib import Path
import pickle
import shlex
import subprocess

from run_da_ida1_xbid_2026 import check_coverage, file_sha256, pinned_price_sources, source_sha256
from run_xbid_annual_benchmark import END, OVERLAY, START, prepare_farm, save_prepared, study_config
from run_xbid_monthly_cap_comparison import select_month
from bess_pv_trading.simulation.continuous import _atomic_json
from bess_pv_trading.simulation.continuous_inputs import _fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--farm', type=int, choices=(1, 901), required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--forecasts', type=Path, required=True)
    args = parser.parse_args()
    data, root = args.data_root.resolve(), args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = study_config(data, args.farm)
    check_coverage({args.farm: config}, START, END)
    pins = pinned_price_sources(config)
    pins['xbid_sha256'] = file_sha256(data / config['xbid']['database'])
    pins['enhanced_da_sha256'] = file_sha256(data / OVERLAY)
    export = json.loads((data / OVERLAY.with_name('manifest.json')).read_text())
    if pins['enhanced_da_sha256'] != export['predictions_sha256']:
        raise ValueError('Enhanced DA forecast checksum mismatch')
    annual_script = Path(__file__).with_name('run_xbid_annual_benchmark.py')
    pilot_script = Path(__file__).with_name('run_xbid_imbalance_dp_pilot.py')
    code = _fingerprint([source_sha256(), file_sha256(annual_script), file_sha256(pilot_script)])
    annual = root / 'annual_inputs'
    receipt = prepare_farm(data, annual, args.farm, pins, code)
    source = receipt['caches']['enhanced']
    if file_sha256(Path(source['path'])) != source['sha256']:
        raise ValueError('Prepared annual cache checksum mismatch')
    with Path(source['path']).open('rb') as stream:
        prepared = pickle.load(stream)
    if prepared['input_fingerprint'] != source['input_fingerprint'] or len(receipt['days']) != 365:
        raise ValueError('Prepared annual archive identity or coverage mismatch')
    segments = [receipt['days'][i:i + 14] for i in range(0, len(receipt['days']), 14)]
    caches = root / 'segments'
    for days in segments:
        segment = days[0]
        folder = caches / segment
        folder.mkdir(parents=True, exist_ok=True)
        monthly = select_month(prepared, days)
        cache = save_prepared(folder / 'enhanced.pkl', monthly)
        _atomic_json(folder / 'preflight.json', {'days': days, 'caches': {'enhanced': cache},
            'skipped_auctions': {day: receipt['skipped_auctions'][day] for day in days
                                 if day in receipt['skipped_auctions']}})
        print(f'Farm {args.farm}: prepared {days[0]} to {days[-1]}', flush=True)
    del prepared
    _atomic_json(root / 'campaign.json', {'farm': args.farm, 'segments': segments,
        'source_pins': pins, 'forecast_sha256': file_sha256(args.forecasts),
        'state_policy': 'independent_50_percent_initial_soc', 'workers': len(segments),
        'solver_threads_per_worker': 1})
    repo = Path(__file__).resolve().parents[1]
    for days in segments:
        segment = days[0]
        name = f'xgb_fortnight_{args.farm}_{segment}'
        command = ['/home/rghetti/miniforge3/envs/bess/bin/python', '-u',
            str(repo / 'scripts/run_lightgbm_intrinsic_month.py'), '--data-root', str(data),
            '--cache-root', str(caches), '--output', str(root / 'runs'), '--forecasts', str(args.forecasts.resolve()),
            '--month', segment, '--farm', str(args.farm)]
        log = root / f'{segment}.log'
        shell = 'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; '
        shell += shlex.join(command) + ' 2>&1 | tee -a ' + shlex.quote(str(log))
        subprocess.run(['tmux', 'new-session', '-d', '-s', name, '-c', str(repo), shell], check=True)
        subprocess.run(['tmux', 'set-option', '-w', '-t', name, 'remain-on-exit', 'on'], check=True)
        print(f'Launched {name}', flush=True)


if __name__ == '__main__':
    main()
