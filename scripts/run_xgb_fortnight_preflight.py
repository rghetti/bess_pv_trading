"""Preflight and run one independent two-week PV and battery trajectory."""
import argparse
from datetime import date
import json
from pathlib import Path
import subprocess

import pandas as pd

from run_da_ida1_xbid_2026 import check_coverage, file_sha256
from run_xbid_annual_benchmark import OVERLAY, overlay_da, save_prepared, study_config
from bess_pv_trading.simulation.auction_step_policy import prepare_curves
from bess_pv_trading.simulation.continuous import _atomic_json
from bess_pv_trading.simulation.continuous_inputs import _fingerprint, prepare_continuous_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--farm', type=int, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--forecasts', type=Path, required=True)
    parser.add_argument('--start', type=date.fromisoformat, required=True)
    parser.add_argument('--end', type=date.fromisoformat, required=True)
    args = parser.parse_args()
    data = args.data_root.resolve()
    root = args.output.resolve()
    segment = args.start.isoformat()
    folder = root / 'segments' / segment
    folder.mkdir(parents=True, exist_ok=True)
    receipt_path = folder / 'preflight.json'
    if not receipt_path.exists():
        config = study_config(data, args.farm)
        config['continuous_optimization'].update(start_date=segment, end_date=args.end.isoformat(), context_end_date=args.end.isoformat())
        config['solver']['threads'] = 1
        check_coverage({args.farm: config}, args.start, args.end)
        def progress(message):
            if not message.startswith('Forecast preflight ') or int(message.split()[2].split('/')[0]) % 100 == 0:
                print(f'{segment} preflight | {message}', flush=True)
        prepared = prepare_continuous_inputs(config, progress=progress)
        requested_days = {pd.Timestamp(day).date() for day in prepared['days']}
        provider = prepared['energy_price_provider']
        provider.curves = {key: curve for key, curve in provider.curves.items() if key[0] in requested_days}
        checksum = file_sha256(data / OVERLAY)
        expected = json.loads((data / OVERLAY.with_name('manifest.json')).read_text())['predictions_sha256']
        if checksum != expected:
            raise ValueError('Revised DA forecast checksum mismatch')
        evidence = overlay_da(provider, data / OVERLAY, checksum)
        if sum(row['target'] == 'DA' for row in evidence) != len(prepared['days']):
            raise ValueError('Incomplete revised DA forecasts')
        calibration = prepare_curves(config, prepared, prior_before=date(2026, 1, 1))
        prepared['provenance']['energy_price_forecasts'] = prepared['energy_price_provider'].provenance
        prepared['provenance']['auction_price_calibration'] = calibration
        prepared['input_fingerprint'] = _fingerprint({'source': prepared['input_fingerprint'],
                                                      'overlay': evidence, 'calibration': calibration})
        expected_days = pd.date_range(args.start, args.end).strftime('%Y-%m-%d').tolist()
        if list(prepared['days']) != expected_days:
            raise ValueError('Prepared period differs from requested delivery days')
        cache = save_prepared(folder / 'enhanced.pkl', prepared)
        _atomic_json(receipt_path, {'days': expected_days, 'caches': {'enhanced': cache},
            'skipped_auctions': {day: [item['auction'] for item in daily['skipped']]
                                 for day, daily in prepared['days_data'].items() if daily['skipped']}})
        print(f'{segment}: preflight complete', flush=True)
    command = ['/home/rghetti/miniforge3/envs/bess/bin/python', '-u',
        str(Path(__file__).with_name('run_lightgbm_intrinsic_month.py')), '--data-root', str(data),
        '--cache-root', str(root / 'segments'), '--output', str(root / 'runs'), '--forecasts', str(args.forecasts.resolve()),
        '--month', segment, '--farm', str(args.farm)]
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
