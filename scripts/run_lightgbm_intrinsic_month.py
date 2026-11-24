"""Replay two LightGBM-centred DA policies from immutable monthly input caches."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import pickle

from run_da_ida1_xbid_2026 import file_sha256
from run_xbid_annual_benchmark import study_config
from run_xbid_imbalance_dp_pilot import run_policy
import numpy as np
import pandas as pd
from bess_pv_trading.simulation.auction_step_policy import prepare_curves
from bess_pv_trading.simulation.continuous import _atomic_json
from bess_pv_trading.simulation.continuous_inputs import _fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--forecasts', type=Path, required=True)
    parser.add_argument('--month', required=True)
    parser.add_argument('--farm', type=int, required=True)
    args = parser.parse_args()
    receipt = json.loads((args.cache_root / args.month / 'preflight.json').read_text())
    cache = receipt['caches']['enhanced']
    if file_sha256(Path(cache['path'])) != cache['sha256']:
        raise ValueError('Prepared cache checksum differs')
    with Path(cache['path']).open('rb') as stream:
        original = pickle.load(stream)
    prices = pd.read_parquet(args.forecasts, columns=['delivery_utc', 'xgboost']).set_index('delivery_utc')
    prices.index = pd.to_datetime(prices.index, utc=True)
    if not prices.index.is_unique:
        raise ValueError('Duplicate forecast products')
    chronos_original = deepcopy(original)
    provider = original['energy_price_provider']
    updated = 0
    for key, curve in list(provider.curves.items()):
        if curve.gate != 'DA' or key[1] != 'DA':
            continue
        starts = pd.DatetimeIndex(curve.starts)
        median = prices.reindex(starts).xgboost.to_numpy(dtype=float)
        if not np.isfinite(median).all():
            raise ValueError(f'Missing XGBoost prediction {key[0]}')
        values = curve.quantiles + (median - curve.quantiles[:, 4])[:, None]
        values.setflags(write=False)
        provider.curves[key] = replace(curve, quantiles=values, source='xgboost_median_chronos_quantile_offsets',
                                       run_identity=file_sha256(args.forecasts))
        updated += 1
    if updated != len(receipt['days']):
        raise ValueError(f'Expected one DA curve per day, found {updated}')
    base_config = study_config(args.data_root.resolve(), args.farm)
    base_config['continuous_optimization'].update(start_date=receipt['days'][0], end_date=receipt['days'][-1], context_end_date=receipt['days'][-1])
    base_config['solver']['threads'] = 1
    base_config['xbid']['remainder_of_delivery_day'] = True
    base_config['xbid']['cross_midnight_minutes'] = 60
    base_config['xbid']['terminal_soc_policy'] = 'midnight_in_trading_window'
    identity = _fingerprint({'source': cache['input_fingerprint'], 'lightgbm': file_sha256(args.forecasts),
                             'quantile_offsets': 'chronos_da', 'script': file_sha256(Path(__file__))})
    original['input_fingerprint'] = identity
    output = args.output / args.month
    output.mkdir(parents=True, exist_ok=True)
    for name, auctions, policy, cap, terminal in [
        ('da_quantity_5', ['DA'], 'point', .05, 50.),
        ('stepped_four_auctions_30', ['DA', 'IDA1', 'IDA2', 'IDA3'], 'stepped', .30, 150.),
    ]:
        config = deepcopy(base_config)
        config['gme_oracle_experiment']['participating_auctions'] = auctions
        config['auction_steps']['policy'] = policy
        config['realtime_mpc']['terminal_inventory_penalty_eur_per_mwh'] = terminal
        config['imbalance_dp_pilot'].update(required_reduction_fraction=cap, lightgbm_recipe_sha256=file_sha256(Path(__file__)))
        prepared = deepcopy(original if policy == 'point' else chronos_original)
        prepared['input_fingerprint'] = identity
        if policy == 'stepped':
            prepared['provenance']['auction_price_calibration'] = prepare_curves(config, prepared, prior_before=pd.Timestamp('2026-01-01').date())
        print(f'{args.month} | {name} starting', flush=True)
        totals, daily = run_policy('profit_dp', config, output, {**receipt, 'input_fingerprint': identity},
                                   prepared=prepared, echo_progress=True, label=name)
        _atomic_json(output / f'{name}_audited.json', {**totals, 'days': len(daily)})


if __name__ == '__main__':
    main()
