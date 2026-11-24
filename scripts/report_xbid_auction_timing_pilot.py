"""Validate and compare two auction and continuous-trading event orders."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    paths = [root / f'{name}_audited.json' for name in ('auction_first', 'xbid_first')]
    if not all(path.is_file() for path in paths):
        print('Waiting for both replay audits', flush=True)
        return 1
    with args.cache.open('rb') as stream:
        source = pickle.load(stream)
    actual = {}
    for day in source['days']:
        daily = source['days_data'][day]
        for auction, prices in daily['prices'].items():
            for product, value in zip(daily['grid'].interval_ids, prices):
                actual[(auction, product)] = float(value)
    settlement = pd.Series(source['imbalance_prices_eur_per_mwh'], index=source['full_grid'].interval_ids)
    results = []
    for name, path in zip(('auction_first', 'xbid_first'), paths):
        values = json.loads(path.read_text())
        folder = root / 'farm_910/runs' / name
        trades = pd.read_csv(folder / 'csv/accepted_trades.csv')
        auction = trades[trades.auction.ne('XBID')]
        expected = np.array([actual[(r.auction, r.interval_id)] for r in auction.itertuples()])
        np.testing.assert_allclose(auction.price_eur_per_mwh, expected, atol=1e-8, rtol=0)
        dispatch = pd.read_csv(folder / 'csv/realized_dispatch.csv')
        np.testing.assert_allclose(dispatch.imbalance_price_eur_mwh,
                                   settlement.loc[dispatch.interval_id].to_numpy(), atol=1e-8, rtol=0)
        daily = pd.read_csv(folder / 'csv/daily_kpis.csv')
        if list(daily.delivery_day) != list(source['days']):
            raise ValueError(f'Incomplete delivery days for {name}')
        results.append({'ordering': name, 'days': values['days'],
            'net_profit_eur': values['net_eur_after_xbid_surcharge'],
            'imbalance_mwh': values['imbalance_mwh'], 'imbalance_pct_pv': values['imbalance_pct_pv'],
            'curtailment_mwh': values['curtailed_mwh'], 'curtailment_pct_pv': values['curtailment_pct_pv'],
            'wear_eur': values['wear_eur'], 'xbid_mwh': values['XBID_gross_mwh'],
            'full_cycles': daily.throughput_mwh.sum() / 10})
    frame = pd.DataFrame(results)
    frame.to_csv(root / 'audited_comparison.csv', index=False)
    print(frame.to_string(index=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
