"""Aggregate independently audited monthly PV and battery trading replays."""
import argparse
import calendar
import json
from pathlib import Path

import pandas as pd

MONTHS = ['2025-10', '2025-11', '2025-12'] + [f'2026-{month:02}' for month in range(1, 10)]
ARMS = {'da_quantity_5': 'DA quantity + XBID, XGBoost, 5% reduction',
        'stepped_four_auctions_30': 'Four auctions stepped + XBID, Chronos, 30% reduction'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    rows, missing = [], []
    for farm in (910, 345):
        for month in MONTHS:
            year, number = map(int, month.split('-'))
            expected = [f'{month}-{day:02}' for day in range(1, calendar.monthrange(year, number)[1] + 1)]
            for arm, label in ARMS.items():
                monthly = root / f'farm_{farm}' / month
                folder = monthly / f'farm_{farm}' / 'runs' / arm
                totals_path = monthly / f'{arm}_audited.json'
                if not totals_path.exists():
                    missing.append(f'{farm}/{month}/{arm}')
                    continue
                totals = json.loads(totals_path.read_text())
                audit = json.loads((folder / 'audit.json').read_text())
                manifest = json.loads((folder / 'json/manifest.json').read_text())
                config = json.loads((folder / 'json/study_config.json').read_text())
                daily = pd.read_csv(folder / 'csv/daily_kpis.csv')
                if audit['status'] != 'complete' or manifest['status'] != 'complete' or daily.delivery_day.tolist() != expected:
                    raise ValueError(f'Incomplete or inconsistent audited period: {folder}')
                if totals['days'] != len(expected) or totals['input_fingerprint'] != manifest['input_fingerprint']:
                    raise ValueError(f'Period or input identity mismatch: {folder}')
                if not config['xbid'].get('remainder_of_delivery_day') or config['xbid'].get('cross_midnight_minutes') != 60:
                    raise ValueError(f'Incorrect trading horizon: {folder}')
                ratings = config['farms'][str(farm)]
                capacity = float(config['battery']['capacity_mwh'])
                if abs(daily.degradation_eur.sum() - totals['wear_eur']) > 1e-5:
                    raise ValueError(f'Wear totals mismatch: {folder}')
                row = {**{key: totals[key] for key in ('net_eur_after_xbid_surcharge', 'imbalance_mwh', 'imbalance_eur',
                    'curtailed_mwh', 'pv_mwh', 'wear_eur', 'XBID_gross_mwh', 'xbid_surcharge_eur')},
                    'farm': farm, 'month': month, 'arm': arm, 'strategy': label, 'days': len(expected),
                    'equivalent_full_cycles': float(daily.throughput_mwh.sum()) / (2 * capacity),
                    'pv_capacity_mw': ratings['ac_capacity_kw'] / 1000, 'battery_capacity_mwh': capacity,
                    'battery_power_mw': config['battery']['max_power_mw']}
                rows.append(row)
    if missing:
        print(f'Waiting for {len(missing)} audited farm-month arms')
        for item in missing:
            print(item)
        return 1
    monthly = pd.DataFrame(rows)
    metrics = ['days', 'net_eur_after_xbid_surcharge', 'imbalance_mwh', 'imbalance_eur', 'curtailed_mwh', 'pv_mwh',
               'wear_eur', 'XBID_gross_mwh', 'xbid_surcharge_eur', 'equivalent_full_cycles']
    annual = monthly.groupby(['farm', 'arm', 'strategy'], as_index=False)[metrics].sum()
    if not annual.days.eq(365).all():
        raise ValueError('Annual results require 365 audited delivery days')
    capacity = monthly.groupby(['farm', 'arm']).pv_capacity_mw.first()
    annual['pv_capacity_mw'] = [capacity.loc[(r.farm, r.arm)] for r in annual.itertuples()]
    annual['net_eur_per_mw_pv_year'] = annual.net_eur_after_xbid_surcharge / annual.pv_capacity_mw
    annual['imbalance_pct_pv'] = 100 * annual.imbalance_mwh / annual.pv_mwh
    annual['curtailment_pct_pv'] = 100 * annual.curtailed_mwh / annual.pv_mwh
    monthly.to_csv(root / 'audited_monthly_summary.csv', index=False)
    annual.to_csv(root / 'audited_annual_summary.csv', index=False)
    lines = ['# Annual PV and battery trading comparison', '',
        'Delivery period 1 October 2025 to 30 September 2026. Each month is an independent trajectory with a 50% initial SOC.', '',
        'Net profit includes imbalance settlement, modeled battery wear and the €0.10/MWh XBID surcharge. '
        'Imbalance and curtailment percentages use PV production before curtailment. EFC uses AC throughput divided by twice battery capacity.', '',
        'The XBID window covers the rest of the local day and extends one hour ahead near midnight, subject to product gates. '
        'The window ends at each independently simulated month boundary.', '',
        '| Farm | Strategy | Net € | €/MW PV/year | Imbalance MWh | Imbalance % PV | Curtailment MWh | Curtailment % PV | Wear € | EFC |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in annual.itertuples():
        lines.append(f'| {row.farm} | {row.strategy} | {row.net_eur_after_xbid_surcharge:,.2f} | '
            f'{row.net_eur_per_mw_pv_year:,.2f} | {row.imbalance_mwh:,.2f} | {row.imbalance_pct_pv:.2f}% | '
            f'{row.curtailed_mwh:,.2f} | {row.curtailment_pct_pv:.2f}% | {row.wear_eur:,.2f} | {row.equivalent_full_cycles:.1f} |')
    (root / 'annual_summary.md').write_text('\n'.join(lines) + '\n')
    print(annual.to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
