"""Generate two customer slides from audited PV and battery annual runs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANNUAL = ROOT / 'outputs/xbid_research/annual_benchmark_910_345'
NEW = ROOT / 'outputs/xbid_research/xgb_chronos_midnight_hour/audited_annual_summary.csv'
DESTINATION = ROOT / 'docs/results/customer_annual_pv_bess_comparison'


def old_result(farm, name):
    folder = ANNUAL / f'farm_{farm}' / 'runs' / name
    result = json.loads((folder / 'audited_totals.json').read_text())
    audit = json.loads((folder / 'audit.json').read_text())
    if audit['status'] != 'complete' or audit['days'] != 365 or result['delivery_days'] != 365:
        raise ValueError(f'Annual audit incomplete: {folder}')
    return result


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    latest = pd.read_csv(NEW)
    records = []
    with PdfPages(DESTINATION / 'annual_comparison_slides.pdf') as pdf:
        for display_farm, farm in ((1, 910), (2, 345)):
            da_arm = latest[(latest.farm == farm) & latest.arm.eq('da_quantity_5')]
            if len(da_arm) != 1 or da_arm.iloc[0].days != 365:
                raise ValueError(f'Incomplete DA rolling-intrinsic aggregation for farm {farm}')
            da_arm = da_arm.iloc[0]
            greedy = {'net_eur_after_xbid_surcharge': float(da_arm.net_eur_after_xbid_surcharge),
                'net_eur_per_mw_ac_pv_year': float(da_arm.net_eur_per_mw_pv_year),
                'imbalance_pct_pv': float(da_arm.imbalance_pct_pv), 'pv_mwh': float(da_arm.pv_mwh),
                'curtailment_pct_pv': float(da_arm.curtailment_pct_pv), 'source': 'monthly replay'}
            auction = old_result(farm, 'four_auctions_grid_tracking')
            latest_arm = latest[(latest.farm == farm) & latest.arm.eq('stepped_four_auctions_30')]
            if len(latest_arm) != 1 or latest_arm.iloc[0].days != 365:
                raise ValueError(f'Incomplete monthly aggregation for farm {farm}')
            latest_arm = latest_arm.iloc[0]
            candidate = {'net_eur_after_xbid_surcharge': float(latest_arm.net_eur_after_xbid_surcharge),
                'net_eur_per_mw_ac_pv_year': float(latest_arm.net_eur_per_mw_pv_year),
                'imbalance_pct_pv': float(latest_arm.imbalance_pct_pv), 'pv_mwh': float(latest_arm.pv_mwh),
                'curtailment_pct_pv': float(latest_arm.curtailment_pct_pv), 'source': 'monthly replay'}
            old_path = ANNUAL / f'farm_{farm}' / 'runs/stepped_intrinsic_30_rest_of_day/audited_totals.json'
            if old_path.exists():
                old = old_result(farm, 'stepped_intrinsic_30_rest_of_day')
                if old['net_eur_after_xbid_surcharge'] > candidate['net_eur_after_xbid_surcharge']:
                    candidate = {**old, 'source': 'continuous annual replay'}
            config_path = ANNUAL / f'farm_{farm}' / 'runs/da_only_xbid_greedy/json/study_config.json'
            config = json.loads(config_path.read_text())
            pv_capacity = config['farms'][str(farm)]['ac_capacity_kw'] / 1000
            battery = config['battery']
            efficiency = 100 * battery['combined_charge_efficiency'] * battery['combined_discharge_efficiency']
            rows = [greedy, auction, candidate]
            if max(abs(row['pv_mwh'] - greedy['pv_mwh']) for row in rows) > 1e-5:
                raise ValueError('PV production is not matched')
            ordered = sorted(zip(rows, ['DA + rolling intrinsic', 'Multi auction participation, no IDC', 'USI algorithm'],
                                 ['#4878a3', '#7b7b7b', '#c9541c']),
                             key=lambda item: item[0]['net_eur_per_mw_ac_pv_year'])
            rows, labels, colors = map(list, zip(*ordered))
            fig, axes = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={'wspace': .4})
            fig.suptitle(f'Historical backtest of co-located PV + BESS in Italian NORD | Farm {display_farm}\nOctober 2025 – September 2026', fontsize=23, y=.96)
            values = [[row['imbalance_pct_pv'] for row in rows], [row['net_eur_per_mw_ac_pv_year'] for row in rows]]
            titles = ['Absolute imbalance (% of PV production)', 'Net profit (€/MW AC PV/year)']
            for ax, data, title in zip(axes, values, titles):
                ax.barh(range(3), data, color=colors, height=.7)
                ax.set_yticks(range(3), labels=labels, fontsize=13)
                ax.invert_yaxis()
                ax.set_title(title, fontsize=15, fontweight='bold', loc='left', pad=15)
                ax.xaxis.grid(True, color='#d5d5d5', linewidth=.8)
                ax.set_axisbelow(True)
                ax.set_xlim(0, max(data) * 1.28)
                ax.tick_params(axis='y', length=0)
                ax.tick_params(axis='x', labelsize=11)
                ax.spines[['top', 'right', 'left']].set_visible(False)
                if title.startswith('Net'):
                    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'))
                for index, value in enumerate(data):
                    text = f'{value:.2f}%' if title.startswith('Absolute') else f'{value:,.0f}'
                    ax.text(value + max(data) * .015, index, text, va='center', fontsize=13)
            fig.text(.5, .16, f'PV: {pv_capacity:g} MW AC  |  Production before curtailment: {greedy["pv_mwh"]:,.2f} MWh', ha='center', fontsize=13)
            fig.text(.5, .125, f'Battery: {battery["max_power_mw"]:g} MW / {battery["capacity_mwh"]:g} MWh  |  {efficiency:.0f}% round-trip efficiency', ha='center', fontsize=13)
            fig.subplots_adjust(left=.20, right=.96, top=.76, bottom=.22)
            fig.savefig(DESTINATION / f'farm_{display_farm}_annual_comparison.png', dpi=180, facecolor='white')
            pdf.savefig(fig, facecolor='white')
            plt.close(fig)
            for label, row in zip(labels, rows):
                records.append({'farm': display_farm, 'strategy': label, 'net_profit_eur': row['net_eur_after_xbid_surcharge'],
                    'net_eur_per_mw_pv_year': row['net_eur_per_mw_ac_pv_year'], 'imbalance_pct_pv': row['imbalance_pct_pv'],
                    'curtailment_pct_pv': row['curtailment_pct_pv'], 'pv_mwh': row['pv_mwh'],
                    'source': row.get('source', 'continuous annual replay')})
    pd.DataFrame(records).to_csv(DESTINATION / 'slide_data.csv', index=False)


if __name__ == '__main__':
    main()
