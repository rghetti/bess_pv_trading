"""Plot audited period totals with best-price execution for both XBID strategies."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

from plot_xbid_multifarm import STRATEGIES


WEAR_ASSUMPTIONS = """## Battery wear assumptions

All four farms use **6,000 equivalent full cycles** as the reference life. Anhui Lvwo Energy’s product brochure specifies at least 6,000 cycles at 100% depth of discharge to 80% retained capacity for its 280 Ah lithium iron phosphate (LFP) cell. The study adopts that cell specification as a proxy for the modeled batteries. [Lvwo product brochure, 280 Ah cell table, p. 12](https://www.lvwo-energy.com/Content/upload/PDF/2020543126/Container-energy-storage-system.pdf#page=12)

The replacement value is **€60.15 per kWh of nominal battery capacity**. BloombergNEF’s 2025 Battery Price Survey reports a global average of **US$70/kWh for stationary-storage packs**. The study converts this at the ECB reference rate on 9 December 2025 (€1 = US$1.1637) and assumes zero salvage value and zero additional replacement costs. [BloombergNEF 2025 survey](https://about.bnef.com/insights/clean-transport/lithium-ion-battery-pack-prices-fall-to-108-per-kilowatt-hour-despite-rising-metal-prices-bloombergnef/) · [ECB exchange rate, 9 December 2025](https://eur-lex.europa.eu/eli/C/2025/6387/oj/eng)

Spreading that pack value over 6,000 cycles, with 94.87% efficiency in each direction, gives **€5.006 per MWh of AC throughput** (€0.005006/kWh). Each MWh charged and each MWh discharged incurs this rate. Huawei’s separate LUNA2000 warranty provides context for daily cycling duty in the auction model. [Huawei 2 MWh warranty, regional operating conditions, p. 6](https://www.sig.energy/wp-content/uploads/2024/12/luna2000-2.0mwh-warranty.pdf#page=6) · [Study’s daily cycling assumption](../../daily_cycle_limit.md)"""


def load_periods(report, repricing):
    """Join the counterfactual to its exact farm and seed before calculating medians."""
    audit = json.loads((report / "audit.json").read_text())
    if audit["status"] != "passed":
        raise ValueError("The original run must have passed its audit")
    period = pd.read_csv(report / "study_period_metrics.csv")
    best = pd.read_csv(repricing)
    best["farm"] = best.farm.str.removeprefix("farm_").astype(int)
    key = ["farm", "arm"]
    target = period.arm.str.contains("_xbid_", regex=False)
    expected = period.loc[target].set_index(key).sort_index()
    matched = best.set_index(key).sort_index()
    if not matched.index.is_unique:
        raise ValueError("Duplicate farm and seed in repricing results")
    pd.testing.assert_index_equal(expected.index, matched.index)
    for baseline, archived in [("profit_random", "net_profit_eur"), ("abs_imbalance_random", "abs_imbalance_mwh"),
                               ("gross_random", "filled_mwh")]:
        np.testing.assert_allclose(matched[baseline], expected[archived], rtol=0, atol=1e-5)

    period = period.set_index(key)
    period.loc[matched.index, "net_profit_eur"] = matched.profit_best
    period.loc[matched.index, "abs_imbalance_mwh"] = matched.abs_imbalance_best
    period = period.reset_index()
    period["strategy"] = period.arm.str.replace(r"_xbid_\d+$", "_xbid", regex=True)
    if not np.isfinite(period.pv_mwh).all() or (period.pv_mwh <= 0).any():
        raise ValueError("Period percentages require positive, finite PV generation")
    np.testing.assert_allclose(period.pv_mwh, period.groupby("farm").pv_mwh.transform("first"))
    period["abs_imbalance_pct_pv"] = 100 * period.abs_imbalance_mwh / period.pv_mwh
    period["curtailment_pct_pv"] = 100 * period.curtailment_mwh / period.pv_mwh
    columns = ["net_profit_eur", "abs_imbalance_mwh", "curtailment_mwh", "wear_eur",
               "pv_mwh", "abs_imbalance_pct_pv", "curtailment_pct_pv"]
    return period.groupby(["farm", "strategy"])[columns].median(), audit


def publish(report, repricing, dest):
    period, audit = load_periods(report, repricing)
    dest.mkdir(parents=True, exist_ok=True)
    lines = ["# Four-farm K25 period comparisons with best-price XBID execution",
             "", f"{audit['start_date']} through {audit['end_date']}, Italian NORD.",
             "", "The second and fourth columns reprice the recorded DA + XBID and four-auction + XBID requests using the highest eligible bids for sales and the lowest eligible asks for purchases. Both use full eligible depth for up to one hour. Profit and absolute imbalance use the resulting fills and settlement. Curtailment and wear come from the original fixed dispatch. XBID values are medians across seeds 43, 44 and 45, calculated after summing over the full period. Percentages use total realized PV energy before curtailment.",
             "", "| Farm | PV AC (MW) | Battery (MWh) | Max discharge (MW) | DA + XBID profit after wear (€) | DA + XBID absolute imbalance (% of PV) | Four auctions + XBID profit after wear (€) | Four auctions + XBID absolute imbalance (% of PV) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    descriptions = []
    data = []
    for farm, block in period.groupby(level="farm"):
        config = json.loads((report.parent / f"farm_{farm}" / "json/study_config.json").read_text())
        pv = config["farms"][str(farm)]["ac_capacity_kw"] / 1000
        battery = config["battery"]
        capacity, output = battery["capacity_mwh"], battery["max_power_mw"]
        totals = block.droplevel("farm").loc[list(STRATEGIES)].copy()
        totals["profit_per_mw"] = totals.net_profit_eur / pv
        for strategy, values in totals.iterrows():
            data.append(dict(farm=farm, strategy=strategy, pv_ac_mw=pv, battery_mwh=capacity,
                             max_battery_discharge_mw=output, **values.to_dict()))
        caption = f"Installed PV {pv:g} MW AC  ·  Battery {capacity:g} MWh  ·  Maximum battery discharge {output:g} MW"
        plant = config["plant"]
        production = (f"Total PV production before curtailment {totals.pv_mwh.iloc[0]:,.2f} MWh  ·  "
                      f"Modeled POI limits {plant['poi_import_mw']:g} MW import / {plant['poi_export_mw']:g} MW export")
        metrics = [("curtailment_pct_pv", "Curtailed PV (% of total production)"), ("wear_eur", "Battery wear (€)"),
                   ("abs_imbalance_pct_pv", "Absolute imbalance (% of total production)"), ("profit_per_mw", "Profit after wear (€/MW of installed PV)")]
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        pos = np.arange(4)
        for ax, (metric, title) in zip(axes.flat, metrics):
            bars = ax.bar(pos, totals[metric], color=[s[1] for s in STRATEGIES.values()], width=.64)
            ax.set_title(title, loc="left", fontsize=12, fontweight="semibold")
            ax.set_xticks(pos, [label for label, _, _ in STRATEGIES.values()])
            ax.tick_params(axis="both", length=0, pad=6)
            ax.spines[["top", "right", "left"]].set_visible(False)
            is_share = metric.endswith("_pct_pv")
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}%" if is_share else "{x:,.0f}"))
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dddddd", lw=.7)
            ax.margins(y=.18)
            ax.bar_label(bars, labels=[f"{x:.2f}%" if is_share else f"{x:,.0f}" for x in totals[metric]],
                         padding=3, fontsize=9)
        fig.suptitle(f"Farm {farm} · Trading outcomes, 1 Jan–17 Aug 2026", fontsize=17, y=.98)
        fig.text(.5,.078,caption,ha="center",fontsize=11)
        fig.text(.5,.039,production,ha="center",fontsize=10)
        fig.subplots_adjust(left=.075,right=.985,top=.90,bottom=.19,wspace=.22,hspace=.49)
        image = f"farm_{farm}_period_comparison.png"
        fig.savefig(dest / image, dpi=160)
        plt.close(fig)
        da = totals.loc["da_xbid"]
        best = totals.loc["all_auctions_xbid"]
        lines.append(f"| {farm} | {pv:g} | {capacity:g} | {output:g} | {da.net_profit_eur:,.2f} | {da.abs_imbalance_pct_pv:.2f} | {best.net_profit_eur:,.2f} | {best.abs_imbalance_pct_pv:.2f} |")
        descriptions.extend(["", f"## Farm {farm}", "", caption, "", production, "", f"![Farm {farm} results]({image})"])
    (dest / "summary.md").write_text("\n".join(lines + descriptions + ["", WEAR_ASSUMPTIONS]) + "\n")
    pd.DataFrame(data).to_csv(dest / "plotted_values.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("repricing", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    publish(args.report, args.repricing, args.destination)
