"""Plot daily distributions and publish period totals from an audited XBID batch."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STRATEGIES = {
    "da_only": ("DA", "#28649b", "--"),
    "da_xbid": ("DA + XBID", "#09877c", "-"),
    "all_auctions": ("Four auctions", "#805198", ":"),
    "all_auctions_xbid": ("Four auctions + XBID", "#c35720", "-"),
}
METRICS = {
    "net_profit_eur": "Profit after wear (€)",
    "wear_eur": "Battery wear (€)",
    "abs_imbalance_mwh": "Absolute imbalance (MWh)",
    "curtailment_mwh": "Curtailment (MWh)",
    "abs_imbalance_pct_pv": "Absolute imbalance / PV (%)",
    "curtailment_pct_pv": "Curtailment / PV (%)",
}


def plot_farm(farm, daily, dest):
    metrics = ("curtailment_mwh", "wear_eur", "abs_imbalance_mwh", "net_profit_eur")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    labels = [value[0] for value in STRATEGIES.values()]
    colors = [value[1] for value in STRATEGIES.values()]
    for ax, metric in zip(axes.flat, metrics):
        series = daily[metric].unstack("strategy")
        boxes = ax.boxplot([series[key].dropna().to_numpy() for key in STRATEGIES],
                           patch_artist=True, showfliers=True,
                           medianprops={"color": "#222222", "linewidth": 1.7},
                           flierprops={"marker": ".", "markersize": 3, "alpha": .35})
        for box, color in zip(boxes["boxes"], colors):
            box.set_facecolor(color)
            box.set_alpha(.7)
        ax.set_xticks(range(1, 5), labels, rotation=15, ha="right")
        ax.set_title(METRICS[metric], loc="left", fontsize=12)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(f"Farm {farm} · Daily trading outcomes", fontsize=19)
    fig.tight_layout(rect=(0, 0, 1, .95), h_pad=2.2)
    fig.savefig(dest, dpi=160, bbox_inches="tight")
    plt.close(fig)


def publish(report, dest):
    audit = json.loads((report / "audit.json").read_text())
    if audit["status"] != "passed":
        raise ValueError("Expected a passed batch audit")
    daily = pd.read_csv(report / "daily_metrics.csv")
    totals = pd.read_csv(report / "study_period_metrics.csv")
    for frame in (daily, totals):
        frame["strategy"] = frame.arm.str.replace(r"_xbid_\d+$", "_xbid", regex=True)
        if (frame.pv_mwh <= 0).any():
            raise ValueError("PV shares require positive generation for every row")
        for amount, share in (("abs_imbalance_mwh","abs_imbalance_pct_pv"), ("curtailment_mwh","curtailment_pct_pv")):
            ratio = 100 * frame[amount] / frame.pv_mwh
            if share in frame:
                np.testing.assert_allclose(frame[share], ratio)
            frame[share] = ratio
    fields = [*METRICS, "actual_internal_efc"]
    dest.mkdir(parents=True, exist_ok=True)
    lines = ["# Four-farm XBID results", "",
             f"{audit['start_date']} through {audit['end_date']} · NORD · K25 adviser with greedy real-time dispatch.", "",
             "Each farm trades either day-ahead alone (DA) or DA plus IDA1, IDA2 and IDA3 (four auctions). "
             "Profit includes imbalance settlement, fees and battery wear. Wear is the modeled AC throughput charge. "
             "Internal equivalent full cycles (EFC) measure efficiency-adjusted battery throughput divided by twice nominal capacity.", "",
             "Absolute imbalance sums the magnitude of the quarter-hour settlement deviations. "
             "The two percentages divide absolute imbalance or curtailed energy by the farm’s curated PV generation before curtailment. "
             "Each table uses full-period energy totals. Each box plot uses one observation per delivery day.", "",
             "For XBID, each table entry is the median of three full-period seed results (43, 44, 45). "
             "Each box plot uses the daily median across the same seeds, giving each date equal weight. "
             "Boxes show the interquartile range and median, whiskers extend to observations within 1.5 times the interquartile range, and dots show outliers. "
             "Daily imbalance can exceed 100% of PV when generation is low.", ""]
    for farm, group in totals.groupby("farm"):
        d = daily[daily.farm.eq(farm)]
        grouped = d.groupby(["delivery_day","strategy"])[fields].median()
        period = group.groupby("strategy")[fields].median()
        np.testing.assert_allclose(group.pv_mwh, group.pv_mwh.iloc[0])
        lines.extend([f"## Farm {farm}", "", f"Total curated PV generation was **{group.pv_mwh.iloc[0]:,.2f} MWh** over {d.delivery_day.nunique()} delivery days.", "",
            "| Strategy | Profit after wear (€) | Absolute imbalance (MWh) | Imbalance / PV | Curtailment (MWh) | Curtailment / PV | Wear (€) | Internal EFC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for key, (label, _, _) in STRATEGIES.items():
            s = period.loc[key]
            lines.append(f"| {label} | {s.net_profit_eur:,.2f} | {s.abs_imbalance_mwh:,.2f} | {s.abs_imbalance_pct_pv:.2f}% | "
                         f"{s.curtailment_mwh:,.2f} | {s.curtailment_pct_pv:.2f}% | {s.wear_eur:,.2f} | {s.actual_internal_efc:.2f} |")
        fig = f"farm_{farm}_daily_boxplots.png"
        plot_farm(farm, grouped, dest / fig)
        lines.extend(["", f"![Daily box plots for farm {farm}]({fig})", ""])
    (dest / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    publish(args.report, args.destination)
