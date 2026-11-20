"""Plot daily distributions and publish period totals from an audited XBID batch."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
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
    fig, axes = plt.subplots(3, 2, figsize=(12, 9))
    for ax, (metric, title) in zip(axes.flat, METRICS.items()):
        series = daily[metric].unstack("strategy")
        # Fold the sparse tail into a labeled bin while retaining every day.
        cap = float(np.quantile(series, .97))
        low = min(0., float(series.min().min()))
        cap = max(cap, low + 1e-6)
        step = (cap - low) / 16
        edges = np.r_[np.linspace(low, cap, 17), cap + step]
        for key, (label, color, style) in STRATEGIES.items():
            counts, _ = np.histogram(np.minimum(series[key], cap), bins=edges)
            assert counts.sum() == len(series)
            ax.stairs(counts, edges, label=label, color=color, linestyle=style, linewidth=1.8)
        ticks = np.linspace(low, cap, 5)
        ax.set_xticks([*ticks[:-1], cap + step / 2],
                      [*(f"{v:,.3g}" for v in ticks[:-1]), f"≥{cap:,.3g}"])
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_ylabel("Days")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.grid(axis="y", alpha=.22)
        ax.spines[["right", "top"]].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(f"Farm {farm} · Daily trading outcomes", fontsize=19, y=.98)
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(.5,.94), frameon=False)
    fig.tight_layout(rect=(0,0,1,.90), h_pad=1.6)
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
             "Each table uses full-period energy totals. Each histogram uses one observation per delivery day and daily PV for the percentages.", "",
             "For XBID, each table entry is the median of three full-period seed results (43, 44, 45). "
             "Each histogram uses the daily median across the same seeds, giving each date equal weight. "
             "All strategies use common bins within each panel. The last bin includes every value at or above its labeled threshold. "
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
        fig = f"farm_{farm}_daily_histograms.png"
        plot_farm(farm, grouped, dest / fig)
        lines.extend(["", f"![Daily histograms for farm {farm}]({fig})", ""])
    (dest / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    publish(args.report, args.destination)
