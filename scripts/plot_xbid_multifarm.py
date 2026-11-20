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


def plot_farm(farm, period, capacity_mw, dest):
    metrics = ("curtailment_mwh", "wear_eur", "abs_imbalance_mwh", "net_profit_eur")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    keys = list(STRATEGIES)
    labels = [STRATEGIES[key][0] for key in keys]
    colors = [STRATEGIES[key][1] for key in keys]
    for ax, metric in zip(axes.flat, metrics):
        values = [period.loc[key, metric] for key in keys]
        if metric == "net_profit_eur":
            values = [value / capacity_mw for value in values]
        ax.barh(labels, values, color=colors)
        ax.invert_yaxis()
        ax.set_xlabel("Profit after wear (€/MW installed)" if metric == "net_profit_eur" else METRICS[metric])
        ax.set_title("Profit after wear" if metric == "net_profit_eur" else METRICS[metric])
    fig.suptitle(f"Farm {farm} · Trading outcomes, 1 Jan–17 Aug 2026", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, .95), h_pad=2.0, w_pad=2.0)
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
             "Each table uses full-period energy totals. Each bar shows the full-period total, "
             "except profit, which is divided by installed PV AC power (€/MW installed).", "",
             "For XBID, each table entry is the median of three full-period seed results (43, 44, 45). "
             "Each XBID bar shows the median of the three full-period seed totals. "
             ""
             "Daily imbalance can exceed 100% of PV when generation is low.", ""]
    for farm, group in totals.groupby("farm"):
        # Use the saved study configuration so the rating matches the completed run.
        config_path = report.parent / f"farm_{farm}" / "json" / "study_config.json"
        config = json.loads(config_path.read_text())
        capacity_mw = float(config["farms"][str(farm)]["ac_capacity_kw"]) / 1000
        if not np.isfinite(capacity_mw) or capacity_mw <= 0:
            raise ValueError(f"Farm {farm} must have positive finite installed PV power")
        d = daily[daily.farm.eq(farm)]
        grouped = d.groupby(["delivery_day","strategy"])[fields].median()
        period = group.groupby("strategy")[fields].median()
        np.testing.assert_allclose(group.pv_mwh, group.pv_mwh.iloc[0])
        lines.extend([f"## Farm {farm}", "", f"Installed PV AC power was **{capacity_mw:,.4f} MW**. Total curated PV generation was **{group.pv_mwh.iloc[0]:,.2f} MWh** over {d.delivery_day.nunique()} delivery days.", "",
            "| Strategy | Profit after wear (€) | Absolute imbalance (MWh) | Imbalance / PV | Curtailment (MWh) | Curtailment / PV | Wear (€) | Internal EFC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for key, (label, _, _) in STRATEGIES.items():
            s = period.loc[key]
            lines.append(f"| {label} | {s.net_profit_eur:,.2f} | {s.abs_imbalance_mwh:,.2f} | {s.abs_imbalance_pct_pv:.2f}% | "
                         f"{s.curtailment_mwh:,.2f} | {s.curtailment_pct_pv:.2f}% | {s.wear_eur:,.2f} | {s.actual_internal_efc:.2f} |")
        fig = f"farm_{farm}_period_comparison.png"
        plot_farm(farm, period, capacity_mw, dest / fig)
        lines.extend(["", f"![Period comparison for farm {farm}]({fig})", ""])
    (dest / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    publish(args.report, args.destination)
