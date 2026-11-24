"""Plot a completed farm's audited annual XBID benchmark comparison."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


LABELS = {
    "da_only_xbid_greedy": "DA + greedy XBID",
    "four_auctions_grid_tracking": "Four auctions, no XBID",
    "four_auctions_xbid_greedy": "Four auctions + greedy XBID",
    "stepped_xbid_k25": "Stepped auctions + greedy XBID",
    "quantity_intrinsic_10": "Point auctions + intrinsic, 10%",
    "stepped_intrinsic_30": "Stepped auctions + intrinsic, 30%",
    "stepped_intrinsic_30_rest_of_day": "Stepped + intrinsic, 30%, rest of day",
}
COLORS = ["#4377a3", "#777777", "#285f90", "#16847d", "#d58a36", "#c25620", "#884f91"]


def plot_benchmark(farm_dir, output):
    """Validate completed annual arms and plot their audited summary metrics."""
    study = json.loads((farm_dir / "study.json").read_text())
    frame = pd.read_csv(farm_dir / "audited_comparison.csv").set_index("policy")
    if not frame.index.is_unique:
        raise ValueError("Duplicate benchmark policy")
    if study["status"] != "complete" or set(study["arms"]) != set(LABELS) or set(frame.index) != set(LABELS):
        raise ValueError("Expected all seven completed benchmark arms")
    frame = frame.loc[list(LABELS)]
    if frame.farm.nunique() != 1 or not (frame.delivery_days == 365).all():
        raise ValueError("Expected one farm with 365 delivery days per arm")
    # Check the published annual totals against the completed independent audits.
    for policy, row in frame.iterrows():
        audit = json.loads((farm_dir / "runs" / policy / "audit.json").read_text())
        if audit["status"] != "complete" or audit["days"] != 365 or not np.isclose(
            audit["net_profit_eur"], row.net_eur, rtol=0, atol=0.01
        ):
            raise ValueError(f"Incomplete or inconsistent audit for {policy}")
    if not np.allclose(frame.pv_mwh, frame.pv_mwh.iloc[0], rtol=0, atol=0.01):
        raise ValueError("PV production differs between arms")
    config_path = farm_dir / "runs" / frame.index[0] / "json" / "study_config.json"
    config = json.loads(config_path.read_text())
    farm = str(int(frame.farm.iloc[0]))
    pv_mw = config["farms"][farm]["ac_capacity_kw"] / 1000
    if not np.allclose(frame.net_eur_per_mw_ac_pv_year, frame.net_eur_after_xbid_surcharge / pv_mw):
        raise ValueError("Profit normalization differs from the configured PV capacity")
    for column, numerator in (("curtailment_pct_pv", "curtailed_mwh"), ("imbalance_pct_pv", "imbalance_mwh")):
        if not np.allclose(frame[column], 100 * frame[numerator] / frame.pv_mwh):
            raise ValueError(f"Incorrect PV denominator for {column}")

    # Horizontal bars keep all seven policy labels readable in each panel.
    fig, axes = plt.subplots(2, 2, figsize=(19, 12), layout="constrained")
    fig.suptitle(f"Farm {farm}: annual XBID benchmark | Oct 2025–Sep 2026", fontsize=23)
    metrics = (
        ("curtailment_pct_pv", "Curtailed PV (% of production)", True),
        ("wear_eur", "Battery wear (€)", False),
        ("imbalance_pct_pv", "Absolute imbalance (% of production)", True),
        ("net_eur_per_mw_ac_pv_year", "Net profit after XBID surcharge (€/MW AC PV/year)", False),
    )
    positions = np.arange(len(frame))
    for ax, (column, title, percent) in zip(axes.flat, metrics):
        values = frame[column].to_numpy()
        bars = ax.barh(positions, values, color=COLORS, height=0.7)
        ax.set_yticks(positions, list(LABELS.values()), fontsize=10)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=10)
        ax.set_xlim(0, max(values) * 1.24)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}{'%' if percent else ''}"))
        ax.xaxis.grid(True, color="#dddddd")
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)
        labels = [f"{value:.2f}%" if percent else f"{value:,.0f}" for value in values]
        ax.bar_label(bars, labels=labels, padding=4, fontsize=10)
    fig.text(0.5, -0.015,
             f"PV: {pv_mw:g} MW AC; production before curtailment: {frame.pv_mwh.iloc[0]:,.2f} MWh. "
             "Profit includes an additional €0.10/MWh XBID surcharge. 10% and 30% are forecast-imbalance reduction requirements.",
             ha="center", fontsize=11)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--farm-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plot_benchmark(args.farm_dir, args.output)


if __name__ == "__main__":
    main()
