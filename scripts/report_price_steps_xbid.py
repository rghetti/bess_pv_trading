"""Audit and compare completed January auction/XBID trajectories."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_chronos_soh_participation import audit_case


def audit_arm(folder, *, skipped_auctions=None):
    """Reconcile cash, cleared offers, signed positions and physical limits."""
    config = json.loads((folder / "json/study_config.json").read_text())
    manifest = json.loads((folder / "json/manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError(f"Incomplete trajectory {folder}")
    audit = audit_case(folder, config)
    (folder / "audit.json").write_text(json.dumps(audit, indent=2))
    trades = pd.read_csv(folder / "csv/accepted_trades.csv")
    rows = pd.read_csv(folder / "csv/realized_dispatch.csv")
    daily = pd.read_csv(folder / "csv/daily_kpis.csv")
    position = trades.groupby("interval_id").quantity_mwh.sum().reindex(rows.interval_id, fill_value=0)
    np.testing.assert_allclose(position, rows.net_position_mwh, atol=2e-6, rtol=0)
    capacity = config["battery"]["capacity_mwh"]
    energy = rows[["energy_start_mwh", "energy_end_mwh"]].to_numpy()
    soc = energy * 100 / capacity
    if soc.min() < config["battery"]["soc_min_percent"] - .001 or soc.max() > config["battery"]["soc_max_percent"] + .001:
        raise ValueError(f"Battery SOC excursion in {folder}")
    for mw in (position.to_numpy() / rows.duration_hours, rows.grid_mw):
        if mw.min() < -config["plant"]["poi_import_mw"] - 1e-5 or mw.max() > config["plant"]["poi_export_mw"] + 1e-5:
            raise ValueError(f"POI limit exceeded in {folder}")
    auctions = ("DA", "IDA1", "IDA2", "IDA3")
    steps = config["auction_steps"]
    if steps["policy"] == "stepped":
        offers = json.loads((folder / "json/auction_offers.json").read_text())
        stepped = steps.get("stepped_auctions", auctions)
        for day in daily.delivery_day:
            expected = set(stepped) - set((skipped_auctions or {}).get(day, ()))
            if set(offers.get(day, {})) != expected:
                raise ValueError(f"Missing submitted curve on {day}")
            for gate in sorted(expected):
                booked = trades.loc[trades.delivery_day.eq(day) & trades.auction.eq(gate)].set_index("interval_id")
                reconstructed = pd.Series(0., index=booked.index)
                for order in offers[day][gate]:
                    key = order["product_id"]
                    sign = 1 if order["side"] == "sell" else -1
                    spread = sign * (booked.loc[key, "price_eur_per_mwh"] - order["price_eur_per_mwh"])
                    fraction = steps["marginal_fill_fraction"] if abs(spread) <= 1e-9 else float(spread > 0)
                    reconstructed[key] += sign * order["quantity_mwh"] * fraction
                np.testing.assert_allclose(reconstructed, booked.quantity_mwh, atol=2e-7, rtol=0)
    summary = {"arm": folder.name, "input_fingerprint": manifest["input_fingerprint"],
        "net_eur": audit["net_profit_eur"], "worst_day_eur": daily.net_profit_eur.min(),
        "imbalance_mwh": rows.imbalance_mwh.abs().sum(), "imbalance_eur": rows.imbalance_cashflow_eur.sum(),
        "curtailed_mwh": daily.curtailment_mwh.sum(), "pv_mwh": daily.pv_realized_energy_mwh.sum(),
        "wear_eur": daily.degradation_eur.sum(), "end_soc_pct": daily.final_soc_percent.iloc[-1]}
    summary["surplus_mwh"] = rows.imbalance_mwh.clip(lower=0).sum()
    summary["shortfall_mwh"] = -rows.imbalance_mwh.clip(upper=0).sum()
    summary["signed_imbalance_mwh"] = rows.imbalance_mwh.sum()
    summary["curtailment_pct_pv"] = 100 * summary["curtailed_mwh"] / summary["pv_mwh"]
    summary["imbalance_pct_pv"] = 100 * summary["imbalance_mwh"] / summary["pv_mwh"]
    for gate in (*auctions, "XBID"):
        executions = trades[trades.auction.eq(gate)]
        summary[f"{gate}_eur"] = executions.cashflow_eur.sum()
        summary[f"{gate}_gross_mwh"] = executions.quantity_mwh.abs().sum()
        if gate == "XBID":
            summary["xbid_sale_cash_eur"] = executions.loc[executions.quantity_mwh.gt(0), "cashflow_eur"].sum()
            summary["xbid_buy_cash_eur"] = executions.loc[executions.quantity_mwh.lt(0), "cashflow_eur"].sum()
            summary["xbid_fees_eur"] = executions.transaction_fee_eur.sum()
    solves = json.loads((folder / "json/solves.json").read_text())
    summary["auction_statuses"] = json.dumps(Counter(s["status"] for s in solves), sort_keys=True)
    timing = json.loads((folder / "json/optimization_timing.json").read_text())
    summary["auction_solver_seconds"] = timing["gurobi_runtime_seconds"]["total"]
    summary["auction_invocations"] = timing["solve_count"]
    summary["auction_fallbacks"] = int(daily.fallback_count.sum())
    summary["validation_warnings"] = int(daily.validation_warning_count.sum())
    summary["auction_retries"] = sum(bool(s.get("numerical_validation_retry")) for s in solves)
    advisories = folder / "csv/xbid_decisions.csv"
    if advisories.exists():
        decisions = pd.read_csv(advisories)
        summary["tracker_statuses"] = json.dumps(decisions.status.value_counts().to_dict(), sort_keys=True)
    return summary, daily.set_index("delivery_day")


def write_summary(destination, results, pairs, seeds):
    """Summarize the archived Farm 1 experiment with matched comparisons."""
    groups = [
        ("Original point forecast", "point"), ("Sampled, fixed bids", "fixed"),
        ("DA stepped", "da_only"), ("DA + IDA1 stepped", "da_ida1"),
        ("All four stepped", "stepped"), ("All four stepped, XBID-aware", "aware")]
    text = ["# Farm 1 auction curves and XBID corrections", "",
        "January 1–14, 2026 comprised 1,344 delivery quarters per arm. "
        f"All arms used {results.pv_mwh.iloc[0]:.3f} MWh of realized PV. "
        "The tables give fortnight totals. Percentages divide by total realized PV. "
        "Surplus and shortfall are positive magnitudes. Absolute imbalance adds them quarter by quarter.", "",
        "| Auction policy | XBID | Net € | Curtailed MWh | % PV | Absolute imbalance MWh | % PV | "
        "Surplus MWh | Shortfall MWh | Imbalance cash € |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for title, policy in groups:
        pool = seeds[:1] if policy in {"da_only", "da_ida1"} else seeds
        enabled = [f"stepped_xbid{seed}_aware" if policy == "aware" else f"{policy}_xbid{seed}" for seed in pool]
        cases = [("on, median of 3" if len(pool) == 3 else f"on, seed {pool[0]}", enabled)]
        if policy != "aware":
            cases.insert(0, ("off", [f"{policy}_off"]))
        for xbid, labels in cases:
            r = results.loc[labels].median(numeric_only=True)
            text.append(f"| {title} | {xbid} | {r.net_eur:,.2f} | {r.curtailed_mwh:.3f} | "
                        f"{r.curtailment_pct_pv:.2f} | {r.imbalance_mwh:.3f} | {r.imbalance_pct_pv:.2f} | "
                        f"{r.surplus_mwh:.3f} | {r.shortfall_mwh:.3f} | {r.imbalance_eur:,.2f} |")
    text += ["", "Each median is taken separately over execution seeds. The differences below first pair "
        "policies within each seed and then summarize those differences.", "",
        "| XBID-enabled policy change | Net gain € by seed | Median gain € | Median change in curtailment MWh | "
        "Median change in absolute imbalance MWh | Median change in imbalance cash € |",
        "|---|---|---:|---:|---:|---:|"]
    for title, a, b in [
            ("Sampled fixed to all four stepped", "stepped_xbid{}", "fixed_xbid{}"),
            ("Execution-only to XBID-aware steps", "stepped_xbid{}_aware", "stepped_xbid{}"),
            ("Original point to XBID-aware steps", "stepped_xbid{}_aware", "point_xbid{}")]:
        rows = pd.DataFrame([pairs.loc[(a.format(seed), b.format(seed))] for seed in seeds])
        median = rows.median(numeric_only=True)
        gains = ", ".join(f"{value:+,.2f}" for value in rows.gain_eur)
        text.append(f"| {title} | {gains} | {median.gain_eur:+,.2f} | {median.delta_curtailed_mwh:+.3f} | "
                    f"{median.delta_imbalance_mwh:+.3f} | {median.delta_imbalance_eur:+,.2f} |")
    text += ["", "![Curtailment and absolute imbalance as shares of realized PV](physical_comparison.png)", "",
        "## Method and interpretation", "",
        "The battery has 0.75 MWh of nominal energy and 0.5 MW of power. It starts at 50% SOC. "
        "Quarter-hour delivery uses greedy tracking, updating deterministic neural PV forecasts, and the live "
        "battery state carried across days. Hard SOC bounds apply to every sampled battery path. "
        "The actual end SOC for every arm is recorded in arm_totals.csv. Net profit excludes a terminal "
        "inventory revaluation and includes signed auction and XBID cash, actual imbalance settlement, "
        "fees and battery wear. The €500/MWh planning penalty is excluded from realized earnings.", "",
        "Three Chronos interior price ticks and aggressive limit prices determine the available steps. "
        "Each active gate uses 32 temporally correlated price paths. At DA the objective gives 20% weight "
        "to the lower 10% tail of scenario profit. Later auctions enter as point forecasts at a prior gate "
        "and acquire their own scenario paths at submission. Only the published award changes the binding "
        "position. The matched fixed-quantity control also replans after publication. The point-forecast "
        "baseline follows the repository's original submission and dispatch schedule.", "",
        "The aware variant estimates side-specific liquidity on December 1–30 at the last open quarter-hour "
        "inside the three-hour horizon. All 192 local-quarter and side groups had eligible December volume. "
        "The first attempted calibration used a closed December gate and assigned zero depth everywhere. "
        "Those superseded runs are excluded. Actual simulated corrections draw on earlier opposite-side "
        "prints and use 0.025 MWh lots. The live tracker prioritizes delivery tracking and wear. These are "
        "price-taking historical execution proxies. The neural artifact was available retrospectively. "
        "Execution seeds share the same weather and prices, so the seed spread describes fill sensitivity "
        "over this fortnight.", "",
        "The audits independently reconstruct the awards from the stored curves, trade cash, the position "
        "in every product, imbalance settlement, net profit, continuous energy and POI/SOC limits. "
        "Award-dispatch and tracker MILPs can return feasible incumbents at the time limit. "
        "Status counts, auction solver time, warning counts and fallback counts appear in the per-arm totals.", "",
        "[Per-arm totals and auction/XBID cash](arm_totals.csv) · [Paired differences](paired_comparisons.csv) · "
        "[Daily physical results](daily_physical.csv) · [Daily net profit](daily_net_eur.csv) · "
        "[Auction/XBID interaction](interaction.csv) · [Input hashes](study_inputs.json)"]
    (destination / "summary.md").write_text("\n".join(text) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    config = json.loads((args.root / "inputs_config.json").read_text())
    seeds = config["xbid"]["seeds"]
    suffixes = [f"xbid{s}" for s in seeds]
    labels = [f"{policy}_{suffix}" for policy in ("point", "fixed", "stepped")
              for suffix in ["off", *suffixes]]
    labels += [f"stepped_{suffix}_aware" for suffix in suffixes]
    labels += [f"{policy}_{suffix}" for policy in ("da_only", "da_ida1") for suffix in ("off", suffixes[0])]
    summaries, daily = [], {}
    for label in labels:
        row, daily[label] = audit_arm(args.root / label)
        summaries.append(row)
    results = pd.DataFrame(summaries).set_index("arm")
    profits = pd.DataFrame({label: frame.net_profit_eur for label, frame in daily.items()})
    days = pd.date_range(config["continuous_optimization"]["start_date"],
                         config["continuous_optimization"]["end_date"]).strftime("%Y-%m-%d")
    if results.input_fingerprint.nunique() != 1 or not profits.index.equals(pd.Index(days)) or profits.isna().any().any():
        raise ValueError("Benchmark input or delivery coverage mismatch")
    pairs = []
    for suffix in ["off", *suffixes]:
        comparisons = [("stepped", "point"), ("stepped", "fixed")]
        if suffix in ("off", suffixes[0]):
            comparisons.extend([("stepped", "da_only"), ("stepped", "da_ida1")])
        for tested, baseline in comparisons:
            pairs.append((f"{tested}_{suffix}", f"{baseline}_{suffix}"))
        if suffix != "off":
            pairs.extend([(f"stepped_{suffix}_aware", f"stepped_{suffix}"),
                          (f"stepped_{suffix}_aware", f"point_{suffix}"),
                          (f"stepped_{suffix}_aware", f"fixed_{suffix}"),
                          (f"stepped_{suffix}", "stepped_off"), (f"fixed_{suffix}", "fixed_off")])
    contrasts = []
    for tested, baseline in pairs:
        delta = profits[tested] - profits[baseline]
        quantities = ("curtailed_mwh", "imbalance_mwh", "surplus_mwh", "shortfall_mwh", "imbalance_eur",
                      "curtailment_pct_pv", "imbalance_pct_pv")
        differences = {f"delta_{key}": results.loc[tested, key] - results.loc[baseline, key] for key in quantities}
        contrasts.append({"tested": tested, "baseline": baseline, **differences, "gain_eur": delta.sum(),
            "gain_pct": 100 * delta.sum() / profits[baseline].sum(), "days_ahead": int((delta > 1e-6).sum())})
    args.destination.mkdir(exist_ok=True, parents=True)
    results.to_csv(args.destination / "arm_totals.csv")
    profits.to_csv(args.destination / "daily_net_eur.csv")
    metrics = ["pv_realized_energy_mwh", "curtailment_mwh", "positive_imbalance_mwh",
               "negative_imbalance_mwh", "absolute_imbalance_mwh", "imbalance_cashflow_eur"]
    pd.concat({label: frame[metrics] for label, frame in daily.items()}, names=["arm", "delivery_day"]).to_csv(
        args.destination / "daily_physical.csv")
    comparisons = pd.DataFrame(contrasts)
    comparisons.to_csv(args.destination / "paired_comparisons.csv", index=False)
    # The interaction subtracts the same stepped-minus-fixed contrast with XBID off.
    indexed = comparisons.set_index(["tested", "baseline"])
    write_summary(args.destination, results, indexed, seeds)
    metrics = ["gain_eur", "delta_curtailed_mwh", "delta_imbalance_mwh", "delta_imbalance_eur"]
    no_corrections = indexed.loc[("stepped_off", "fixed_off"), metrics]
    interaction = {suffix: indexed.loc[(f"stepped_{suffix}", f"fixed_{suffix}"), metrics] - no_corrections
                   for suffix in suffixes}
    pd.DataFrame(interaction).T.to_csv(args.destination / "interaction.csv", index_label="execution_seed")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    policies = [("point", "Original fixed"), ("fixed", "Sampled fixed"), ("da_only", "DA steps"),
                ("da_ida1", "DA + IDA1 steps"), ("stepped", "Four stepped"), ("aware", "Four stepped, XBID-aware")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for axis, (metric, title) in zip(axes, [("curtailment_pct_pv", "Curtailed energy"),
                                          ("imbalance_pct_pv", "Absolute imbalance")]):
        for y, (policy, _) in enumerate(policies):
            if policy != "aware":
                axis.scatter(results.loc[f"{policy}_off", metric], y + .12, marker="D", color="#273e52",
                             label="XBID off" if y == 0 else None)
            arms = ([f"stepped_{suffix}_aware" for suffix in suffixes] if policy == "aware" else
                    [f"{policy}_{suffix}" for suffix in suffixes if f"{policy}_{suffix}" in results.index])
            axis.scatter(results.loc[arms, metric], np.linspace(y - .23, y - .07, len(arms)), s=30,
                         color="#bf5b17", alpha=.85, label="XBID execution seeds" if y == 0 else None)
        axis.set(title=title, xlabel="% of realized PV energy", xlim=(0, None))
        axis.grid(axis="x", alpha=.25)
    axes[0].set_yticks(range(len(policies)), [label for _, label in policies])
    axes[0].invert_yaxis()
    axes[1].legend(loc="upper right", fontsize=8)
    fig.savefig(args.destination / "physical_comparison.png", dpi=160)
    plt.close(fig)
    fingerprints = {}
    for name in ("inputs.pkl", "curves.pkl", "inputs_config.json", "calibration.json", "correction_profile.json"):
        with (args.root / name).open("rb") as stream:
            fingerprints[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.destination / "study_inputs.json").write_text(json.dumps(fingerprints, indent=2) + "\n")


if __name__ == "__main__":
    main()
