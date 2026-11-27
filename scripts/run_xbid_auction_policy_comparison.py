"""Compare four auction policies with one continuous XBID trader on two farms."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from run_chronos_soh_participation import stop_workers
from run_da_ida1_xbid_2026 import batch_lock, file_sha256, initialize_worker, source_sha256
from run_xbid_annual_benchmark import GATES, save_prepared, study_config
from run_xbid_imbalance_dp_pilot import run_policy
from run_xbid_monthly_cap_comparison import select_month
from bess_pv_trading.simulation.continuous import _atomic_json
from bess_pv_trading.simulation.continuous_inputs import _fingerprint


FARMS = (910, 345)
ARMS = {
    "stepped": (GATES, "stepped", "integrated"),
    "scenario_quantity": (GATES, "fixed", "integrated"),
    "da_only": (["DA"], "point", "current_auction_only"),
    "sequential_quantity": (GATES, "point", "current_auction_only"),
}
DEFAULT_ARMS = tuple(ARMS)
ARMS["xbid_only"] = ([], "point", "current_auction_only")
ARMS["stepped_da_ida1"] = (["DA", "IDA1"], "stepped", "integrated")
LABELS = {
    "xbid_only": "XBID only",
    "stepped": "Four auctions with DA and IDA1 steps",
    "scenario_quantity": "Four auctions with scenario-matched quantities",
    "da_only": "DA only with quantity bids",
    "sequential_quantity": "Four sequential auctions with quantity bids",
    "stepped_da_ida1": "Stepped DA and IDA1 with XBID",
}


def prepare_farm(source, output, farm, days, code):
    """Slice the verified annual input cache once for all four workers."""
    source_path = source / f"farm_{farm}" / "preflight.json"
    annual = json.loads(source_path.read_text())
    cache = annual["caches"]["enhanced"]
    folder = output / "inputs" / f"farm_{farm}"
    receipt_path = folder / "preflight.json"
    identity = {"annual_receipt_sha256": file_sha256(source_path), "code_sha256": code, "days": days}
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["identity"] != identity or file_sha256(Path(receipt["cache"]["path"])) != receipt["cache"]["sha256"]:
            raise ValueError(f"Verified inputs differ for farm {farm}")
        return receipt

    print(f"Farm {farm} | verifying and slicing annual Chronos inputs", flush=True)
    if file_sha256(Path(cache["path"])) != cache["sha256"] or not set(days).issubset(annual["days"]):
        raise ValueError(f"Annual cache changed or is missing study dates for farm {farm}")
    with Path(cache["path"]).open("rb") as stream:
        prepared = pickle.load(stream)
    if prepared["input_fingerprint"] != cache["input_fingerprint"] or prepared.get("context_days"):
        raise ValueError(f"Unexpected annual cache identity or context for farm {farm}")
    prepared = select_month(prepared, days)
    grid = prepared["full_grid"]
    expected_starts = pd.date_range(pd.Timestamp(days[0], tz="Europe/Rome"),
                                    pd.Timestamp(days[-1], tz="Europe/Rome") + pd.DateOffset(days=1),
                                    freq="15min", inclusive="left").tz_convert("UTC")
    if not pd.DatetimeIndex(grid.starts).equals(expected_starts) or not np.isfinite(prepared["full_realized_pv"]).all():
        raise ValueError(f"Incomplete quarter-hour delivery grid or realized PV for farm {farm}")

    # Verify both farms use identical auction forecast values and scenario draws.
    curves = prepared["energy_price_provider"].curves
    price_sha = hashlib.sha256()
    for key, curve in sorted(curves.items()):
        price_sha.update(str(key).encode())
        price_sha.update(curve.quantiles.tobytes())
    for day, delivery in prepared["days_data"].items():
        laws = delivery["step_laws"]
        if set(laws) != {gate.auction for gate in delivery["schedule"] if gate.auction in {"DA", "IDA1"}}:
            raise ValueError(f"Unexpected active-gate scenarios on {day}")
        for name, law in sorted(laws.items()):
            price_sha.update(f"{day}:{name}".encode())
            price_sha.update(law.prices_eur_per_mwh.tobytes())
            price_sha.update(law.probabilities.tobytes())
    folder.mkdir(parents=True, exist_ok=True)
    receipt = {
        "identity": identity, "days": days, "price_sha256": price_sha.hexdigest(),
        "cache": save_prepared(folder / "quarter.pkl", prepared),
        "calibration": prepared["provenance"]["auction_price_calibration"],
        "skipped_auctions": {day: annual["skipped_auctions"][day] for day in days
                             if day in annual["skipped_auctions"]},
    }
    _atomic_json(receipt_path, receipt)
    print(f"Farm {farm} | preflight complete for {len(days)} days", flush=True)
    return receipt


def run_arm(data, output, farm, arm, receipt, code, threads, *, auction_arm=None, xbid_settings=None):
    """Run one chronological trajectory and reconcile its individual ledgers."""
    gates, bid_policy, strategy = ARMS[auction_arm or arm]
    days = receipt["days"]
    config = study_config(data, farm)
    config["continuous_optimization"].update(start_date=days[0], end_date=days[-1], context_end_date=days[-1])
    config["solver"]["threads"] = threads
    config["gme_oracle_experiment"]["participating_auctions"] = gates
    config["auction_steps"]["policy"] = bid_policy
    config["xbid"].update(remainder_of_delivery_day=True, cross_midnight_minutes=60,
                          terminal_soc_policy="midnight_in_trading_window")
    config["realtime_mpc"]["terminal_inventory_penalty_eur_per_mwh"] = 150.
    config["imbalance_dp_pilot"].update(required_reduction_fraction=.30, benchmark_code_sha256=code)
    config["imbalance_dp_pilot"].update(xbid_settings or {})
    # Logs live alongside their respective farm trajectories.
    farm_root = output / f"farm_{farm}"
    farm_root.mkdir(exist_ok=True)
    cache = receipt["cache"]
    print(f"Farm {farm} | {arm} | started", flush=True)
    totals, daily = run_policy("profit_dp", config, output, receipt | cache, label=arm, strategy=strategy,
                               prepared_path=Path(cache["path"]), log_directory=farm_root, echo_progress=True)
    destination = farm_root / "runs" / arm
    trades = pd.read_csv(destination / "csv/accepted_trades.csv", usecols=["auction", "transaction_fee_eur"])
    if not set(trades.auction).issubset({*gates, "XBID"}):
        raise ValueError(f"Unexpected market in farm {farm} / {arm}")
    np.testing.assert_allclose(daily.initial_energy_mwh.iloc[1:], daily.final_energy_mwh.iloc[:-1],
                               atol=1e-7, rtol=0)
    totals.update(farm=farm, days=len(daily), auction_eur=sum(totals[f"{gate}_eur"] for gate in GATES),
                  market_fees_eur=trades.transaction_fee_eur.sum(),
                  equivalent_full_cycles=daily.throughput_mwh.sum() / (2 * config["battery"]["capacity_mwh"]))
    _atomic_json(destination / "audited_totals.json", totals)
    print(f"Farm {farm} | {arm} | audited {len(daily)} days", flush=True)
    return totals


def report(output, rows):
    """Write the complete comparison and like-for-like profit differences."""
    result = pd.DataFrame(rows).sort_values(["farm", "policy"])
    net = "net_eur_after_xbid_surcharge"
    pairs = [
        ("stepped", "scenario_quantity", "Value of stepped bids"),
        ("scenario_quantity", "sequential_quantity", "Scenario-based auction planning vs sequential point forecasts"),
        ("sequential_quantity", "da_only", "Value of adding intraday auctions to the sequential quantity policy"),
        ("stepped", "sequential_quantity", "Stepped policy vs sequential quantities"),
        ("stepped_da_ida1", "stepped", "Stepped DA and IDA1 vs four auctions"),
    ]
    changes = []
    for farm, group in result.groupby("farm"):
        profits = group.set_index("policy")[net]
        for policy, baseline, explanation in pairs:
            if policy not in profits or baseline not in profits:
                continue
            changes.append({"farm": farm, "comparison": explanation, "net_change_eur": profits[policy] - profits[baseline],
                            "baseline_net_eur": profits[baseline]})
    comparison = pd.DataFrame(changes, columns=("farm", "comparison", "net_change_eur", "baseline_net_eur"))
    result.to_csv(output / "audited_totals.csv", index=False)
    comparison.to_csv(output / "paired_profit.csv", index=False)
    lines = ["# Auction bidding policies with a shared XBID trader", "",
             "Net profit includes realized settlements, market fees, modeled wear and the €0.10/MWh XBID surcharge.",
             "", "| Farm | Policy | Net € | Auction € | XBID € | Imbalance € | Market fees € | XBID surcharge € | Wear € | Imbalance / PV | Curtailment / PV |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result.itertuples(index=False):
        lines.append(f"| {row.farm} | {LABELS[row.policy]} | {row.net_eur_after_xbid_surcharge:,.2f} | "
                     f"{row.auction_eur:,.2f} | {row.XBID_eur:,.2f} | {row.imbalance_eur:,.2f} | "
                     f"{row.market_fees_eur:,.2f} | {row.xbid_surcharge_eur:,.2f} | {row.wear_eur:,.2f} | "
                     f"{row.imbalance_pct_pv:.2f}% | {row.curtailment_pct_pv:.2f}% |")
    if not comparison.empty:
        lines += ["", "| Farm | Comparison | Net change € |", "|---|---|---:|"]
    for row in comparison.itertuples(index=False):
        lines.append(f"| {row.farm} | {row.comparison} | {row.net_change_eur:+,.2f} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n")

    # Show the profit and physical outcomes by farm without mixing plant sizes.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(FARMS), 2, figsize=(12, 7), layout="constrained")
    for farm, row in zip(FARMS, axes):
        group = result[result.farm.eq(farm)].sort_values(net)
        for axis, metric, unit in zip(row, (net, "imbalance_pct_pv"), ("Net profit (€)", "Absolute imbalance (% of PV)")):
            bars = axis.barh(group.policy.map(LABELS), group[metric], color="#3c7198")
            axis.bar_label(bars, fmt="%.2f", padding=3)
            axis.margins(x=.20)
            axis.set(xlabel=unit, title=f"Farm {farm}")
    figure.savefig(output / "comparison.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--annual-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--solver-threads", type=int, default=1)
    parser.add_argument("--arm", action="append", choices=ARMS, help="Run only the named arm; can be repeated")
    parser.add_argument("--hourly-database", type=Path, help="Opt in to an hourly award catalog from import_xbid_hourly_awards.py")
    args = parser.parse_args()
    arms = tuple(dict.fromkeys(args.arm)) if args.arm is not None else DEFAULT_ARMS
    if args.end < args.start or not 1 <= args.workers <= 8 or args.solver_threads < 1:
        parser.error("Supply an ordered period, up to eight workers and a positive solver thread count")
    if args.hourly_database is not None and not args.hourly_database.is_file():
        parser.error("Supply an existing hourly award catalog")
    xbid_settings = {"hourly_database": str(args.hourly_database.resolve())} if args.hourly_database is not None else {}
    output = args.output.resolve()
    days = pd.date_range(args.start, args.end).strftime("%Y-%m-%d").tolist()
    code = _fingerprint([source_sha256(), file_sha256(Path(__file__)),
                         file_sha256(Path(__file__).with_name("run_xbid_imbalance_dp_pilot.py"))])
    with batch_lock(output):
        # Start all workers after both inputs have passed the cross-farm match.
        receipts = {farm: prepare_farm(args.annual_inputs.resolve(), output, farm, days, code) for farm in FARMS}
        if len({receipt["price_sha256"] for receipt in receipts.values()}) != 1:
            raise ValueError("The farms do not share identical Chronos price paths")
        jobs = [(farm, arm) for farm in FARMS for arm in arms]
        with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers), mp_context=get_context("spawn"),
                                 initializer=initialize_worker) as pool:
            pending = {pool.submit(run_arm, args.data_root.resolve(), output, farm, arm, receipts[farm], code,
                                   args.solver_threads, xbid_settings=xbid_settings): (farm, arm) for farm, arm in jobs}
            rows, failures = [], []
            try:
                for future in as_completed(pending):
                    try:
                        rows.append(future.result())
                    except Exception as error:
                        farm, arm = pending[future]
                        print(f"Farm {farm} | {arm} | failed: {error}", flush=True)
                        failures.append(f"{farm}/{arm}: {error}")
            except KeyboardInterrupt:
                stop_workers(pool)
                raise
        if failures:
            raise RuntimeError("Benchmark failures:\n" + "\n".join(failures))
        report(output, rows)


if __name__ == "__main__":
    main()
