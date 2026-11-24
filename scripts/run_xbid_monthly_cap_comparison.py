"""Replay three XBID policies in independent monthly trajectories."""

import argparse
from copy import copy
import json
from pathlib import Path
import pickle

from run_xbid_annual_benchmark import GATES, batch_lock, save_prepared, study_config
from run_da_ida1_xbid_2026 import file_sha256
from run_xbid_imbalance_dp_pilot import run_policy

import pandas as pd

from bess_pv_trading.domain import DeliveryGrid
from bess_pv_trading.parallel import configure_worker_threads
from bess_pv_trading.simulation.continuous import _atomic_json
from bess_pv_trading.simulation.continuous_inputs import _fingerprint


ARMS = {
    "da_quantity_intrinsic_10": (["DA"], "point", "base", .10, 120),
    "four_auction_quantity_intrinsic_10": (GATES, "point", "base", .10, 120),
    "stepped_intrinsic_30_3h": (GATES, "stepped", "enhanced", .30, 180),
}
# The scheduler can change independently of the replay recipe. Retain the
# recipe identity used in the first monthly checkpoints (commit 307d3e9).
RECIPE_SHA256 = "281508b9386432d9b93a97e85968be64fce8248c53c280031aa0a15f75fc52d8"


def select_month(prepared, days):
    """Subset delivery data while retaining causal forecasts for early auction cutoffs."""
    grid = prepared["full_grid"]
    daily = {day: prepared["days_data"][day] for day in days}
    starts = pd.DatetimeIndex(grid.starts)
    first = starts.get_loc(daily[days[0]]["grid"].starts[0])
    last = starts.get_loc(daily[days[-1]]["grid"].starts[-1]) + 1
    intervals = slice(first, last)
    monthly = dict(prepared)
    monthly.update(days=days, days_data=daily,
        full_grid=DeliveryGrid(grid.interval_ids[intervals], grid.starts[intervals], grid.ends[intervals]))
    for name in ("full_realized_pv", "imbalance_prices_eur_per_mwh", "imbalance_negative_prices_eur_per_mwh",
                 "settlement_frame"):
        values = prepared.get(name)
        if values is not None:
            monthly[name] = values.iloc[intervals].copy() if hasattr(values, "iloc") else values[intervals].copy()

    events = (event for item in daily.values() for event in item["schedule"])
    earliest = min(starts[first], *(event.submission_at for event in events)).tz_convert("UTC").isoformat()
    latest = pd.Timestamp(grid.ends[last - 1]).tz_convert("UTC").isoformat()
    weather = copy(prepared["forecast_provider"])
    weather._bundles = {key: bundle for key, bundle in weather._bundles.items() if earliest <= key <= latest}
    weather.provenance = [row for row in weather.provenance if row["cutoff_utc"] in weather._bundles]
    prices = copy(prepared["energy_price_provider"])
    dates = {pd.Timestamp(day).date() for day in days}
    prices.curves = {key: curve for key, curve in prices.curves.items() if key[0] in dates}
    provenance = dict(prepared["provenance"])
    provenance.update(days={day: provenance["days"][day] for day in days}, weather_forecasts=weather.provenance,
                      parent_input_fingerprint=prepared["input_fingerprint"])
    monthly.update(forecast_provider=weather, energy_price_provider=prices, provenance=provenance,
                   input_fingerprint=_fingerprint({"parent": prepared["input_fingerprint"], "days": days}))
    return monthly


def prepare(output, annual_receipt):
    """Create immutable month caches from the audited annual forecast archives."""
    source = json.loads(annual_receipt.read_text())
    months = sorted({day[:7] for day in source["days"]})
    if len(months) != 12 or len(source["days"]) != 365:
        raise ValueError("Expected twelve complete delivery months")
    receipts = {month: {"days": [day for day in source["days"] if day.startswith(month)], "caches": {}}
                for month in months}
    for kind, cache in source["caches"].items():
        path = Path(cache["path"])
        if file_sha256(path) != cache["sha256"]:
            raise ValueError(f"Annual {kind} input cache changed")
        with path.open("rb") as stream:
            prepared = pickle.load(stream)
        if prepared["input_fingerprint"] != cache["input_fingerprint"] or list(prepared["days"]) != source["days"]:
            raise ValueError(f"Annual {kind} input identity changed")
        if prepared.get("context_days"):
            raise ValueError("Unexpected scored-year auction context")
        for month, receipt in receipts.items():
            folder = output / month
            folder.mkdir(exist_ok=True)
            monthly = select_month(prepared, receipt["days"])
            receipt["caches"][kind] = save_prepared(folder / f"{kind}.pkl", monthly)
            del monthly
        del prepared
    for month, receipt in receipts.items():
        receipt["skipped_auctions"] = {day: source["skipped_auctions"][day] for day in receipt["days"]
                                      if day in source["skipped_auctions"]}
        _atomic_json(output / month / "preflight.json", receipt)
    _atomic_json(output / "preflight.json", {"months": months, "days": source["days"],
        "source_pins": source["identity"]["sources"], "source_receipt_sha256": file_sha256(annual_receipt)})
    print(f"Prepared {len(months)} months", flush=True)


def run_month(data, output, farm, arms):
    """Run the selected arms with independent locks and durable audit results."""
    receipt = json.loads((output / "preflight.json").read_text())
    code = _fingerprint([RECIPE_SHA256,
                         file_sha256(Path(__file__).with_name("run_xbid_imbalance_dp_pilot.py"))])
    for kind in dict.fromkeys(ARMS[name][2] for name in arms):
        cache = receipt["caches"][kind]
        if file_sha256(Path(cache["path"])) != cache["sha256"]:
            raise ValueError("Monthly cache checksum changed")
    days = receipt["days"]
    for name in arms:
        with batch_lock(output / ".arm_locks" / name):
            gates, policy, kind, cap, minutes = ARMS[name]
            config = study_config(data, farm)
            config["continuous_optimization"].update(start_date=days[0], end_date=days[-1], context_end_date=days[-1])
            config["solver"]["threads"] = 1
            config["gme_oracle_experiment"]["participating_auctions"] = gates
            config["auction_steps"]["policy"] = policy
            config["xbid"].update(horizon_minutes=minutes, remainder_of_delivery_day=False)
            config["realtime_mpc"]["terminal_inventory_penalty_eur_per_mwh"] = 150.
            config["imbalance_dp_pilot"].update(required_reduction_fraction=cap, monthly_code_sha256=code)
            cache = receipt["caches"][kind]
            print(f"{days[0][:7]} | starting {name}", flush=True)
            totals, daily = run_policy("profit_dp", config, output, {**receipt, **cache},
                                       prepared_path=Path(cache["path"]), echo_progress=True, label=name)
            _atomic_json(output / f"audited_{name}.json", {
                **totals, "delivery_days": len(daily),
                "pv_capacity_mw": config["farms"][str(farm)]["ac_capacity_kw"] / 1000,
                "equivalent_full_cycles": float(daily.throughput_mwh.sum()) / (2 * config["battery"]["capacity_mwh"])})


def report(output):
    """Aggregate reconciled monthly cash and energy over the whole year."""
    receipt = json.loads((output / "preflight.json").read_text())
    paths = [output / month / "audited_totals.json" for month in receipt["months"]]
    for path in paths:
        arm_paths = [path.parent / f"audited_{name}.json" for name in ARMS]
        if all(item.is_file() for item in arm_paths):
            _atomic_json(path, [json.loads(item.read_text()) for item in arm_paths])
    if not all(path.is_file() for path in paths):
        return False
    monthly = pd.DataFrame(row | {"month": path.parent.name} for path in paths for row in json.loads(path.read_text()))
    if monthly.duplicated(["month", "policy"]).any() or set(monthly.policy) != set(ARMS):
        raise ValueError("Unexpected duplicate or missing arm in monthly reports")
    totals = monthly.groupby("policy", sort=False)[["delivery_days", "net_eur_after_xbid_surcharge", "pv_mwh",
        "imbalance_mwh", "curtailed_mwh", "wear_eur", "equivalent_full_cycles", "XBID_gross_mwh",
        "xbid_surcharge_eur"]].sum()
    if not totals.delivery_days.eq(len(receipt["days"])).all():
        raise ValueError("Annual report requires every delivery day for each arm")
    totals["imbalance_pct_pv"] = 100 * totals.imbalance_mwh / totals.pv_mwh
    totals["curtailment_pct_pv"] = 100 * totals.curtailed_mwh / totals.pv_mwh
    totals["net_eur_per_mw_ac_pv_year"] = totals.net_eur_after_xbid_surcharge / monthly.groupby("policy").pv_capacity_mw.first()
    monthly.to_csv(output / "audited_monthly.csv", index=False)
    totals.to_csv(output / "audited_annual.csv")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-from", type=Path)
    action.add_argument("--month")
    action.add_argument("--report", action="store_true")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--farm", type=int, default=910)
    parser.add_argument("--arm", choices=tuple(ARMS), action="append")
    args = parser.parse_args()
    output = args.output.resolve()
    configure_worker_threads(1, False)
    if args.prepare_from:
        with batch_lock(output):
            prepare(output, args.prepare_from)
    elif args.month:
        if args.data_root is None or args.month not in json.loads((output / "preflight.json").read_text())["months"]:
            parser.error("Monthly replay requires a preflighted month and --data-root")
        if args.arm and len(set(args.arm)) != len(args.arm):
            parser.error("Specify each arm only once")
        run_month(args.data_root.resolve(), output / args.month, args.farm, args.arm or ARMS)
    elif not report(output):
        print("Monthly audit results are still pending", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
