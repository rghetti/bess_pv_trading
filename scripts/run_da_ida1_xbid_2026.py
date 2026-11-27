"""Replay stepped DA and IDA1 bids with matched XBID policies across the four NORD farms."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import date
import json
from multiprocessing import get_context
import os
from pathlib import Path
import pickle
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np

from bess_pv_trading.config import load_config
from bess_pv_trading.simulation.auction_step_policy import prepare_curves
from bess_pv_trading.simulation.chronos_price_database import file_sha256
from bess_pv_trading.simulation.continuous import _atomic_json, _configuration_fingerprint, replay_continuous_strategy
from bess_pv_trading.simulation.continuous_inputs import _fingerprint, prepare_continuous_inputs
from bess_pv_trading.simulation.xbid_market import LOT_MWH, QUARTERS_PER_HOUR, XbidMarket, market_phase
from scripts.run_chronos_soh_participation import initialize_worker, stop_workers
from scripts.run_xbid_multifarm import FARMS, batch_lock, check_coverage, pinned_price_sources, source_sha256
from report_price_steps_xbid import audit_arm

POLICIES = {
    "auction_only": None,
    "k25": "dispatch_residual",
    "rolling_intrinsic": "rolling_intrinsic_dp",
    "pv_reservation": "forecast_reservation",
}
COMPARISONS = {
    "auction_only": ("k25", "rolling_intrinsic", "pv_reservation"),
    "k25": ("rolling_intrinsic", "pv_reservation"),
}


def progress(label, log):
    def publish(message):
        print(message, file=log, flush=True)
        if message.startswith("Forecast preflight "):
            count = message.split()[2].rstrip(":").split("/")
            if count[0] != count[1] and int(count[0]) % 500:
                return
        if not message.startswith("Preflight ") or message.startswith("Preflight 2026-01-01"):
            print(f"[{label}] {message}", flush=True)
    return publish


def read_config(path, data_root, farm, start_date, end_date, threads):
    overrides = {"farm_id": farm, "solver": {"threads": threads}}
    period = {}
    if start_date is not None:
        period["start_date"] = start_date
    if end_date is not None:
        period.update(end_date=end_date, context_end_date=end_date)
    overrides["continuous_optimization"] = period
    config = load_config(path, overrides=overrides)
    config["_project_root"] = str(data_root)
    return config


def prepare(farm, config, directory):
    directory.mkdir(exist_ok=True, parents=True)
    receipt = directory / "preflight.json"
    cache = directory / "prepared.pkl"
    fingerprint = _configuration_fingerprint(config)
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["config_fingerprint"] != fingerprint or saved["cache_sha256"] != file_sha256(cache):
            raise ValueError(f"Inconsistent prepared inputs for farm {farm}")
        return saved
    with (directory / "prepare.log").open("a", buffering=1) as log:
        prepared = prepare_continuous_inputs(config, progress=progress(f"farm_{farm}/prepare", log))
        calibration = prepare_curves(config, prepared)
        prepared["provenance"]["auction_price_calibration"] = calibration
        for day, daily in prepared["days_data"].items():
            active = set(config["auction_steps"]["scenario_auctions"]).intersection(e.auction for e in daily["schedule"])
            if set(daily["step_laws"]) != active:
                raise ValueError(f"Price path coverage differs from the auction calendar on {day}")
        prepared["input_fingerprint"] = _fingerprint({"base": prepared["input_fingerprint"],
            "calibration": calibration,
            "curves": {day: {auction: (law.steps_eur_per_mwh, law.probabilities, law.prices_eur_per_mwh)
                        for auction, law in daily["step_laws"].items()}
                       for day, daily in prepared["days_data"].items()}})
        temporary = cache.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            pickle.dump(prepared, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(cache)
    saved = {"config_fingerprint": fingerprint, "cache_sha256": file_sha256(cache),
        "input_fingerprint": prepared["input_fingerprint"], "days": list(prepared["days"]),
        "intervals": len(prepared["full_grid"].starts),
        "price_checks": prepared["provenance"]["energy_price_prediction_checks"], "calibration": calibration,
        "skipped_auctions": {day: [item["auction"] for item in daily["skipped"]]
                             for day, daily in prepared["days_data"].items() if daily["skipped"]}}
    _atomic_json(receipt, saved)
    print(f"[farm_{farm}/prepare] passed, {saved['intervals']} intervals", flush=True)
    return saved


def run_arm(farm, policy, config, directory, receipt, *, prepared_dir=None):
    directory.mkdir(exist_ok=True, parents=True)
    with ((prepared_dir or directory) / "prepared.pkl").open("rb") as stream:
        prepared = pickle.load(stream)
    if prepared["input_fingerprint"] != receipt["input_fingerprint"]:
        raise ValueError(f"Prepared inputs changed for farm {farm}")
    adviser_name = policy.removeprefix("quantity_")
    full_day = adviser_name == "k25_full_day"
    adviser = POLICIES["k25" if full_day else adviser_name]
    config = deepcopy(config)
    if policy.startswith("quantity_"):
        config["auction_steps"]["policy"] = "point"
    if full_day:
        config["xbid"]["remainder_of_delivery_day"] = True
    config["xbid"]["enabled"] = adviser is not None
    if adviser is not None:
        config["xbid"]["adviser_policy"] = adviser
        prepared["xbid_market"] = XbidMarket.from_database(
            Path(config["_project_root"]) / config["xbid"]["database"],
            prepared["days"][0], prepared["days"][-1], config["xbid"]["seed"])
    destination = directory / "runs" / policy
    manifest_path = destination / "json/manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest.get("status") != "complete":
        with (directory / f"{policy}.log").open("a", buffering=1) as log:
            replay_continuous_strategy(config, prepared, "integrated", destination, resume=destination.exists(),
                progress=progress(f"farm_{farm}/{policy}", log))
    elif (manifest["config_fingerprint"] != _configuration_fingerprint(config)
            or manifest["input_fingerprint"] != receipt["input_fingerprint"]):
        raise ValueError(f"Existing replay differs for farm {farm} / {policy}")
    summary, daily = audit_arm(destination, skipped_auctions=receipt["skipped_auctions"])
    if list(daily.index) != receipt["days"]:
        raise ValueError(f"Audited delivery dates differ for farm {farm} / {policy}")
    summary["requested_xbid_mwh"] = 0.0
    requests = destination / "csv/xbid_requests.csv"
    if requests.exists():
        amounts = pd.read_csv(requests, usecols=["requested_mwh", "filled_mwh"])
        filled = amounts.filled_mwh.abs().sum()
        if abs(filled - summary["XBID_gross_mwh"]) > 1e-6:
            raise ValueError(f"XBID request fills differ from the trade ledger for farm {farm} / {policy}")
        summary["requested_xbid_mwh"] = amounts.requested_mwh.abs().sum()
        audit_proxy_fills(directory / "runs" / policy)
    summary["worst_decile_mean_daily_eur"] = daily.net_profit_eur.nsmallest(max(1, (len(daily) + 9) // 10)).mean()
    print(f"[farm_{farm}/{policy}] audited {len(daily)} days", flush=True)
    return {"farm": farm, "policy": policy, **summary}


def audit_proxy_fills(destination):
    provenance = json.loads((destination / "json/xbid_market.json").read_text())
    if not provenance["execution"].startswith("best price") or not provenance["linear_depth_decay"]:
        raise ValueError("XBID replay used different price priority or lifetime")
    fills = pd.read_csv(destination / "csv/xbid_fills.csv")
    if fills.empty:
        return
    cutoff = pd.to_datetime(fills.cutoff_utc, utc=True, format="mixed").dt.as_unit("us").astype("int64")
    events = pd.to_datetime(fills.event_time_utc, utc=True, format="mixed").dt.as_unit("us").astype("int64")
    age_us = cutoff - events
    hour_us = 3_600_000_000
    original_lots = np.rint(fills.awarded_quantity_mw * 10).astype("int64")
    visible_lots = original_lots * (hour_us - age_us) // hour_us
    if (age_us.le(0).any() or age_us.ge(hour_us).any() or fills.row_id.duplicated().any()
            or (fills.signed_mwh.abs() > visible_lots * LOT_MWH + 1e-9).any()
            or fills.groupby("liquidity_group_id").historical_side.nunique().gt(1).any()):
        raise ValueError("XBID fills failed lifetime, volume or mirror reconciliation")
    # Audit the price sweep separately for native quarters and for hourly allocations.
    hourly = fills.get("native_hourly_row_id", pd.Series(index=fills.index, dtype=object)).notna()
    price_change = fills.assign(hourly=hourly).groupby(["cutoff_utc", "interval_id", "hourly"],
                                                      sort=False).price_eur_per_mwh.diff()
    if (price_change * np.sign(fills.signed_mwh)).gt(1e-9).any():
        raise ValueError("XBID fills violate best-price execution order")
    if not hourly.any():
        return
    for native_id, rows in fills[hourly].groupby("native_hourly_row_id", sort=False):
        same = ("cutoff_utc", "product_start_utc", "price_eur_per_mwh", "signed_mwh", "liquidity_group_id")
        start = pd.Timestamp(rows.product_start_utc.iloc[0])
        delivery = pd.to_datetime(rows.delivery_start_utc, utc=True, format="mixed")
        expected = pd.date_range(start, periods=QUARTERS_PER_HOUR, freq="15min")
        if (len(rows) != QUARTERS_PER_HOUR or any(rows[key].nunique() != 1 for key in same)
                or not pd.DatetimeIndex(delivery).sort_values().equals(expected)
                or market_phase(pd.Timestamp(rows.cutoff_utc.iloc[0]), start) is None):
            raise ValueError(f"Hourly XBID fill is not one complete constant-power order: {native_id}")


def report(output, results):
    rows = pd.DataFrame(results).sort_values(["farm", "policy"])
    columns = ["net_eur", "imbalance_eur", "imbalance_mwh", "curtailed_mwh", "wear_eur", "XBID_gross_mwh"]
    pairs, daily_pairs = [], []
    for farm, runs in rows.groupby("farm"):
        daily = {}
        for policy in runs.policy:
            path = output / f"farm_{farm}" / "runs" / policy / "csv/daily_kpis.csv"
            daily[policy] = pd.read_csv(path, index_col="delivery_day")
        for base_policy, challengers in COMPARISONS.items():
            if base_policy not in daily:
                continue
            for row in runs.loc[runs.policy.isin(challengers)].itertuples():
                base = runs.loc[runs.policy.eq(base_policy), columns].iloc[0]
                pairs.append({"farm": farm, "policy": row.policy, "reference": base_policy,
                              **{f"delta_{name}": getattr(row, name) - base[name] for name in columns}})
                metrics = ["net_profit_eur", "curtailment_mwh", "degradation_eur"]
                delta = (daily[row.policy][metrics] - daily[base_policy][metrics]).add_prefix("delta_")
                daily_pairs.append(delta.assign(farm=farm, policy=row.policy, reference=base_policy).reset_index())
    rows.to_csv(output / "audited_totals.csv", index=False)
    if pairs:
        pd.DataFrame(pairs).to_csv(output / "paired_totals.csv", index=False)
        pd.concat(daily_pairs, ignore_index=True).to_csv(output / "paired_daily.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research/da_ida1_xbid_2026.yaml")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path,
        help="Audited quantity-only annual control directory in the XBID assets checkout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--farms", nargs="+", type=int, default=FARMS, choices=FARMS)
    parser.add_argument("--policies", nargs="+", default=tuple(POLICIES), choices=tuple(POLICIES))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads-per-solve", type=int, default=2)
    parser.add_argument("--start-date", type=date.fromisoformat)
    parser.add_argument("--end-date", type=date.fromisoformat)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if (args.workers < 1 or args.threads_per_solve < 1 or len(set(args.farms)) != len(args.farms)
            or len(set(args.policies)) != len(args.policies)):
        parser.error("Choose positive worker and solver thread counts, distinct farms and distinct policies")
    output = args.output.resolve()
    configs = {farm: read_config(args.config, args.data_root.resolve(), farm,
        args.start_date.isoformat() if args.start_date else None,
        args.end_date.isoformat() if args.end_date else None, args.threads_per_solve) for farm in args.farms}
    config = next(iter(configs.values()))
    paths = config["continuous_optimization"]
    first, last = map(date.fromisoformat, (paths["start_date"], paths["end_date"]))
    full_comparison = (not args.prepare_only and set(args.farms) == set(FARMS)
                       and set(args.policies) == set(POLICIES)
                       and args.start_date is None and args.end_date is None)
    with batch_lock(output):
        days = check_coverage(configs, first, last)
        source = {**pinned_price_sources(config),
            "xbid_sha256": file_sha256(Path(config["_project_root"]) / config["xbid"]["database"])}
        path = output / "sources.json"
        if path.exists() and json.loads(path.read_text()) != source:
            raise ValueError("Pinned market or forecast inputs changed")
        _atomic_json(path, source)
        dirs = {farm: output / f"farm_{farm}" for farm in configs}
        if not args.prepare_only:
            path = output / "replay_code.json"
            sha = source_sha256()
            code = {"source_sha256": sha, "launcher_sha256": file_sha256(Path(__file__)),
                "reporter_sha256": file_sha256(Path(__file__).with_name("report_da_ida1_xbid_2026.py"))}
            if path.exists() and json.loads(path.read_text()) != code:
                raise ValueError("The replay source has changed since launch. Use a fresh output directory")
            _atomic_json(path, code)
        if full_comparison:
            from report_da_ida1_xbid_2026 import pin_reference_archives

            reference_root = args.reference_root or (
                args.data_root.resolve().parent / "bess_pv_trading_xbid_assets/outputs/xbid_multifarm/annual_k25_pv_poi")
            reference = pin_reference_archives(reference_root.resolve(), args.farms)
            reference_path = output / "original_reference.json"
            if reference_path.exists() and json.loads(reference_path.read_text()) != reference:
                raise ValueError("Original quantity-only comparison archives changed")
            _atomic_json(reference_path, reference)
        pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                   initializer=initialize_worker)
        try:
            pending = {pool.submit(prepare, farm, configs[farm], dirs[farm]): farm for farm in configs}
            receipts = {pending[task]: task.result() for task in as_completed(pending)}
            if any(receipt["days"] != days for receipt in receipts.values()):
                raise ValueError("Farm preparations do not cover the same chronological delivery dates")
            plan = {"first_day": str(first), "last_day": str(last), "delivery_days": len(days),
                "farms": list(configs), "policies": list(args.policies), "workers": args.workers,
                "threads_per_solve": args.threads_per_solve, "status": "prepared"}
            _atomic_json(output / "study.json", plan)
            if not args.prepare_only:
                queued = {pool.submit(run_arm, farm, policy, configs[farm], dirs[farm], receipts[farm]): (farm, policy)
                          for farm in configs for policy in args.policies}
                errors, results = {}, []
                _atomic_json(output / "study.json", {**plan, "status": "running", "trajectories": len(queued)})
                for task in as_completed(queued):
                    farm, policy = queued[task]
                    try:
                        results.append(task.result())
                    except Exception as err:
                        errors[f"farm_{farm}/{policy}"] = str(err)
                        print(f"[farm_{farm}/{policy}] FAILED: {err}", flush=True)
                    if results:
                        report(output, results)
                if not errors and full_comparison:
                    from report_da_ida1_xbid_2026 import write_report

                    try:
                        write_report(output, plan, results, reference)
                    except Exception as err:
                        errors["review"] = str(err)
                        print(f"Final review failed: {err}", flush=True)
                _atomic_json(output / "study.json", {**plan, "status": "failed" if errors else "complete",
                    "completed": len(results), "errors": errors})
                if errors:
                    raise RuntimeError(f"{len(errors)} trajectories or reports failed; see study.json and logs")
        except KeyboardInterrupt:
            stop_workers(pool)
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
