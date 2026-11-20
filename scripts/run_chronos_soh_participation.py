"""Prepare shared farm inputs and queue 40 independent SOH participation replays."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bess_pv_trading.config import load_config
from bess_pv_trading.participation import participation_profiles, profile_id
from bess_pv_trading.simulation.continuous import _atomic_json, _configuration_fingerprint
from bess_pv_trading.simulation.continuous_participation import _profile_inputs, _strategy_output_config
from bess_pv_trading.simulation.synthetic import write_json


_WORKER_INPUTS = {}
_TORCH_READY = False


def interrupt_worker(signum, frame):
    """Unwind an active replay after its parent requests termination."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt("Worker interrupted")


def initialize_worker():
    """Limit native libraries and let the parent own Ctrl-C handling."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, interrupt_worker)
    from bess_pv_trading.parallel import configure_worker_threads
    configure_worker_threads(1, False)


def stop_workers(pool, timeout=5):
    """Stop active workers, escalating when native code delays signal handling."""
    processes = tuple(pool._processes.values())
    previous_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        # Give workers a bounded opportunity to record interrupted checkpoints.
        for process in processes:
            if process.is_alive():
                process.terminate()
        deadline = time.monotonic() + timeout
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
        # Native solver calls can prevent Python from processing SIGTERM.
        for process in processes:
            if process.is_alive():
                process.kill()
        pool.shutdown(wait=True, cancel_futures=True)
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def cases_for(config):
    """List configured profiles and explicitly enabled reference cases."""
    profiles = participation_profiles(config["continuous_participation_study"])
    cases = [(profile_id(profile), profile, "integrated", False) for profile in profiles]
    all_auctions = ("DA", "IDA1", "IDA2", "IDA3")
    study = config["continuous_participation_study"]
    if study.get("compare_price_modes", False):
        profiles = participation_profiles(study)
        cases = []
        for oracle, label in ((False, "chronos"), (True, "oracle")):
            for profile in profiles:
                cases.append((f"{label}__{profile_id(profile)}", profile, "integrated", oracle))
            cases.append((f"{label}__sequential_all_auctions", all_auctions, "current_auction_only", oracle))
            cases.append((f"{label}__perfect_pv_all_auctions", all_auctions, "perfect_pv", oracle))
        return cases
    if study.get("sequential_all_auctions_baseline", True):
        cases.append(("sequential_all_auctions", all_auctions, "current_auction_only", False))
    if study.get("perfect_pv_baseline", True):
        cases.append(("perfect_pv_prices_all_auctions", all_auctions, "perfect_pv", True))
    return cases


def case_config(config, oracle):
    """Use realized future prices only for the explicit perfect-information reference."""
    result = _strategy_output_config(deepcopy(config))
    if oracle:
        result["energy_price_forecast"]["auction_enabled"] = False
        result["energy_price_forecast"].pop("chronos_database", None)
        result["gme_oracle_experiment"]["price_information"] = "perfect_foresight_actual_clearing_curves"
    return result


def prepare_farm(farm, config, cache_path, output):
    """Preflight once per farm and write its complete shared, temporary cache."""
    from bess_pv_trading.simulation.continuous_inputs import prepare_continuous_inputs

    global _TORCH_READY
    if not _TORCH_READY:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        _TORCH_READY = True

    def progress(message):
        print(f"[farm {farm} preflight] {message}", flush=True)

    prepared = prepare_continuous_inputs(config, progress=progress)
    if prepared["imbalance_prices_eur_per_mwh"] is None:
        raise ValueError("Actual imbalance settlement prices are required")
    output = Path(output)
    (output / "json").mkdir(parents=True, exist_ok=True)
    write_json(output / "json/study_config.json", config)
    write_json(output / "json/input_provenance.json", prepared["provenance"])
    path = Path(cache_path)
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("wb") as stream:
            pickle.dump(prepared, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"farm": farm, "input_fingerprint": prepared["input_fingerprint"],
            "days": list(prepared["days"]), "cache_bytes": path.stat().st_size}


def audit_case(destination, config):
    """Independently reconcile saved trades, dispatch, cash and continuous energy."""
    import numpy as np
    import pandas as pd
    from bess_pv_trading.numerical_tolerances import continuous_tolerances

    destination = Path(destination)
    dispatch = pd.read_csv(destination / "csv/realized_dispatch.csv")
    trades = pd.read_csv(destination / "csv/accepted_trades.csv")
    tolerance = continuous_tolerances(config)
    if dispatch.empty or dispatch.interval_id.duplicated().any() or trades.trade_id.duplicated().any():
        raise ValueError("Ledger audit found empty dispatch or duplicate identities")
    starts = pd.to_datetime(dispatch.start, utc=True)
    ends = pd.to_datetime(dispatch.end, utc=True)
    if len(dispatch) > 1 and not starts.iloc[1:].reset_index(drop=True).equals(ends.iloc[:-1].reset_index(drop=True)):
        raise ValueError("Ledger audit found gaps or overlap in the delivery timeline")
    if len(dispatch) > 1 and not tolerance.close(dispatch.energy_start_mwh.iloc[1:], dispatch.energy_end_mwh.iloc[:-1]).all():
        raise ValueError("Ledger audit found a discontinuity in battery energy")
    trades = trades[trades.interval_id.isin(set(dispatch.interval_id))].copy()
    if not tolerance.close(trades.quantity_mwh * trades.price_eur_per_mwh, trades.cashflow_eur, monetary=True).all():
        raise ValueError("Ledger audit found auction cash different from executed quantity times clearing price")
    submitted = pd.to_datetime(trades.submission_time, utc=True)
    published = pd.to_datetime(trades.publication_time, utc=True)
    is_xbid = trades.get("auction", pd.Series("", index=trades.index)).eq("XBID")
    if (published < submitted).any() or (published.eq(submitted) & ~is_xbid).any():
        raise ValueError("Ledger audit found clearing publication before submission")
    xbid_cash = dispatch.get("xbid_cashflow_eur", pd.Series(0.0, index=dispatch.index))
    xbid_by_day = trades.loc[is_xbid].groupby("delivery_day").cashflow_eur.sum()
    observed = xbid_cash.groupby(dispatch.delivery_day).sum()
    if not tolerance.close(xbid_by_day.reindex(observed.index, fill_value=0), observed, monetary=True).all():
        raise ValueError("Ledger audit found unreconciled XBID cash")
    booked = trades.loc[~is_xbid].groupby("delivery_day").cashflow_eur.sum()
    actual = dispatch.groupby("delivery_day").auction_revenue_eur.sum()
    aligned = booked.reindex(actual.index, fill_value=0)
    if not tolerance.close(aligned, actual, monetary=True).all():
        raise ValueError("Ledger audit found unreconciled daily auction revenue")
    imbalance = dispatch.grid_mw * dispatch.duration_hours - dispatch.net_position_mwh
    if not tolerance.close(imbalance, dispatch.imbalance_mwh).all():
        raise ValueError("Ledger audit found imbalance inconsistent with physical delivery")
    negative_price = dispatch.get("imbalance_negative_price_eur_mwh", dispatch.imbalance_price_eur_mwh)
    settlement = imbalance.clip(lower=0) * dispatch.imbalance_price_eur_mwh + imbalance.clip(upper=0) * negative_price
    if not tolerance.close(settlement, dispatch.imbalance_cashflow_eur, monetary=True).all():
        raise ValueError("Ledger audit found inconsistent imbalance settlement")
    net = (dispatch.auction_revenue_eur + xbid_cash + dispatch.imbalance_cashflow_eur - dispatch.degradation_eur
           - dispatch.import_fee_eur - dispatch.transaction_fee_eur - dispatch.imbalance_penalty_eur)
    if not tolerance.close(net, dispatch.net_profit_eur, monetary=True).all():
        raise ValueError("Ledger audit found inconsistent realized net profit")
    result = {"status": "complete", "intervals": len(dispatch), "trades": len(trades),
              "days": int(dispatch.delivery_day.nunique()),
              "auction_revenue_eur": float(actual.sum()), "net_profit_eur": float(net.sum())}
    write_json(destination / "json/independent_ledger_audit.json", result)
    return result


def run_case(farm, config, case, cache_path, output, resume):
    """Run one profile, loading each farm's prepared cache at most once per worker."""
    from bess_pv_trading.simulation.continuous import replay_continuous_strategy

    name, profile, strategy, oracle = case
    cache_key = str(cache_path)
    if cache_key not in _WORKER_INPUTS:
        _WORKER_INPUTS.clear()
        with Path(cache_path).open("rb") as stream:
            _WORKER_INPUTS[cache_key] = pickle.load(stream)
    prepared = _WORKER_INPUTS[cache_key]
    selected_config = case_config(config, oracle)
    fingerprint = hashlib.sha256(f"{_configuration_fingerprint(selected_config)}:{name}".encode()).hexdigest()
    destination = Path(output) / "strategies" / name
    manifest_path = destination / "json/manifest.json"
    if resume and manifest_path.is_file():
        previous = json.loads(manifest_path.read_text())
        if previous.get("status") == "complete":
            if (previous.get("config_fingerprint") != fingerprint
                    or previous.get("input_fingerprint") != prepared["input_fingerprint"]
                    or previous.get("strategy") != strategy):
                raise ValueError(f"Completed trajectory has incompatible inputs: {destination}")
            audit_case(destination, selected_config)
            print(f"[farm {farm} / {name}] already complete and independently audited", flush=True)
            return {"farm": farm, "case": name, "status": "complete", "resumed": True}

    def progress(message):
        print(f"[farm {farm} / {name}] {message}", flush=True)

    summary = replay_continuous_strategy(selected_config, _profile_inputs(prepared, profile), strategy,
        destination, resume=resume and destination.exists(), progress=progress, config_fingerprint=fingerprint)
    audit_case(destination, selected_config)
    return {"farm": farm, "case": name, "status": "complete", "days": summary["delivery_days"]}


def save_farm_comparison(output, summaries, expected_days, plots):
    """Write matched full-period and monthly results with truthful period labels."""
    import numpy as np
    import pandas as pd

    frames = []
    for name, summary in summaries.items():
        frame = pd.DataFrame(summary["daily_kpis"]).copy()
        if frame.delivery_day.duplicated().any() or set(frame.delivery_day) != set(expected_days):
            raise ValueError(f"Incomplete or duplicated delivery days for {name}")
        if not np.isfinite(frame.net_profit_eur.to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite realized daily profits for {name}")
        frame["profile"] = name
        frame["month"] = frame.delivery_day.str[:7]
        frames.append(frame)
    daily = pd.concat(frames, ignore_index=True)
    metrics = ["net_profit_eur", "auction_revenue_eur", "imbalance_cashflow_eur",
               "absolute_imbalance_mwh", "curtailment_mwh", "pv_realized_energy_mwh",
               "degradation_eur"]
    monthly = daily.groupby(["profile", "month"], as_index=False)[metrics].sum()
    monthly_production = monthly["pv_realized_energy_mwh"].replace(0.0, np.nan)
    monthly["absolute_imbalance_pct_of_production"] = 100.0 * monthly["absolute_imbalance_mwh"] / monthly_production
    monthly["curtailment_pct_of_production"] = 100.0 * monthly["curtailment_mwh"] / monthly_production
    totals = daily.groupby("profile", as_index=False)[metrics].sum().sort_values("net_profit_eur", ascending=False)
    # Express imbalance and curtailed energy against the same realized PV production denominator.
    production = totals["pv_realized_energy_mwh"].replace(0.0, np.nan)
    totals["absolute_imbalance_pct_of_production"] = (
        100.0 * totals["absolute_imbalance_mwh"] / production
    )
    totals["curtailment_pct_of_production"] = (
        100.0 * totals["curtailment_mwh"] / production
    )
    totals["delivery_days"] = len(expected_days)
    totals["final_soh"] = totals.profile.map(lambda name: (summaries[name].get("battery_health_summary") or {}).get("final_soh"))
    for label in ("chronos", "oracle"):
        baseline = totals.loc[totals.profile == f"{label}__DA", "net_profit_eur"]
        if len(baseline) and baseline.iloc[0] != 0:
            mask = totals.profile.str.startswith(f"{label}__")
            totals.loc[mask, "gain_pct_vs_da"] = 100.0 * (totals.loc[mask, "net_profit_eur"] - baseline.iloc[0]) / abs(baseline.iloc[0])
    csv = output / "csv"
    csv.mkdir(parents=True, exist_ok=True)
    daily.to_csv(csv / "daily_participation.csv", index=False)
    monthly.to_csv(csv / "monthly_participation.csv", index=False)
    totals.to_csv(csv / "period_participation.csv", index=False)
    if not plots:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = output / "plots"
    destination.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(12, 6), layout="constrained")
    axis.barh(totals.profile, totals.net_profit_eur)
    axis.invert_yaxis()
    axis.set(xlabel="Realized net profit (EUR)", title="Participation: complete replay period")
    figure.savefig(destination / "period_profit_comparison.png", dpi=140)
    plt.close(figure)
    matrix = monthly.pivot(index="profile", columns="month", values="net_profit_eur").reindex(totals.profile)
    figure, axis = plt.subplots(figsize=(max(9, len(matrix.columns)), 6), layout="constrained")
    image = axis.imshow(matrix.to_numpy(), aspect="auto", cmap="viridis")
    axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    axis.set_yticks(range(len(matrix.index)), matrix.index)
    axis.set_title("Realized net profit by delivery month")
    figure.colorbar(image, ax=axis, label="EUR")
    figure.savefig(destination / "monthly_profit_comparison.png", dpi=140)
    plt.close(figure)


def summarize(batch, configs, farm_inputs, results):
    """Aggregate completed trajectories without disguising partial failures."""
    import pandas as pd

    rows = []
    completed = {(row["farm"], row.get("case")) for row in results if row.get("status") == "complete"}
    for farm, config in configs.items():
        available = {}
        output = batch / f"farm_{farm}"
        for name, _, _, oracle in cases_for(config):
            if (farm, name) not in completed:
                continue
            manifest = output / "strategies" / name / "json/manifest.json"
            if not manifest.is_file():
                continue
            document = json.loads(manifest.read_text())
            if document.get("status") != "complete":
                continue
            summary = document["summary"]
            available[name] = summary
            components = summary["components"]
            # Use the same realized-production denominator as the farm comparison.
            production = sum(day["pv_realized_energy_mwh"] for day in summary["daily_kpis"])
            imbalance_pct = 100.0 * summary["absolute_imbalance_mwh"] / production if production > 0 else None
            curtailment_pct = 100.0 * summary["curtailment_mwh"] / production if production > 0 else None
            rows.append({"farm": farm, "case": name, "price_information": "perfect" if oracle else "chronos2_median",
                         "days": summary["delivery_days"], "net_profit_eur": summary["net_profit_eur"],
                         "auction_revenue_eur": components["auction_revenue_eur"],
                         "imbalance_cashflow_eur": components["imbalance_cashflow_eur"],
                         "absolute_imbalance_mwh": summary["absolute_imbalance_mwh"],
                         "curtailment_mwh": summary["curtailment_mwh"],
                         "pv_realized_energy_mwh": production,
                         "absolute_imbalance_pct_of_production": imbalance_pct,
                         "curtailment_pct_of_production": curtailment_pct,
                         "degradation_eur": components["degradation_eur"],
                         "throughput_mwh": summary["throughput_mwh"],
                         "final_soh": (summary.get("battery_health_summary") or {}).get("final_soh"),
                         "fallback_count": summary["fallback_count"]})
        if farm in farm_inputs and len(available) == len(cases_for(config)):
            save_farm_comparison(output, available, farm_inputs[farm]["days"],
                                 config["continuous_participation_study"].get("plots", True))
    table = pd.DataFrame(rows)
    if not table.empty:
        table["gain_pct_vs_da"] = float("nan")
        for (farm, price), group in table.groupby(["farm", "price_information"]):
            label = "oracle" if price == "perfect" else "chronos"
            baseline = group.loc[group.case == f"{label}__DA", "net_profit_eur"]
            if len(baseline) and baseline.iloc[0] != 0:
                table.loc[group.index, "gain_pct_vs_da"] = 100.0 * (group.net_profit_eur - baseline.iloc[0]) / abs(baseline.iloc[0])
    table.to_csv(batch / "summary.csv", index=False)
    lines = ["# Participation replay", "",
             f"Completed trajectories: {len(rows)} of {sum(len(cases_for(config)) for config in configs.values())}.", "",
             "Forecast cases use gate-specific Chronos medians. Perfect-PV cases use realized PV; "
             "their case name identifies whether prices are forecast or perfect. PV models and latest market-data revisions "
             "are retrospective. Gain is relative to the DA-only case for the same farm and price mode, divided by the absolute DA-only profit.", "",
             "| Farm | Case | Days | Net profit EUR | Gain vs DA % | Auction revenue EUR | Imbalance EUR | Absolute imbalance MWh | Imbalance % of PV | Curtailment MWh | Curtailment % of PV | PV production MWh | Wear EUR | Final SOH |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    gains = dict(zip(zip(table.farm, table.case), table.gain_pct_vs_da)) if not table.empty else {}
    for row in rows:
        imbalance_pct = f"{row['absolute_imbalance_pct_of_production']:.2f}%" if row['absolute_imbalance_pct_of_production'] is not None else "N/A"
        curtailment_pct = f"{row['curtailment_pct_of_production']:.2f}%" if row['curtailment_pct_of_production'] is not None else "N/A"
        gain = gains.get((row["farm"], row["case"]), float("nan"))
        soh = f"{row['final_soh']:.5f}" if row['final_soh'] is not None else "N/A"
        lines.append(f"| {row['farm']} | {row['case']} | {row['days']} | {row['net_profit_eur']:.2f} | {gain:.2f} | "
                     f"{row['auction_revenue_eur']:.2f} | {row['imbalance_cashflow_eur']:.2f} | "
                     f"{row['absolute_imbalance_mwh']:.3f} | {imbalance_pct} | {row['curtailment_mwh']:.3f} | {curtailment_pct} | {row['pv_realized_energy_mwh']:.3f} | {row['degradation_eur']:.2f} | {soh} |")
    (batch / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    """Print a plan by default; --run starts the explicitly requested historical replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/research/chronos_soh_participation.yaml"))
    parser.add_argument("--data-root", required=True, help="Main checkout holding pinned data and PV models")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=17)
    parser.add_argument("--threads-per-solve", type=int, default=2)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        parser.error("run-id must contain letters, numbers, periods, underscores or hyphens")
    if args.workers < 1 or args.threads_per_solve < 1:
        parser.error("workers and solver threads must be positive")
    if args.resume and not args.run:
        parser.error("--resume requires --run")
    data_root = Path(args.data_root).resolve()
    base = load_config(args.config)
    batch = data_root / base["continuous_optimization"]["output_root"] / args.run_id
    farms = tuple(int(farm) for farm in base["chronos_soh_study"]["farms"])
    if not farms or len(set(farms)) != len(farms):
        parser.error("Study farms must be a nonempty unique list")
    configs = {}
    for farm in farms:
        config = load_config(args.config, overrides={"farm_id": farm})
        config["_project_root"] = str(data_root)
        config["solver"]["threads"] = args.threads_per_solve
        config["continuous_optimization"]["run_id"] = args.run_id
        configs[farm] = config
    first = configs[farms[0]]
    plan = {"delivery_start": first["continuous_optimization"]["start_date"],
            "delivery_end_inclusive": first["continuous_optimization"]["end_date"], "farms": farms,
            "profiles_per_farm": [case[0] for case in cases_for(first)],
            "trajectories": sum(len(cases_for(config)) for config in configs.values()),
            "workers": args.workers, "gurobi_threads_per_solve": args.threads_per_solve,
            "native_threads_per_worker": 1, "data_root": str(data_root), "output": str(batch)}
    print(json.dumps(plan, indent=2), flush=True)
    if not args.run:
        return 0
    if args.resume and not batch.is_dir():
        parser.error("resume requires an existing run directory")
    from bess_pv_trading.simulation.chronos_price_database import file_sha256
    market = data_root / first["gme_oracle_experiment"]["price_database"]
    settlement = data_root / first["settlement"]["database_path"]
    market_manifest = market.with_suffix(".manifest.json")
    if market != settlement or not market.is_file() or not market_manifest.is_file():
        raise ValueError("A pinned common auction and settlement market catalog is required")
    if json.loads(market_manifest.read_text()).get("snapshot_sha256") != file_sha256(market):
        raise ValueError("Pinned replay market catalog checksum mismatch")
    batch.mkdir(parents=True, exist_ok=args.resume)
    with (batch / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_queue(batch, configs, plan, args)


def source_fingerprint():
    """Pin the replay implementation used to create resumable checkpoints."""
    digest = hashlib.sha256()
    paths = sorted((ROOT / "src").rglob("*.py"))
    paths.append(Path(__file__).resolve())
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_queue(batch, configs, plan, args):
    """Dynamically share configured process slots between preparation and trajectories."""
    manifest_path = batch / "manifest.json"
    fingerprints = {str(farm): _configuration_fingerprint(config) for farm, config in configs.items()}
    code_sha256 = source_fingerprint()
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    if args.resume:
        previous = json.loads(manifest_path.read_text())
        if (previous.get("configuration_fingerprints") != fingerprints
                or previous.get("source_sha256") != code_sha256):
            raise ValueError("Cannot resume with changed study settings, input locations or replay code")
    state = {"status": "running", "plan": plan, "configuration_fingerprints": fingerprints,
             "code_revision": revision, "source_sha256": code_sha256,
             "prepared_farms": {}, "results": []}
    _atomic_json(manifest_path, state)
    farm_inputs = {}
    # Cache is shared on disk across processes and removed after workers exit.
    with tempfile.TemporaryDirectory(prefix=".farm-cache-", dir=batch) as cache_name:
        cache = Path(cache_name)
        pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=initialize_worker)
        try:
            futures = {pool.submit(prepare_farm, farm, config, cache / f"farm_{farm}.pkl", batch / f"farm_{farm}"):
                       ("prepare", farm, None) for farm, config in configs.items()}
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    kind, farm, name = futures.pop(future)
                    try:
                        result = future.result()
                    except Exception as error:
                        result = {"farm": farm, "case": name, "status": "failed", "error": str(error),
                                  "traceback": "".join(traceback.format_exception(error))}
                        print(f"[farm {farm} / {name or 'preflight'}] FAILED: {error}", flush=True)
                        state["results"].append(result)
                    else:
                        if kind == "prepare":
                            farm_inputs[farm] = result
                            state["prepared_farms"][str(farm)] = result
                            for case in cases_for(configs[farm]):
                                pending = pool.submit(run_case, farm, configs[farm], case, cache / f"farm_{farm}.pkl",
                                                      batch / f"farm_{farm}", args.resume)
                                futures[pending] = ("case", farm, case[0])
                        else:
                            state["results"].append(result)
                            completed = sum(row["status"] == "complete" for row in state["results"])
                            print(f"Completed {completed}/{plan['trajectories']} trajectories", flush=True)
                    _atomic_json(manifest_path, state)
        except BaseException as error:
            state["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            _atomic_json(manifest_path, state)
            stop_workers(pool)
            raise
        else:
            pool.shutdown(wait=True)
    completed = sum(row["status"] == "complete" for row in state["results"])
    state["status"] = "complete" if completed == plan["trajectories"] else "completed_with_failures"
    try:
        summarize(batch, configs, farm_inputs, state["results"])
    except Exception as error:
        state["status"] = "report_failed"
        state["report_error"] = str(error)
        _atomic_json(manifest_path, state)
        raise
    _atomic_json(manifest_path, state)
    return 0 if completed == plan["trajectories"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
