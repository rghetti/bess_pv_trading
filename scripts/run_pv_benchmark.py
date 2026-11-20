"""Preflight, launch and report the historical Italian PV/BESS literature benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import date
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
import pickle
import sys

import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess_pv_trading.config import load_config
from bess_pv_trading.simulation.chronos_price_database import file_sha256
from bess_pv_trading.simulation.continuous import ContinuousReplay, _atomic_json, _configuration_fingerprint, json_default
from bess_pv_trading.simulation.continuous_inputs import (_fingerprint, _prepare_ensemble_updates, _prepare_pv_ensembles)
from bess_pv_trading.simulation.continuous_participation import _profile_inputs
from bess_pv_trading.simulation.literature_benchmark import (SOURCE, benchmark_cases, case_config,
    metered_inputs, metered_values)
from bess_pv_trading.simulation.realtime_mpc_study import _freeze_source, _ledger_signature, _validate_frozen
from bess_pv_trading.simulation.xbid_market import XbidMarket
from scripts.preflight_pv_benchmark import preflight
from scripts.report_pv_benchmark import audit_trajectory, reconcile_pilot, report
from scripts.run_chronos_soh_participation import initialize_worker, prepare_farm, stop_workers
from scripts.run_xbid_multifarm import batch_lock, farm_configs, source_sha256


def study_recipe(args):
    settings = load_config(args.config)["literature_benchmark"]
    period = settings[args.scope]
    base = args.config.parent / settings["replay_config"]
    configs = farm_configs(base, args.data_root, period["farms"], date.fromisoformat(period["start"]),
                           date.fromisoformat(period["end"]), settings["solver_threads"])
    archive = (args.ensemble or args.data_root / settings["ensemble_archive"]).resolve()
    for config in configs.values():
        config["continuous_optimization"]["pv_ensemble"].update(zarr=str(archive), member_count=settings["ensemble_members"],
            include_deterministic_member=False, issue_context_missing_policy="same_vintage_deterministic",
            cycle_updates="latest_available", planning_imbalance_penalty_eur_per_mwh=settings["auction_residual_penalty_eur_per_mwh"])
        config["realtime_mpc"]["ensemble_include_deterministic_member"] = False
    case_list = benchmark_cases(settings, next(iter(configs.values()))["xbid"]["seeds"], pilot=args.scope == "pilot")
    return settings, configs, archive, case_list


def _write_pickle(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


@lru_cache(maxsize=3)
def read_cache(path):
    # The parent verifies each complete pickle before any worker can load it.
    with path.open("rb") as stream:
        return pickle.load(stream)


def cached(path, identity, build):
    """Publish a complete cache before its checksum receipt; retry incomplete publication."""
    receipt = path.with_suffix(".receipt.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["identity"] != identity or file_sha256(path) != saved["sha256"]:
            raise ValueError(f"Prepared input differs from its receipt: {path}")
    else:
        build()
        _atomic_json(receipt, {"identity": identity, "sha256": file_sha256(path)})


def prepare_members(folder, config):
    """Prepare member trajectories once per farm without repeating point inference."""
    prepared = read_cache(folder / "point.pkl")
    books = {day: {"grid": daily["grid"], "schedule": daily["schedule"]}
             for day, daily in prepared["days_data"].items()}
    info = _prepare_pv_ensembles(config, books)
    _prepare_ensemble_updates(config, books, info)
    overlay = {day: {k: v for k, v in book.items() if k.startswith("ensemble_")} for day, book in books.items()}
    _write_pickle(folder / "ensemble.pkl", (overlay, info))
    read_cache.cache_clear()


def save_frozen_source(path, config, prepared, replay):
    """Sign the on-disk representation, including ISO timestamps and native numbers."""
    frozen = _freeze_source(config, prepared, replay)
    frozen["source_strategy"] = "all_auctions_point_forecast_causal_tracker"
    frozen = json.loads(json.dumps(frozen, default=json_default, allow_nan=False))
    frozen["sha256"] = _fingerprint(frozen)
    _validate_frozen(config, prepared, frozen)
    _atomic_json(path, frozen)


def run_case(folder, case, config, resume):
    """Run the normal chronological event engine and audit all binding cash and energy."""
    prepared = _profile_inputs(read_cache(folder / "point.pkl"), case.gates)
    if case.realized == "metered":
        with xr.open_zarr(config["continuous_optimization"]["pv_ensemble"]["zarr"], consolidated=True, chunks=None) as ds:
            values = metered_values(ds, config["farm_id"], prepared["full_grid"].starts)
        prepared = metered_inputs(prepared, values)
    if case.auction_pv.startswith("ensemble") or case.controller.startswith("ensemble"):
        overlay, evidence = read_cache(folder / "ensemble.pkl")
        prepared["days_data"] = {day: {**book, **overlay[day]} for day, book in prepared["days_data"].items()}
        prepared["provenance"] = {**prepared["provenance"], "pv_ensemble": evidence}
        prepared["input_fingerprint"] = _fingerprint([prepared["input_fingerprint"], evidence])
    if case.adviser != "off":
        prepared["xbid_market"] = read_cache(folder.parent / "market.pkl")
    frozen_path = folder / "fixed_submissions.json"
    if case.frozen_book:
        frozen = json.loads(frozen_path.read_text())
        _validate_frozen(config, prepared, frozen)
        prepared["frozen_commitments"] = frozen
    destination = folder / "runs" / case.name
    receipt = destination / "json/benchmark_audit.json"
    fingerprint = _configuration_fingerprint(config)
    if resume and receipt.exists():
        proof = json.loads(receipt.read_text())
        if (proof["config_fingerprint"] != fingerprint or proof["input_fingerprint"] != prepared["input_fingerprint"]
                or file_sha256(destination / "csv/benchmark_daily.csv") != proof["daily_sha256"]):
            raise ValueError(f"Completed trajectory differs: {case.name}")
        return case.name
    replay = ContinuousReplay(config, prepared, "integrated", destination, resume=resume and destination.exists())
    replay.run()
    if case.name == SOURCE:
        save_frozen_source(frozen_path, config, prepared, replay)
    if case.frozen_book and _ledger_signature([asdict(t) for t in replay.market.accepted_trades]) != _ledger_signature(frozen["accepted_trades"]):
        raise ValueError(f"Physical controller changed immutable submissions in {case.name}")
    proof = audit_trajectory(destination, config, case, prepared)
    _atomic_json(receipt, dict(proof, config_fingerprint=fingerprint, input_fingerprint=prepared["input_fingerprint"],
                               daily_sha256=file_sha256(destination / "csv/benchmark_daily.csv")))
    return case.name


def run_wave(folder, cases, base, workers, resume):
    if not cases:
        return
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=initialize_worker)
    try:
        futures = [pool.submit(run_case, folder, case, case_config(base, case), resume) for case in cases]
        for future in as_completed(futures):
            print(f"{folder.name}: audited {future.result()}", flush=True)
    except BaseException:
        stop_workers(pool)
        raise
    else:
        pool.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "run", "report"])
    parser.add_argument("--scope", choices=["pilot", "historical"], default="pilot")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research/pv_literature_benchmark.yaml")
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "bess_pv_trading")
    parser.add_argument("--ensemble", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/pv_literature_benchmark")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    settings, configs, archive, cases = study_recipe(args)
    root = args.output.resolve() / args.scope
    with batch_lock(root):
        if args.action == "report":
            return report(root, settings, configs, cases)
        evidence = preflight(configs, archive)
        base = next(iter(configs.values()))
        xbid_path = Path(base["_project_root"]) / base["xbid"]["database"]
        evidence["xbid_database_sha256"] = file_sha256(xbid_path)
        reference = ROOT / settings["archived_july_daily"]
        code = _fingerprint([source_sha256(), *(file_sha256(Path(__file__).with_name(name)) for name in
            ("run_pv_benchmark.py", "preflight_pv_benchmark.py", "report_pv_benchmark.py", "report_xbid_participation.py"))])
        protocol = _fingerprint([settings, code, evidence["price_pins"], evidence["xbid_database_sha256"],
                                 file_sha256(reference), str(archive)])
        identity = _fingerprint([protocol, evidence, [asdict(c) for c in cases],
                                 [_configuration_fingerprint(c) for c in configs.values()]])
        path = root / "preflight.json"
        if (path.exists() and (root / "study.json").exists()
                and json.loads(path.read_text())["identity"] != identity):
            raise ValueError("Study inputs or code changed. Choose a new output directory.")
        _atomic_json(path, dict(identity=identity, protocol=protocol, scope=args.scope, archived_daily_sha256=file_sha256(reference),
            workers=settings["workers"], solver_threads=settings["solver_threads"], bootstrap=settings["bootstrap"],
            trajectories_per_farm=[asdict(c) for c in cases], **evidence))
        print(f"{args.scope}: {len(configs)} farm(s), {len(evidence['days'])} days, "
              f"{len(cases)} trajectories per farm, {len(evidence['markets']['omitted_sessions'])} omitted sessions", flush=True)
        if args.action == "preflight":
            return
        archive_receipt = args.output.resolve() / "pilot/archive_reconciliation.json"
        if args.scope == "historical":
            pilot = json.loads(archive_receipt.read_text()) if archive_receipt.is_file() else {}
            summary = archive_receipt.parent / "report/audit.json"
            pilot_preflight = archive_receipt.parent / "preflight.json"
            completed = json.loads(summary.read_text()) if summary.is_file() else {}
            if (pilot.get("status") != "passed" or pilot.get("protocol") != protocol
                    or completed.get("status") != "passed" or not pilot_preflight.exists()
                    or completed["identity"] != json.loads(pilot_preflight.read_text())["identity"]):
                raise ValueError("Run the July pilot to reconcile the archived cases before the historical comparison")
        state = root / "study.json"
        if state.exists() and not args.resume:
            raise FileExistsError("This benchmark already has trajectories. Use --resume or a new output.")
        _atomic_json(state, {"identity": identity, "status": "running"})
        period = settings[args.scope]
        market_file = root / "market.pkl"
        cached(market_file, identity, lambda: _write_pickle(market_file, XbidMarket.from_database(
            xbid_path, period["start"], period["end"], base["xbid"]["seeds"][0])))
        for farm, config in configs.items():
            folder = root / f"farm_{farm}"
            point = folder / "point.pkl"
            cached(point, identity, lambda: prepare_farm(farm, config, point, folder))
            # Start with the archived July settings. The data-replay check precedes any comparison.
            legacy = [c for c in cases if c.archive]
            if legacy:
                run_wave(folder, legacy, config, settings["workers"], args.resume)
                reconcile_pilot(folder, legacy, reference, settings["reconciliation_tolerance"], protocol)
            run_wave(folder, [c for c in cases if c.name == SOURCE], config, settings["workers"], args.resume)
            remaining = [c for c in cases if not c.archive and c.name != SOURCE]
            members = [c for c in remaining if c.auction_pv.startswith("ensemble") or c.controller.startswith("ensemble")]
            run_wave(folder, [c for c in remaining if c not in members], config, settings["workers"], args.resume)
            cached(folder / "ensemble.pkl", identity, lambda: prepare_members(folder, config))
            run_wave(folder, members, config, settings["workers"], args.resume)
        report(root, settings, configs, cases)
        _atomic_json(state, {"identity": identity, "status": "complete"})


if __name__ == "__main__":
    main()
