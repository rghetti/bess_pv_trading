"""Preflight the farm study and execute matched auction and continuous-trading arms."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from copy import deepcopy
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess_pv_trading.config import load_config
from bess_pv_trading.simulation.chronos_price_database import file_sha256
from bess_pv_trading.simulation.continuous import _atomic_json, _configuration_fingerprint, replay_continuous_strategy
from bess_pv_trading.simulation.continuous_participation import _profile_inputs
from scripts.run_chronos_soh_participation import initialize_worker, prepare_farm, stop_workers

ALL_AUCTIONS = ("DA", "IDA1", "IDA2", "IDA3")
_WORKER_INPUTS = None


def load_worker(cache):
    """Read the verified shared preparation once per bounded worker."""
    global _WORKER_INPUTS
    initialize_worker()
    with cache.open("rb") as stream:
        _WORKER_INPUTS = pickle.load(stream)


def run_arm(root, name, config, resume):
    """Keep an independent history, checkpoint, and immutable ledger per arm."""
    destination = root / "runs" / name
    gates = config["gme_oracle_experiment"]["participating_auctions"]
    fingerprint = _configuration_fingerprint(config)
    complete = destination / "json/manifest.json"
    if resume and complete.is_file():
        prior = json.loads(complete.read_text())
        if prior["status"] == "complete":
            if prior["config_fingerprint"] != fingerprint or prior["input_fingerprint"] != _WORKER_INPUTS["input_fingerprint"]:
                raise ValueError(f"Completed inputs differ for {name}")
            return name
    def progress(message):
        print(f"[{name}] {message}", flush=True)
    replay_continuous_strategy(config, _profile_inputs(_WORKER_INPUTS, gates), "integrated",
                               destination, resume=resume and destination.exists(),
                               progress=progress, config_fingerprint=fingerprint)
    return name


def study_arms(config, comparison="da"):
    """Share every asset and price input while changing only market participation."""
    seeds = config["xbid"]["seeds"]
    if len(seeds) != len(set(seeds)) or not seeds:
        raise ValueError("Expected distinct XBID random seeds")
    if comparison not in {"da", "four-auctions"}:
        raise ValueError(f"Unknown XBID comparison: {comparison}")
    cases = [("all_auctions", ALL_AUCTIONS, None)]
    if comparison == "da":
        cases.insert(0, ("da_only", ["DA"], None))
    gates = ALL_AUCTIONS if comparison == "four-auctions" else ["DA"]
    prefix = "all_auctions" if comparison == "four-auctions" else "da"
    cases.extend((f"{prefix}_xbid_{seed}", gates, seed) for seed in seeds)
    arms = {}
    for name, profile, seed in cases:
        arm = deepcopy(config)
        arm["xbid"].update(enabled=seed is not None, seed=seed)
        arm["gme_oracle_experiment"]["participating_auctions"] = list(profile)
        arms[name] = arm
    return arms


def preflight(root, config):
    """Pin the data, cutoff-specific weather, model bundle and public match archive."""
    from bess_pv_trading.simulation.xbid_market import XbidMarket

    settings = config["continuous_optimization"]
    data = Path(config["_project_root"])
    cache = root / "prepared.pkl"
    receipt = root / "preflight.json"
    fingerprint = _configuration_fingerprint(config)
    if not receipt.exists():
        result = prepare_farm(config["farm_id"], config, cache, root)
        _atomic_json(receipt, dict(result, config_fingerprint=fingerprint))
    record = json.loads(receipt.read_text())
    if record["config_fingerprint"] != fingerprint or not cache.is_file() or record["cache_bytes"] != cache.stat().st_size:
        raise ValueError("Cached preflight configuration or file differs")
    provenance = json.loads((root / "json/input_provenance.json").read_text())
    model = config["pv"]["forecast_replacement"]["models_by_farm"][str(config["farm_id"])]["name"]
    from datetime import datetime
    for forecast in provenance["weather_forecasts"]:
        if (forecast["provenance"].get("reviewed_hpo_model") != model
                or datetime.fromisoformat(forecast["available_at_utc"]) > datetime.fromisoformat(forecast["cutoff_utc"])):
            raise ValueError("Unpinned or ineligible neural forecast in prepared inputs")
    counts = Counter()
    cancellations = []
    for day, detail in provenance["days"].items():
        pv = detail["pv_provenance"]
        if pv["initial_forecast_model"] != model or pv["realized_power_missing_fallback_intervals"]:
            raise ValueError(f"Unexpected PV model or forecast substitution on {day}")
        counts.update(pv["curated_realized_pv"]["source_counts"])
        cancellations.extend(dict(day=day, **item) for item in detail["skipped_auctions"])
    record.update(pv_source_counts=dict(counts), model=model, cancellations=cancellations,
                  forecast_cutoffs=len(provenance["weather_forecasts"]))
    # Verify the actual market snapshot against its producer's checksum.
    market = data / config["gme_oracle_experiment"]["price_database"]
    if market != data / config["settlement"]["database_path"]:
        raise ValueError("Auction and settlement inputs must share the pinned market snapshot")
    if file_sha256(market) != json.loads(market.with_suffix(".manifest.json").read_text())["snapshot_sha256"]:
        raise ValueError("Source market snapshot checksum mismatch")
    pool = XbidMarket.from_database(data / config["xbid"]["database"], settings["start_date"],
                                    settings["end_date"], config["xbid"]["seeds"][0])
    if record.get("xbid_fingerprint", pool.fingerprint) != pool.fingerprint:
        raise ValueError("Public XBID archive differs from the pinned preflight")
    record["xbid_fingerprint"] = pool.fingerprint
    record["xbid_market"] = pool.provenance
    digest = file_sha256(cache)
    if record.get("prepared_sha256", digest) != digest:
        raise ValueError("Prepared inputs checksum mismatch")
    record["prepared_sha256"] = digest
    _atomic_json(receipt, record)
    return record


def comparison_roots(root, comparison):
    if comparison == "matched":
        return {root: "da", root.with_name(root.name + "_four_auctions_xbid"): "four-auctions"}
    return {root: comparison}


def share_preflight(source, destination, prepared):
    """Publish a locally usable copy of each input, without downloading or preparing it twice."""
    for name in ("prepared.pkl", "json/study_config.json", "json/input_provenance.json", "preflight.json"):
        original, target = source / name, destination / name
        if target.exists():
            expected = prepared["prepared_sha256"] if name == "prepared.pkl" else file_sha256(original)
            if file_sha256(target) != expected:
                raise ValueError(f"Companion preparation differs: {name}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            temporary = Path(staging) / target.name
            try:
                os.link(original, temporary)
            except OSError:
                shutil.copy2(original, temporary)
            temporary.replace(target)


def publish_control(source, destination, prepared, config, source_state):
    """Install the completed control as one directory and pin all copied files in the audit receipt."""
    name = "all_auctions"
    original, target = source / "runs" / name, destination / "runs" / name
    if source_state["status"] != "complete" or name not in source_state["completed"]:
        raise ValueError("Cannot publish the shared control before the source comparison passes its audit")
    completed = json.loads((original / "json/manifest.json").read_text())
    expectation = {"input_fingerprint":prepared["input_fingerprint"], "config_fingerprint":_configuration_fingerprint(config)}
    if completed["status"] != "complete" or any(completed[key] != value for key, value in expectation.items()):
        raise ValueError("Cannot reuse an incomplete or incompatible control")
    def inventory(directory):
        return {p.relative_to(directory).as_posix(): file_sha256(p) for p in sorted(directory.rglob("*")) if p.is_file()}
    hashes = inventory(original)
    if target.exists():
        if inventory(target) != hashes:
            raise ValueError("Existing copied control differs from the verified source")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            staged = Path(staging) / name
            shutil.copytree(original, staged)
            if inventory(staged) != hashes:
                raise ValueError("Staged control failed checksum verification")
            staged.rename(target)
    _atomic_json(destination / "reused_control.json", {"arm":name, "source_run":source.name,
        "source_git_revision":source_state["git_revision"], "prepared_sha256":prepared["prepared_sha256"],
        **expectation, "files_sha256":hashes})


def study(root, config, run, resume, workers, comparison="da"):
    """Share a bounded pool across unique trajectories and publish each comparison in its own layout."""
    layouts = comparison_roots(root, comparison)
    cases = {folder:study_arms(config, mode) for folder, mode in layouts.items()}
    prior = {}
    for folder, arms in cases.items():
        path = folder / "manifest.json"
        previous = json.loads(path.read_text()) if path.is_file() else None
        if previous is not None and (previous["cases"] != list(arms) or run and not resume):
            raise ValueError("Use a new run directory or resume an identical comparison")
        prior[folder] = previous
    prepared = preflight(root, config)
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*.py")) + [Path(__file__).resolve()]:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    identity = {"configuration": _configuration_fingerprint(config), "inputs": prepared["input_fingerprint"],
                "market": prepared["xbid_fingerprint"], "source": digest.hexdigest()}
    if any(previous and previous["identity"] != identity for previous in prior.values()):
        raise ValueError("Use a new run directory or resume an identical run")
    for folder, arms in cases.items():
        if folder != root:
            share_preflight(root, folder, prepared)
        for name, arm in arms.items():
            _atomic_json(folder / "arm_configs" / f"{name}.json", arm)
    # The two reports both need the same all-auction non-XBID control.
    jobs = {}
    for folder, arms in cases.items():
        for name, arm in arms.items():
            if name in jobs:
                if arm != jobs[name][1]:
                    raise ValueError(f"Shared study arm has incompatible configurations: {name}")
            else:
                jobs[name] = (folder, arm)
    if not run:
        print(f"Preflight passed. {len(prepared['days'])} days, {len(jobs)} distinct trajectories.", flush=True)
        return
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    states = {}
    for folder, mode in layouts.items():
        states[folder] = {"status":"running", "identity":identity, "cases":list(cases[folder]), "completed":[],
             "comparison":mode, "git_revision":prior[folder]["git_revision"] if prior[folder] else revision,
             "workers":workers, "solver_threads":config["solver"]["threads"]}
        _atomic_json(folder / "manifest.json", states[folder])
    pool = None
    try:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=load_worker, initargs=(root / "prepared.pkl",))
        if comparison == "matched":
            work = ["da_only", "all_auctions"]
            for seed in config["xbid"]["seeds"]:
                work.extend((f"da_xbid_{seed}", f"all_auctions_xbid_{seed}"))
        else:
            work = sorted(jobs, key=lambda name: (not jobs[name][1]["xbid"]["enabled"], name))
        futures = {pool.submit(run_arm, jobs[name][0], name, jobs[name][1], resume):jobs[name][0] for name in work}
        for future in as_completed(futures):
            folder = futures[future]
            states[folder]["completed"].append(future.result())
            _atomic_json(folder / "manifest.json", states[folder])
        pool.shutdown()
        from scripts.report_xbid_participation import report
        for folder in layouts:
            if folder != root:
                publish_control(root, folder, prepared, cases[folder]["all_auctions"], states[root])
                states[folder]["completed"].append("all_auctions")
                _atomic_json(folder / "manifest.json", states[folder])
            report(folder)
            states[folder]["status"] = "complete"
            _atomic_json(folder / "manifest.json", states[folder])
    except BaseException as error:
        if pool is not None and pool._processes is not None:
            stop_workers(pool)
        for folder, state in states.items():
            if state["status"] != "complete":
                state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
                _atomic_json(folder / "manifest.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research/xbid_farm910_july.yaml")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2,
                        help="Maximum number of concurrent trajectories across both comparisons")
    parser.add_argument("--comparison", choices=["da", "four-auctions", "matched"], default="da",
                        help="Use matched to run both participation comparisons with a shared control and worker pool")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    config["_project_root"] = str(args.data_root.resolve())
    settings = config["continuous_optimization"]
    run_id = settings["run_id"] + ("_four_auctions_xbid" if args.comparison == "four-auctions" else "")
    root = (args.output or (ROOT / settings["output_root"] / run_id)).resolve()
    with ExitStack() as locks:
        for directory in sorted(comparison_roots(root, args.comparison)):
            directory.mkdir(parents=True, exist_ok=True)
            lock = locks.enter_context((directory / "run.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        study(root, config, args.run, args.resume, args.workers, args.comparison)


if __name__ == "__main__":
    main()
