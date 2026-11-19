"""Preflight the farm study and execute matched auction and continuous-trading arms."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path
import pickle
import subprocess
import sys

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


def study_arms(config):
    """Share every asset and price input while changing only market participation."""
    seeds = config["xbid"]["seeds"]
    if len(seeds) != len(set(seeds)) or not seeds:
        raise ValueError("Expected distinct XBID random seeds")
    cases = [("da_only", ["DA"], None), ("all_auctions", list(ALL_AUCTIONS), None)]
    cases.extend((f"da_xbid_{seed}", ["DA"], seed) for seed in seeds)
    arms = {}
    for name, profile, seed in cases:
        arm = deepcopy(config)
        arm["xbid"].update(enabled=seed is not None, seed=seed)
        arm["gme_oracle_experiment"]["participating_auctions"] = profile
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
    record["xbid_fingerprint"] = pool.fingerprint
    record["xbid_market"] = pool.provenance
    digest = file_sha256(cache)
    if record.get("prepared_sha256", digest) != digest:
        raise ValueError("Prepared inputs checksum mismatch")
    record["prepared_sha256"] = digest
    _atomic_json(receipt, record)
    return record


def study(root, config, run, resume, workers):
    """Check identities, queue the three policies, and audit all completed trajectories."""
    prepared = preflight(root, config)
    cases = study_arms(config)
    for name, arm in cases.items():
        _atomic_json(root / "arm_configs" / f"{name}.json", arm)
    if not run:
        print(f"Preflight passed. {len(prepared['days'])} days, {len(cases)} trajectories.", flush=True)
        return
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*.py")) + [Path(__file__).resolve()]:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    identity = {"configuration": _configuration_fingerprint(config), "inputs": prepared["input_fingerprint"],
                "market": prepared["xbid_fingerprint"], "source": digest.hexdigest()}
    manifest = root / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if not resume or previous["identity"] != identity:
            raise ValueError("Use a new run directory or resume an identical run")
    state = {"status":"running", "identity":identity, "cases":list(cases), "completed":[],
             "git_revision": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
             "workers":workers, "solver_threads":config["solver"]["threads"]}
    _atomic_json(manifest, state)
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=load_worker, initargs=(root / "prepared.pkl",))
    try:
        # Start the expensive advisers early while bounding total parallelism.
        work = sorted(cases, key=lambda name: (not cases[name]["xbid"]["enabled"], name))
        futures = [pool.submit(run_arm, root, name, cases[name], resume) for name in work]
        for future in as_completed(futures):
            state["completed"].append(future.result())
            _atomic_json(manifest, state)
        pool.shutdown()
        from scripts.report_xbid_participation import report
        report(root)
        state["status"] = "complete"
    except BaseException as error:
        if pool._processes is not None:
            stop_workers(pool)
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        raise
    finally:
        _atomic_json(manifest, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research/xbid_farm910_july.yaml")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=2)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    config["_project_root"] = str(args.data_root.resolve())
    settings = config["continuous_optimization"]
    root = (args.output or (ROOT / settings["output_root"] / settings["run_id"])).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        study(root, config, args.run, args.resume, args.workers)


if __name__ == "__main__":
    main()
