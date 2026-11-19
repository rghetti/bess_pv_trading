"""Run continuous K25 XBID participation trajectories across farms and delivery dates."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import date, timedelta
import fcntl
import hashlib
from itertools import zip_longest
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import shutil
import signal
import subprocess
import sys

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess_pv_trading.config import load_config
from bess_pv_trading.simulation.chronos_price_database import file_sha256
from bess_pv_trading.simulation.continuous import _atomic_json, _configuration_fingerprint, replay_continuous_strategy
from bess_pv_trading.simulation.continuous_participation import _profile_inputs
from scripts.run_chronos_soh_participation import initialize_worker, stop_workers
from scripts.run_xbid_participation import preflight, study_arms

DEFAULT_CONFIG = ROOT / "configs/research/xbid_multifarm_k25.yaml"
FARMS = (1, 345, 901, 910)
_worker_cache = None
_worker_inputs = None


def farm_configs(config_path, data_root, farms, start, end, threads):
    if not farms or len(set(farms)) != len(farms):
        raise ValueError("Choose distinct farm IDs")
    if start > end or start.year < 2025 or threads < 1:
        raise ValueError("Require ordered delivery dates (2025 onward) and positive solver threads")
    configs = {}
    for farm in farms:
        config = load_config(config_path, overrides={"farm_id": farm, "solver": {"threads": threads},
            "continuous_optimization": {"start_date": start.isoformat(), "end_date": end.isoformat(),
                                        "context_end_date": end.isoformat()}})
        config["_project_root"] = str(data_root.resolve())
        mpc, xbid = config["realtime_mpc"], config["xbid"]
        if (mpc["first_interval_priority"], mpc["first_interval_weight"], xbid["planning_horizon_policy"],
                xbid["terminal_soc_policy"], xbid["horizon_minutes"]) != (
                "weighted", 25, "legacy_remainder_of_day", "legacy_horizon_end", 120):
            raise ValueError("Expected the July all-day K25 advisory policy and two-hour trading window")
        if not config["continuous_optimization"]["checkpoint_enabled"] or not xbid["enabled"]:
            raise ValueError("Continuous checkpoints and full XBID input preflight are required")
        seeds = xbid["seeds"]
        if len(seeds) != 3 or len(set(seeds)) != 3:
            raise ValueError("The matched study requires three distinct XBID seeds")
        if str(farm) not in config["pv"]["forecast_replacement"]["models_by_farm"]:
            raise ValueError(f"Missing reviewed PV model for farm {farm}")
        configs[farm] = config
    return configs


def check_coverage(configs, start, end):
    """Check common archive dates and each farm's scored PV quarters before forecast preparation."""
    config = next(iter(configs.values()))
    data = Path(config["_project_root"])
    market = config["gme_oracle_experiment"]
    days = pd.date_range(start, end).date
    zone = market["timezone"]
    quarters = pd.date_range(pd.Timestamp(start, tz=zone), pd.Timestamp(end + timedelta(days=1), tz=zone),
                             freq="15min", inclusive="left").tz_convert("UTC")
    errors = []

    def missing(label, wanted, available):
        gaps = sorted(set(wanted).difference(available))
        if gaps:
            errors.append(f"{label}: missing {len(gaps)} of {len(wanted)}; first {gaps[0]}, last {gaps[-1]}")

    auction_path = data / market["price_database"]
    if auction_path != data / config["settlement"]["database_path"]:
        raise ValueError("Expected common pinned auction and settlement database")
    with duckdb.connect(str(auction_path), read_only=True) as db:
        for provider, dataset, label in ((market["provider"], market["auction_datasets"]["DA"]["dataset"], "DA"),
                                        ("terna", "imbalance_prices", "settlement")):
            times = db.execute("""SELECT DISTINCT product_start FROM current_api_records
                WHERE provider=? AND dataset=? AND zone=? AND unit='EUR/MWh' AND value IS NOT NULL
                AND product_start >= ? AND product_start < ?""",
                [provider, dataset, market["zone"], quarters[0], quarters[-1] + pd.Timedelta(minutes=15)]).df()
            instants = pd.to_datetime(times.product_start, utc=True)
            if label == "DA":
                missing(label, days, instants.dt.tz_convert(zone).dt.date)
            else:
                missing(label, quarters, instants)
    with duckdb.connect(str(data / config["energy_price_forecast"]["chronos_database"]), read_only=True) as db:
        available = db.execute("""SELECT DISTINCT delivery_day FROM forecasts WHERE decision_gate='DA'
            AND target_auction='DA' AND delivery_day BETWEEN ? AND ?""", [start, end]).fetchall()
        missing("Chronos DA", days, (row[0] for row in available))
    with duckdb.connect(str(data / config["xbid"]["database"]), read_only=True) as db:
        available = db.execute("""SELECT DISTINCT file_day FROM source_file_days WHERE kind='electricity'
            AND file_day BETWEEN ? AND ?""", [start, end]).fetchall()
        missing("XBID source days", days, (row[0] for row in available))
    for farm, farm_config in configs.items():
        dataset = data / farm_config["forecast"]["curated_realized"]["dataset_root"]
        curated = pd.read_parquet(dataset / f"farm_{farm}/modeling_views.parquet", columns=["interval_start_utc"])
        missing(f"Farm {farm} curated PV", quarters, pd.to_datetime(curated.interval_start_utc, utc=True))
    if errors:
        raise ValueError("Requested delivery period is incomplete:\n" + "\n".join(errors))
    return [d.isoformat() for d in days]


def source_sha256():
    digest = hashlib.sha256()
    paths = sorted((ROOT / "src").rglob("*.py")) + [Path(__file__), ROOT / "scripts/run_xbid_participation.py",
                                                    ROOT / "scripts/run_chronos_soh_participation.py"]
    for path in paths:
        digest.update(str(path.resolve().relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def verified_source_upgrade(previous, current):
    """Recognize the reviewed launcher-only update for the original four-farm K25 run."""
    approved = json.loads(Path(__file__).with_name("xbid_multifarm_source_upgrade.json").read_text())
    original = hashlib.sha256(json.dumps(previous, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return (original == approved["original_identity_sha256"]
            and previous["code_sha256"] == approved["original_code_sha256"]
            and current["code_sha256"] == approved["updated_code_sha256"]
            and current == dict(previous, code_sha256=current["code_sha256"]))


def pinned_price_sources(config):
    """Bind the two live price databases to their producer receipts, including on resume."""
    data = Path(config["_project_root"])
    paths = (("auction_settlement_sha256", config["gme_oracle_experiment"]["price_database"], "snapshot_sha256"),
             ("chronos_sha256", config["energy_price_forecast"]["chronos_database"], "sha256"))
    pins = {}
    for name, relative, field in paths:
        database = data / relative
        expected = json.loads(database.with_suffix(".manifest.json").read_text())[field]
        if file_sha256(database) != expected:
            raise ValueError(f"Producer checksum mismatch for {database}")
        pins[name] = expected
    return pins


def completed_arm(folder, arm, config, prepared):
    manifest = folder / "runs" / arm / "json/manifest.json"
    if not manifest.is_file():
        return False
    record = json.loads(manifest.read_text())
    if record["status"] != "complete":
        return False
    if (record["config_fingerprint"] != _configuration_fingerprint(config)
            or record["input_fingerprint"] != prepared["input_fingerprint"] or record["days"] != prepared["days"]):
        raise ValueError(f"Completed {folder.name}/{arm} has different inputs, configuration or dates")
    if config["xbid"]["enabled"]:
        market = json.loads((manifest.parent / "xbid_market.json").read_text())
        reference = prepared["xbid_market"]
        if (market["seed"] != config["xbid"]["seed"] or market["fingerprint"] != record["xbid_fingerprint"]
                or any(market[k] != reference[k] for k in ("version", "records_sha256", "first_delivery_day", "last_delivery_day"))):
            raise ValueError(f"Completed {folder.name}/{arm} used different XBID source records, seed or dates")
    return True


def run_arm(folder, arm, config, resume, expected_fingerprint):
    """Keep at most one farm's immutable input cache per process."""
    global _worker_cache, _worker_inputs
    cache = folder / "prepared.pkl"
    if cache != _worker_cache:
        _worker_inputs = None
        with cache.open("rb") as f:
            _worker_inputs = pickle.load(f)
        _worker_cache = cache
    if _worker_inputs["input_fingerprint"] != expected_fingerprint:
        raise ValueError(f"Prepared farm inputs changed for {folder.name}")
    destination = folder / "runs" / arm
    gates = config["gme_oracle_experiment"]["participating_auctions"]
    replay_continuous_strategy(config, _profile_inputs(_worker_inputs, gates), "integrated", destination,
        resume=resume and destination.exists(), config_fingerprint=_configuration_fingerprint(config),
        progress=lambda msg: print(f"[{folder.name}/{arm}] {msg}", flush=True))


@contextmanager
def batch_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def terminated(signum, frame):
            raise KeyboardInterrupt("Study terminated")
        previous = signal.signal(signal.SIGTERM, terminated)
        try:
            yield
        finally:
            signal.signal(signal.SIGTERM, previous)


def study(root, configs, days, workers, run=False, resume=False):
    if workers < 1:
        raise ValueError("Workers must be positive")
    path = root / "manifest.json"
    identity = {"code_sha256": source_sha256(), "price_sources": pinned_price_sources(next(iter(configs.values()))),
                "configurations": {
        str(farm): _configuration_fingerprint(config) for farm, config in configs.items()}}
    previous = json.loads(path.read_text()) if path.is_file() else None
    upgrade = (previous or {}).get("source_upgrade")
    if previous and previous["identity"] != identity:
        if not resume or not verified_source_upgrade(previous["identity"], identity):
            raise ValueError("Study configuration, inputs location or trajectory code changed; choose a fresh output")
        upgrade = {"original_code_sha256": previous["identity"]["code_sha256"], "updated_code_sha256": identity["code_sha256"]}
    if previous and previous["status"] != "preflight_complete" and not resume:
        raise ValueError("Use --resume for an existing study")
    if not previous and any(root.glob("farm_*/runs/*")):
        raise ValueError("Existing trajectory directories without a study manifest; choose a fresh output")
    seeds = next(iter(configs.values()))["xbid"]["seeds"]
    order = ["da_only", "all_auctions"]
    for seed in seeds:
        order.extend((f"da_xbid_{seed}", f"all_auctions_xbid_{seed}"))
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip() if shutil.which("git") else None
    state = dict(status="preparing", identity=identity, workers=workers, farms=list(configs),
                 solver_threads=next(iter(configs.values()))["solver"]["threads"], cases=order, completed=[],
                 start_date=days[0], end_date=days[-1], days=days, git_revision=revision or None,
                 prepared_farms=dict((previous or {}).get("prepared_farms", {})))
    states, all_arms, receipts = {}, {}, {}
    if upgrade:
        state["source_upgrade"] = upgrade
    _atomic_json(path, state)
    pool = None
    try:
        for farm, config in configs.items():
            folder = root / f"farm_{farm}"
            folder.mkdir(exist_ok=True)
            prepared = preflight(folder, config)
            if prepared["days"] != days or prepared["farm"] != farm:
                raise ValueError(f"Farm {farm} preflight differs from the requested inclusive delivery dates")
            pinned = {k:prepared[k] for k in ("input_fingerprint", "xbid_fingerprint", "prepared_sha256")}
            old = (previous or {}).get("prepared_farms", {}).get(str(farm))
            if old is not None and old != pinned:
                raise ValueError(f"Farm {farm} prepared inputs changed")
            if receipts and prepared["xbid_fingerprint"] != next(iter(receipts.values()))["xbid_fingerprint"]:
                raise ValueError("Farms have different XBID source records")
            receipts[farm] = prepared
            state["prepared_farms"][str(farm)] = pinned
            arms = study_arms(config) | study_arms(config, "four-auctions")
            all_arms[farm] = arms
            completed = []
            for name in order:
                _atomic_json(folder / "arm_configs" / (name + ".json"), arms[name])
                if completed_arm(folder, name, arms[name], prepared):
                    completed.append(name)
                    state["completed"].append(f"{folder.name}/{name}")
            states[farm] = dict(farm=farm, status="preflight_complete", days=days, cases=order, completed=completed,
                                identity=pinned, workers=workers, solver_threads=state["solver_threads"])
            _atomic_json(folder / "manifest.json", states[farm])
            _atomic_json(path, state)
        if not run:
            state["status"] = "preflight_complete"
            _atomic_json(path, state)
            return
        state["status"] = "running"
        _atomic_json(path, state)
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=initialize_worker)
        queues = []
        for index, farm in enumerate(configs):
            folder = root / f"farm_{farm}"
            states[farm]["status"] = "running"
            _atomic_json(folder / "manifest.json", states[farm])
            # Start one different strategy family on each of the first four farms.
            shift = index % 4
            priority = order[shift:4] + order[:shift] + order[4:]
            queues.append([(farm, name) for name in priority if name not in states[farm]["completed"]])
        pending = {}
        for wave in zip_longest(*queues):
            for task in wave:
                if task is None:
                    continue
                farm, name = task
                folder = root / f"farm_{farm}"
                future = pool.submit(run_arm, folder, name, all_arms[farm][name], resume, receipts[farm]["input_fingerprint"])
                pending[future] = task
        for future in as_completed(pending):
            farm, name = pending[future]
            future.result()
            folder = root / f"farm_{farm}"
            if not completed_arm(folder, name, all_arms[farm][name], receipts[farm]):
                raise ValueError(f"Incomplete output from {folder.name}/{name}")
            states[farm]["completed"].append(name)
            state["completed"].append(f"{folder.name}/{name}")
            _atomic_json(folder / "manifest.json", states[farm])
            _atomic_json(path, state)
        pool.shutdown()
        pool = None
        if pinned_price_sources(next(iter(configs.values()))) != identity["price_sources"]:
            raise ValueError("Price source snapshots changed during execution")
        from scripts.report_xbid_multiperiod import report
        state["status"] = "reporting"
        _atomic_json(path, state)
        report(root)
        for farm, farm_state in states.items():
            farm_state["status"] = "complete"
            _atomic_json(root / f"farm_{farm}/manifest.json", farm_state)
        state["status"] = "complete"
        _atomic_json(path, state)
    except BaseException as error:
        if pool is not None:
            stop_workers(pool)
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        for farm, farm_state in states.items():
            farm_state["status"] = state["status"]
            _atomic_json(root / f"farm_{farm}/manifest.json", farm_state)
        _atomic_json(path, state)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--farms", "--farm-ids", type=int, nargs="+", default=FARMS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-solve", type=int, default=2)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--preflight", action="store_true", help="Prepare and verify the requested period without solving")
    action.add_argument("--run", action="store_true", help="Prepare inputs, solve the requested period and audit results")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted preparation, trajectory or reporting")
    args = parser.parse_args(argv)
    if args.data_root is None or args.workers < 1 or args.threads_per_solve < 1:
        parser.error("Supply --data-root or DATA_ROOT and positive worker/solver thread counts")
    if args.resume and not (args.run or args.preflight):
        parser.error("--resume requires --run or --preflight")
    settings = load_config(args.config)["continuous_optimization"]
    start = args.start or date.fromisoformat(str(settings["start_date"]))
    end = args.end or date.fromisoformat(str(settings["end_date"]))
    try:
        configs = farm_configs(args.config, args.data_root, args.farms, start, end, args.threads_per_solve)
        days = check_coverage(configs, start, end)
    except (ValueError, FileNotFoundError, duckdb.Error) as error:
        parser.exit(2, f"{error}\n")
    print(f"Verified date coverage: {start} through {end}, {len(days)} days, {len(configs)} farms, "
          f"{len(configs)*8} trajectories; {args.workers} workers, {args.threads_per_solve} solver threads each.", flush=True)
    if not (args.preflight or args.run):
        return
    run_id = settings["run_id"]
    if (str(start), str(end)) != (str(settings["start_date"]), str(settings["end_date"])):
        run_id += f"_{start}_{end}"
    root = (args.output or ROOT / settings["output_root"] / run_id).resolve()
    with batch_lock(root):
        study(root, configs, days, args.workers, args.run, args.resume)


if __name__ == "__main__":
    main()
