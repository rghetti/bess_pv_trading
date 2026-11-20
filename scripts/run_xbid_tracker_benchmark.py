"""Run the new tracker-lot trajectories for comparison against completed July arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess_pv_trading.config import load_config
from bess_pv_trading.simulation.continuous import _atomic_json, _configuration_fingerprint
from scripts.run_chronos_soh_participation import stop_workers
from scripts.run_xbid_multifarm import batch_lock, pinned_price_sources
from scripts.run_xbid_participation import load_worker, preflight, run_arm, study_arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research/xbid_farm910_july_tracker_lots_3h.yaml")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg["_project_root"] = str(args.data_root.resolve())
    if cfg["xbid"].get("adviser_policy") != "tracker_lot_milp":
        parser.error("Expected the tracker_lot_milp adviser")
    study = cfg["continuous_optimization"]
    folder = ROOT / study["output_root"] / study["run_id"]
    with batch_lock(folder):
        receipt = preflight(folder, cfg)
        if not args.run:
            print(f"Verified {len(receipt['days'])} delivery days and {receipt['forecast_cutoffs']} forecast cutoffs.", flush=True)
            return
        arms = {name: arm for mode in ("da", "four-auctions") for name, arm in study_arms(cfg, mode).items()
                if arm["xbid"]["enabled"]}
        path = folder / "manifest.json"
        from hashlib import sha256
        source = sha256()
        for file in sorted((ROOT / "src").rglob("*.py")) + [Path(__file__), ROOT / "scripts/run_xbid_participation.py"]:
            source.update(str(file.relative_to(ROOT)).encode())
            source.update(file.read_bytes())
        identity = {"code": source.hexdigest(), "configuration": _configuration_fingerprint(cfg),
                    "market": receipt["xbid_fingerprint"], "inputs": receipt["input_fingerprint"],
                    "prices": pinned_price_sources(cfg)}
        if path.exists() and (not args.resume or json.loads(path.read_text())["identity"] != identity):
            raise ValueError("Existing benchmark requires --resume with matching source and inputs")
        state = dict(identity=identity, cases=list(arms), completed=[], status="running", workers=args.workers,
                     solver_threads=cfg["solver"]["threads"], git_revision=subprocess.check_output(
                         ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip())
        _atomic_json(path, state)
        for name, arm in arms.items():
            _atomic_json(folder / "arm_configs" / f"{name}.json", arm)
        pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=load_worker, initargs=(folder / "prepared.pkl",))
        try:
            jobs = [pool.submit(run_arm, folder, name, arm, args.resume) for name, arm in arms.items()]
            for done in as_completed(jobs):
                state["completed"].append(done.result())
                _atomic_json(path, state)
            pool.shutdown()
            state["status"] = "complete"
        except BaseException as error:
            stop_workers(pool)
            state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
            raise
        finally:
            _atomic_json(path, state)


if __name__ == "__main__":
    main()
