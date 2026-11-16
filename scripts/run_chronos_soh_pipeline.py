"""Launch the pinned Chronos forecast export and the 40-trajectory SOH study."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bess_pv_trading.config import load_config
import yaml


def run(command, directory, environment):
    """Stop immediately when a preceding study stage fails."""
    print(f"\nStarting: {' '.join(map(str, command))}", flush=True)
    subprocess.run([str(value) for value in command], cwd=directory, env=environment, check=True)


def main():
    """Run the user-approved pipeline from the two checked-out branches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/research/chronos_soh_participation.yaml"))
    parser.add_argument("--data-root", required=True, help="Checkout containing Chronos code and the pinned snapshot")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=17)
    parser.add_argument("--threads-per-solve", type=int, default=2)
    parser.add_argument("--prepare-workers", type=int, default=5)
    parser.add_argument("--report-workers", type=int, default=5)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--wait-seconds", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.threads_per_solve, args.prepare_workers, args.report_workers, args.batch_size) < 1:
        parser.error("All worker counts and batch size must be positive")
    if args.workers > 17 or args.wait_seconds < 0:
        parser.error("Use at most 17 replay workers and a nonnegative wait")
    data = Path(args.data_root).resolve()
    python = Path(sys.executable)
    environment = os.environ.copy()
    # Gurobi reads this path, not the license contents; honor a user's existing setting.
    license_path = Path.home() / "gurobi.lic"
    if not environment.get("GRB_LICENSE_FILE") and license_path.is_file():
        environment["GRB_LICENSE_FILE"] = str(license_path)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = "1"
    config_path = str(Path(args.config).resolve())
    settings = load_config(config_path)
    forecast_config = settings["chronos_soh_study"]["forecast_config"]
    forecast_settings = yaml.safe_load((data / forecast_config).read_text())["direct_ida_gate_study"]
    study = (data / settings["continuous_optimization"]["output_root"]).parent
    inference = data / forecast_settings["output"]
    prices = data / settings["energy_price_forecast"]["chronos_database"]
    replay_market = data / settings["gme_oracle_experiment"]["price_database"]
    # A study-wide lock prevents concurrent exporters from racing on shared files.
    study.mkdir(parents=True, exist_ok=True)
    with (study / "pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is running the Chronos SOH pipeline: {study}") from None
        # Existing daily model checkpoints are validated and resumed by the model workers.
        environment["PYTHONPATH"] = str(data)
        run([python, "-m", "scripts.run_chronos2_direct_ida_gates", "--config",
             forecast_config, "--run",
             "--prepare-workers", args.prepare_workers, "--report-workers", args.report_workers,
             "--batch-size", args.batch_size, "--threads", 1, "--devices", *args.devices], data, environment)
        environment["PYTHONPATH"] = str(ROOT)
        run([python, ROOT / "scripts/export_chronos_gate_database.py", "--forecast-root", inference,
             "--output", prices, "--verify-existing"], ROOT, environment)
        # Snapshot only after inference; wait instead of interrupting the downloader.
        run([python, ROOT / "scripts/pin_replay_market_database.py", "--source", data / settings["chronos_soh_study"]["source_catalog"],
             "--output", replay_market, "--wait-seconds", args.wait_seconds], ROOT, environment)
        command = [python, ROOT / "scripts/run_chronos_soh_participation.py", "--config", config_path, "--data-root", data,
                   "--run-id", args.run_id, "--workers", args.workers,
                   "--threads-per-solve", args.threads_per_solve, "--run"]
        if args.resume:
            command.append("--resume")
        run(command, ROOT, environment)


if __name__ == "__main__":
    main()
