"""Replay the Farm 910 imbalance benchmarks before fitted price-path calibration is available."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
import json
from multiprocessing import get_context
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from run_da_ida1_xbid_2026 import (ROOT, batch_lock, check_coverage, file_sha256,
                                  initialize_worker, progress, read_config)
from run_xbid_imbalance_dp_pilot import WEIGHTS, run_policy, set_terminal_penalty
from bess_pv_trading.simulation.auction_step_policy import _price_bounds
from bess_pv_trading.simulation.continuous import _atomic_json, _configuration_fingerprint
from bess_pv_trading.simulation.continuous_inputs import _fingerprint, prepare_continuous_inputs
from bess_pv_trading.simulation.da_contingent_inputs import DAPriceCalibration, build_da_price_paths

FIRST = date(2025, 10, 1)
LAST = date(2025, 12, 31)


def prepare_with_prior(config, output):
    """Keep the own-gate Chronos marginals and use an ex-ante temporal correlation prior."""
    receipt_path, cache = output / "preflight.json", output / "prepared.pkl"
    fingerprint = _configuration_fingerprint(config)
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["config_fingerprint"] != fingerprint or receipt["cache_sha256"] != file_sha256(cache):
            raise ValueError("Saved Q4 preparation belongs to different inputs")
        return receipt
    provenance = {"method": "fixed_exponential_correlation_prior", "half_life_hours": 1.,
                  "through_delivery_day": str(LAST), "beta_per_elapsed_hour": float(np.log(2.)),
                  "latest_assumed_label_publication_utc": "1970-01-01T00:00:00Z"}
    prior = DAPriceCalibration(provenance["beta_per_elapsed_hour"], provenance)
    with (output / "prepare.log").open("a", buffering=1) as log:
        prepared = prepare_continuous_inputs(config, progress=progress("farm_910/prepare", log))
        settings = config["auction_steps"]
        auctions = set(settings["scenario_auctions"])
        for day, daily in prepared["days_data"].items():
            laws = daily["step_laws"] = {}
            for gate in daily["schedule"]:
                if gate.auction not in auctions:
                    continue
                starts = pd.DatetimeIndex(daily["grid"].starts)[list(gate.eligible_intervals)]
                floor, cap = _price_bounds(settings, gate.auction, day)
                laws[gate.auction] = build_da_price_paths(prepared["energy_price_provider"], gate.submission_at, starts,
                    prior, auction=gate.auction, pairs=settings["pairs"], floor=floor, cap=cap,
                    seed=settings["seed"] + pd.Timestamp(day).toordinal())
        calibration = {"precalibration_prior": provenance}
        prepared["provenance"]["auction_price_calibration"] = calibration
        prepared["input_fingerprint"] = _fingerprint({"base": prepared["input_fingerprint"],
            "calibration": calibration, "curves": {day: {name: (law.steps_eur_per_mwh, law.probabilities, law.prices_eur_per_mwh)
                      for name, law in daily["step_laws"].items()}
                      for day, daily in prepared["days_data"].items()}})
        temporary = cache.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            pickle.dump(prepared, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(cache)
    receipt = {"config_fingerprint": fingerprint, "cache_sha256": file_sha256(cache),
               "input_fingerprint": prepared["input_fingerprint"], "days": list(prepared["days"]),
               "intervals": len(prepared["full_grid"].starts), "calibration": calibration,
               "price_checks": prepared["provenance"]["energy_price_prediction_checks"],
               "skipped_auctions": {day: [item["auction"] for item in daily["skipped"]]
                                    for day, daily in prepared["days_data"].items() if daily["skipped"]}}
    _atomic_json(receipt_path, receipt)
    print(f"Q4 preflight passed with {receipt['intervals']} delivery intervals", flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--terminal-penalty-eur-per-mwh", type=float)
    args = parser.parse_args()
    output = args.output.resolve()
    config = read_config(ROOT / "configs/research/da_ida1_xbid_2026.yaml", args.data_root.resolve(),
                         910, str(FIRST), str(LAST), 2)
    terminal_penalty = set_terminal_penalty(config, args.terminal_penalty_eur_per_mwh)
    config["imbalance_dp_pilot"] = {
        "source_sha256": file_sha256(Path(__file__).with_name("run_xbid_imbalance_dp_pilot.py")),
        "market_source_sha256": file_sha256(Path(__file__).with_name("run_xbid_quantile_backstop.py")),
        "precalibration_source_sha256": file_sha256(Path(__file__)),
        "lookback_minutes": 15,
    }
    with batch_lock(output):
        days = check_coverage({910: config}, FIRST, LAST)
        receipt = prepare_with_prior(config, output)
        if days != receipt["days"]:
            raise ValueError("Q4 preflight and checked delivery periods disagree")
        plan = {"farm": 910, "days": days, "weights": WEIGHTS, "workers": 4, "liquidity_lookback_minutes": 15,
                "terminal_inventory_penalty_eur_per_mwh": terminal_penalty,
                "commercial_horizon_minutes": config["xbid"]["horizon_minutes"], "status": "running"}
        _atomic_json(output / "study.json", plan)
        summaries, daily = [], []
        with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn"), initializer=initialize_worker) as pool:
            for job in as_completed([pool.submit(run_policy, policy, config, output, receipt) for policy in WEIGHTS]):
                summary, rows = job.result()
                summaries.append(summary)
                daily.append(rows[["net_profit_eur", "absolute_imbalance_mwh", "curtailment_mwh",
                                   "pv_realized_energy_mwh"]].assign(policy=summary["policy"]).reset_index())
        pd.DataFrame(summaries).sort_values("policy").to_csv(output / "audited_totals.csv", index=False)
        pd.concat(daily).sort_values(["delivery_day", "policy"]).to_csv(output / "audited_daily.csv", index=False)
        _atomic_json(output / "study.json", {**plan, "status": "complete"})


if __name__ == "__main__":
    main()
