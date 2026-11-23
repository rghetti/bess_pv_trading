"""Replay one archived Farm 910 quarter with a forecast imbalance cap on Profit DP."""

import argparse
import json
from pathlib import Path

from run_da_ida1_xbid_2026 import batch_lock, file_sha256
from run_xbid_imbalance_dp_pilot import run_policy
from bess_pv_trading.parallel import configure_worker_threads
from bess_pv_trading.simulation.continuous import _atomic_json, _configuration_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reduction-fraction", type=float, required=True)
    parser.add_argument("--xbid-surcharge-eur-per-mwh", type=float, required=True)
    args = parser.parse_args()
    if not 0 < args.reduction_fraction < 1 or not 0 <= args.xbid_surcharge_eur_per_mwh < float("inf"):
        parser.error("Require a reduction fraction between zero and one and a finite nonnegative surcharge")

    reference, output = args.reference.resolve(), args.output.resolve()
    if reference == output or reference in output.parents:
        parser.error("Write the new trajectory outside the reference campaign")
    prior_arm = reference / "farm_910/runs/profit_dp"
    prior_study = json.loads((reference / "study.json").read_text())
    prior_manifest = json.loads((prior_arm / "json/manifest.json").read_text())
    receipt = json.loads((reference / "preflight.json").read_text())
    config = json.loads((prior_arm / "json/study_config.json").read_text())
    cache = reference / "prepared.pkl"
    # Pin the archived trajectory and the exact prepared forecasts and auction scenarios.
    if (prior_study["status"] != "complete" or prior_study["farm"] != 910
            or prior_manifest["status"] != "complete" or prior_study["days"] != receipt["days"]
            or prior_manifest["days"] != receipt["days"]
            or prior_manifest["config_fingerprint"] != _configuration_fingerprint(config)
            or prior_manifest["input_fingerprint"] != receipt["input_fingerprint"]
            or receipt["cache_sha256"] != file_sha256(cache)):
        raise ValueError(f"Reference configuration or prepared inputs disagree with their audit in {reference}")

    config["imbalance_dp_pilot"].update({
        "required_reduction_fraction": args.reduction_fraction,
        "xbid_surcharge_eur_per_mwh": args.xbid_surcharge_eur_per_mwh,
        "source_sha256": file_sha256(Path(__file__).with_name("run_xbid_imbalance_dp_pilot.py")),
    })
    plan = {"farm": 910, "days": receipt["days"], "workers": 1, "solver_threads": config["solver"]["threads"],
        "reference": str(reference), "input_fingerprint": receipt["input_fingerprint"],
        "config_fingerprint": _configuration_fingerprint(config),
        "required_reduction_fraction": args.reduction_fraction,
        "xbid_surcharge_eur_per_mwh": args.xbid_surcharge_eur_per_mwh,
        "liquidity_lookback_minutes": prior_study["liquidity_lookback_minutes"],
        "commercial_horizon_minutes": prior_study["commercial_horizon_minutes"],
        "terminal_inventory_penalty_eur_per_mwh": prior_study["terminal_inventory_penalty_eur_per_mwh"]}
    with batch_lock(output):
        manifest = output / "study.json"
        if manifest.exists():
            original = json.loads(manifest.read_text())
            if {key: original.get(key) for key in plan} != plan:
                raise ValueError(f"Output already belongs to a different study in {output}")
        _atomic_json(manifest, {**plan, "status": "running"})
        print(f"Replay {receipt['days'][0]} through {receipt['days'][-1]} from audited inputs", flush=True)
        try:
            configure_worker_threads(1, False)
            summary, daily = run_policy("profit_dp", config, output, receipt, prepared_path=cache, echo_progress=True)
            _atomic_json(output / "audited_totals.json", summary)
            daily.to_csv(output / "audited_daily.csv")
        except BaseException:
            _atomic_json(manifest, {**plan, "status": "interrupted"})
            raise
        _atomic_json(manifest, {**plan, "status": "complete"})


if __name__ == "__main__":
    main()
