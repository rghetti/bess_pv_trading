"""Preflight and replay the continuous annual XBID comparison."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from datetime import date
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import pickle

from run_da_ida1_xbid_2026 import (
    ROOT, batch_lock, check_coverage, file_sha256, initialize_worker, pinned_price_sources,
    read_config, source_sha256,
)
from run_xbid_imbalance_dp_pilot import run_policy

import numpy as np
import pandas as pd

from bess_pv_trading.simulation.auction_step_policy import prepare_curves
from bess_pv_trading.simulation.continuous import _atomic_json, _configuration_fingerprint
from bess_pv_trading.simulation.continuous_inputs import _fingerprint, prepare_continuous_inputs

START, END = date(2025, 10, 1), date(2026, 9, 30)
FARMS = (910, 345)
GATES = ["DA", "IDA1", "IDA2", "IDA3"]
ARMS = {
    "quantity_intrinsic_10": ("profit_dp", False, .10, False, GATES),
    "stepped_intrinsic_30": ("profit_dp", True, .30, False, GATES),
    "da_only_xbid_greedy": ("k25", False, None, False, ["DA"]),
    "four_auctions_xbid_greedy": ("k25", False, None, False, GATES),
    "stepped_intrinsic_30_rest_of_day": ("profit_dp", True, .30, True, GATES),
    "stepped_xbid_k25": ("k25", True, None, False, GATES),
    "four_auctions_grid_tracking": ("auction_only", False, None, False, GATES),
}
OVERLAY = Path("outputs/italy_nord_gate_forecasts/predictions.parquet")
# The preceding launcher prepared identical base and enhanced caches for the five-arm matrix.
FIVE_ARM_PREFLIGHT_SCRIPTS = (
    "bde80db83962b450e5b170642c1bb2514ad61c9203f68030a996d173ef39a1b9",
    "374cfc80cff2db4aa1fedfadf9be0c16ff0bd00d3bf5dd139b98d2edc6f3ba1a",
)
SIX_ARM_PREFLIGHT_SCRIPTS = (
    "da61a1e2f6dd5ae871110ba5606dc72fe80c128c50d4e0aa6cabdb9a3136c63f",
    "5e522f32410f18729a6717b0c740caf788dd84a3fa0351098bda52eb045e6df9",
)
FARM_SELECTION_PREFLIGHT_SCRIPTS = (
    "ad0570c87c140458c674710b4945845bd2108eb9c3fcf16b4e5e4612a0194dc7",
    "5e522f32410f18729a6717b0c740caf788dd84a3fa0351098bda52eb045e6df9",
)


def study_config(data, farm):
    """Apply the benchmark economics before preparing plant data."""
    config = read_config(ROOT / "configs/research/da_ida1_xbid_2026.yaml", data, farm,
                         str(START), str(END), 2)
    degradation = config["degradation"]
    degradation["assumptions"] = ("Stationary-storage pack replacement proxy, 6000 reference "
        "cycles at full depth to 80% residual capacity. Wear applies to AC throughput.")
    degradation["replacement_economics"]["pack_price_usd_per_kwh"] = 70.
    degradation["throughput_lifetime"].update(
        cycle_life=6000, reference_depth_of_discharge=1.,
        source="https://www.lvwo-energy.com/Content/upload/PDF/2020543126/Container-energy-storage-system.pdf",
        scope="illustrative_280Ah_LFP_cell_reference_applied_to_generic_pack_price")
    config["imbalance_dp_pilot"] = {"lookback_minutes": 15, "xbid_surcharge_eur_per_mwh": .10}
    return config


def overlay_da(provider, path, checksum):
    """Replace whole DA-issued curves and record the original forecast on gaps."""
    columns = [f"q{level}" for level in range(10, 100, 10)]
    if tuple(int(name[1:]) / 100 for name in columns) != provider.levels:
        raise ValueError("Enhanced and original forecasts use different quantile grids")
    frame = pd.read_parquet(path, filters=[("gate", "==", "DA")],
        columns=["auction", "day", "product_start", "decision_at", "forecast_source", *columns])
    groups = frame.groupby(["day", "auction"], sort=False)
    evidence = []
    for key, original in provider.curves.items():
        day, target, cutoff = key
        if original.gate != "DA" or not START <= day <= END:
            continue
        group = groups.get_group((str(day), target)) if (str(day), target) in groups.groups else None
        if group is not None:
            group = group.set_index("product_start")
            if not group.index.is_unique:
                raise ValueError(f"Duplicate enhanced DA product for {day}/{target}")
            issue = pd.Timestamp(group.decision_at.unique().item())
            source = group.forecast_source.unique().item()
            starts = original.starts.as_unit("ns")
            matches = (len(group) == len(starts) and starts.isin(group.index.as_unit("ns")).all()
                       and issue <= cutoff)
            if matches:
                values = group.reindex(starts)[columns].to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite enhanced DA quantiles for {day}/{target}")
                values.setflags(write=False)
                provider.curves[key] = replace(original, quantiles=values, issued_at=issue, source=source,
                    request_sha256=_fingerprint([checksum, str(day), target, issue.isoformat()]),
                    run_identity=checksum)
                evidence.append(dict(day=str(day), gate="DA", target=target, issue=issue.isoformat(),
                                     cutoff=cutoff.isoformat(), source=source))
                continue
        if target == "DA":
            raise ValueError(f"Missing complete cutoff-eligible enhanced DA curve on {day}")
        evidence.append(dict(day=str(day), gate="DA", target=target, issue=original.decision.isoformat(),
                             cutoff=cutoff.isoformat(), source="original_annual_archive"))
    provider.provenance = {**provider.provenance, "da_overlay_sha256": checksum,
        "swiss_price_availability": "scheduled_publication", "da_overlay_curves": evidence}
    return evidence


def save_prepared(path, prepared):
    """Publish a complete immutable replay cache."""
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(prepared, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)
    return {"path": str(path), "sha256": file_sha256(path), "input_fingerprint": prepared["input_fingerprint"]}


def prepare_farm(data, output, farm, pins, code):
    """Prepare one chronological year and a separate enhanced-input variant."""
    directory = output / f"farm_{farm}"
    directory.mkdir(parents=True, exist_ok=True)
    config = study_config(data, farm)
    identity = {"config": _configuration_fingerprint(config), "sources": pins, "code": code}
    receipt_path = directory / "preflight.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["identity"] != identity or any(
                file_sha256(Path(item["path"])) != item["sha256"] for item in receipt["caches"].values()):
            raise ValueError(f"Prepared input identity changed for farm {farm}")
        return receipt

    def progress(message):
        if not message.startswith("Forecast preflight ") or int(message.split()[2].split("/")[0]) % 500 == 0:
            print(f"Farm {farm} preflight | {message}", flush=True)

    prepared = prepare_continuous_inputs(config, progress=progress)
    if len(prepared["full_grid"].starts) != 35040 or len(prepared["days"]) != 365:
        raise ValueError(f"Farm {farm} does not have a complete annual delivery grid")
    base = save_prepared(directory / "prepared.pkl", prepared)
    provider = prepared["energy_price_provider"]
    evidence = overlay_da(provider, data / OVERLAY, pins["enhanced_da_sha256"])
    if sum(row["target"] == "DA" for row in evidence) != 365:
        raise ValueError("The enhanced DA archive must cover every replay day")
    calibration = prepare_curves(config, prepared, prior_before=date(2026, 1, 1))
    prepared["provenance"]["energy_price_forecasts"] = provider.provenance
    prepared["provenance"]["auction_price_calibration"] = calibration
    prepared["input_fingerprint"] = _fingerprint({"baseline": base["input_fingerprint"],
        "overlay": evidence, "calibration": calibration})
    enhanced = save_prepared(directory / "prepared_stepped.pkl", prepared)
    pd.DataFrame(evidence).to_csv(directory / "da_forecast_sources.csv", index=False)
    receipt = {"identity": identity, "days": list(prepared["days"]),
        "skipped_auctions": {day: [item["auction"] for item in daily["skipped"]]
                             for day, daily in prepared["days_data"].items() if daily["skipped"]},
        "caches": {"base": base, "enhanced": enhanced}}
    _atomic_json(receipt_path, receipt)
    print(f"Farm {farm} annual preflight passed", flush=True)
    return receipt


def run_arm(data, output, farm, name, receipt, code):
    """Run and independently audit one annual policy."""
    policy, stepped, cap, rest_of_day, gates = ARMS[name]
    config = study_config(data, farm)
    config["gme_oracle_experiment"]["participating_auctions"] = gates
    config["auction_steps"]["policy"] = "stepped" if stepped else "point"
    config["xbid"]["remainder_of_delivery_day"] = rest_of_day
    config["realtime_mpc"]["terminal_inventory_penalty_eur_per_mwh"] = 50. if cap is None else 150.
    settings = config["imbalance_dp_pilot"]
    settings["annual_code_sha256"] = code
    if cap is not None:
        settings["required_reduction_fraction"] = cap
    cache = receipt["caches"]["enhanced" if stepped and cap is not None else "base"]
    prepared = None
    input_fingerprint = cache["input_fingerprint"]
    if stepped and cap is None:
        # Construct price paths from the original annual forecasts for stepped K25.
        with Path(cache["path"]).open("rb") as stream:
            prepared = pickle.load(stream)
        if prepared["input_fingerprint"] != input_fingerprint:
            raise ValueError("Stepped K25 requires the preflighted original inputs")
        calibration = prepare_curves(config, prepared, prior_before=date(2026, 1, 1))
        prepared["provenance"]["auction_price_calibration"] = calibration
        input_fingerprint = _fingerprint({"baseline": input_fingerprint, "calibration": calibration})
        prepared["input_fingerprint"] = input_fingerprint
    totals, daily = run_policy(policy, config, output, {**receipt, "input_fingerprint": input_fingerprint},
        prepared_path=Path(cache["path"]), prepared=prepared, echo_progress=True, label=name)
    directory = output / f"farm_{farm}" / "runs" / name
    trades = pd.read_csv(directory / "csv/accepted_trades.csv", usecols=["auction"])
    allowed = set(gates) if policy == "auction_only" else set(gates) | {"XBID"}
    if not set(trades.auction).issubset(allowed):
        raise ValueError(f"Unexpected auction for {name}")
    capacity = config["battery"]["capacity_mwh"]
    ratings = config["farms"][str(farm)]
    totals.update(farm=farm, delivery_days=len(daily), reduction_requirement=cap,
        net_eur_per_mw_ac_pv_year=totals["net_eur_after_xbid_surcharge"] / (ratings["ac_capacity_kw"] / 1000),
        equivalent_full_cycles=daily.throughput_mwh.sum() / (2 * capacity),
        cap_met_pct=(100 * totals["cutoffs_meeting_positive_imbalance_cap"] / totals["cutoffs_with_forecast_imbalance"]
                    if totals.get("cutoffs_with_forecast_imbalance") else None))
    _atomic_json(directory / "audited_totals.json", totals)
    return totals


def report(output, rows):
    """Publish financial and physical deltas against each farm's greedy baselines."""
    frame = pd.DataFrame(rows)
    for name in ("da_only_xbid_greedy", "four_auctions_xbid_greedy", "stepped_xbid_k25",
                 "four_auctions_grid_tracking"):
        baseline = frame[frame.policy.eq(name)].set_index("farm")
        for measure in ("net_eur_after_xbid_surcharge", "net_eur_per_mw_ac_pv_year",
                        "imbalance_pct_pv", "curtailment_pct_pv", "wear_eur"):
            frame[f"{measure}_delta_vs_{name}"] = frame[measure] - frame.farm.map(baseline[measure])
    frame.to_csv(output / "audited_comparison.csv", index=False, float_format="%.8f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("preflight", "run"), required=True)
    parser.add_argument("--farms", type=int, choices=(*FARMS, 1), nargs="+", default=FARMS)
    args = parser.parse_args()
    farms = list(args.farms)
    if len(set(farms)) != len(farms):
        parser.error("Each farm must appear only once")
    data, output = args.data_root.resolve(), args.output.resolve()
    configs = {farm: study_config(data, farm) for farm in farms}
    pins = pinned_price_sources(configs[farms[0]])
    pins["xbid_sha256"] = file_sha256(data / configs[farms[0]]["xbid"]["database"])
    pins["enhanced_da_sha256"] = file_sha256(data / OVERLAY)
    expected = json.loads((data / OVERLAY.with_name("manifest.json")).read_text())["predictions_sha256"]
    if pins["enhanced_da_sha256"] != expected:
        raise ValueError("Enhanced forecast archive checksum differs from its export manifest")
    shared_code = source_sha256()
    code = _fingerprint([shared_code, file_sha256(Path(__file__)),
                         file_sha256(Path(__file__).with_name("run_xbid_imbalance_dp_pilot.py"))])
    compatible_preflights = {code, *(_fingerprint([shared_code, *scripts]) for scripts in (
        FIVE_ARM_PREFLIGHT_SCRIPTS, SIX_ARM_PREFLIGHT_SCRIPTS, FARM_SELECTION_PREFLIGHT_SCRIPTS))}
    with batch_lock(output):
        check_coverage(configs, START, END)
        if args.mode == "preflight":
            with ProcessPoolExecutor(max_workers=min(2, len(farms)), mp_context=get_context("spawn"),
                                     initializer=initialize_worker) as pool:
                pending = [pool.submit(prepare_farm, data, output, farm, pins, code) for farm in farms]
                for job in pending:
                    job.result()
            _atomic_json(output / "preflight.json", {"status": "complete", "source_pins": pins,
                                                    "code_sha256": code, "farms": farms})
            return
        ready = json.loads((output / "preflight.json").read_text())
        preflight_code = ready.get("code_sha256")
        if (preflight_code not in compatible_preflights
                or ready != {"status": "complete", "source_pins": pins,
                             "code_sha256": preflight_code, "farms": farms}):
            raise ValueError("Run requires matching completed preflight for the selected farms")
        all_rows = []
        for farm in farms:
            receipt = prepare_farm(data, output, farm, pins, preflight_code)
            manifest = output / f"farm_{farm}" / "study.json"
            _atomic_json(manifest, {"status": "running", "workers": len(ARMS), "arms": list(ARMS)})
            print(f"Farm {farm} | starting {len(ARMS)} annual strategies in parallel", flush=True)
            with ProcessPoolExecutor(max_workers=len(ARMS), mp_context=get_context("spawn"), initializer=initialize_worker) as pool:
                jobs = [pool.submit(run_arm, data, output, farm, name, receipt, code) for name in ARMS]
                rows = [job.result() for job in jobs]
            report(output / f"farm_{farm}", rows)
            all_rows.extend(rows)
            _atomic_json(manifest, {"status": "complete", "arms": list(ARMS)})
        report(output, all_rows)
        _atomic_json(output / "study.json", {"status": "complete", "farms": farms})


if __name__ == "__main__":
    main()
