"""Run paired Farm 1 auction-curve and continuous-correction replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from multiprocessing import get_context
import os
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from bess_pv_trading.config import load_config
from bess_pv_trading.simulation.continuous_inputs import prepare_continuous_inputs
from bess_pv_trading.simulation.continuous import _configuration_fingerprint, replay_continuous_strategy
from bess_pv_trading.simulation.chronos_price_database import file_sha256
from run_chronos_soh_participation import audit_case


def run_arm(task):
    config, output, policy, seed, aware = task
    config["auction_steps"].update(policy=policy, continuation=aware)
    partial = {"da_only": ["DA"], "da_ida1": ["DA", "IDA1"]}
    if policy in partial:
        config["auction_steps"].update(policy="stepped", stepped_auctions=partial[policy])
    config["xbid"].update(enabled=seed is not None, seed=seed or 43)
    label = f"{policy}_" + ("off" if seed is None else f"xbid{seed}") + ("_aware" if aware else "")
    destination = output / label
    with (output / "inputs.pkl").open("rb") as stream:
        prepared = pickle.load(stream)
    from bess_pv_trading.simulation.xbid_market import XbidMarket
    if seed is not None:
        prepared["xbid_market"] = XbidMarket.from_database(Path(config["_project_root"]) / config["xbid"]["database"],
            prepared["days"][0], prepared["days"][-1], seed)
    with (output / "curves.pkl").open("rb") as stream:
        laws, profile = pickle.load(stream)
    if aware and not any(prob > 0 and cap > 0 for prob, cap, _ in profile.values()):
        raise ValueError("Prepared XBID continuation profile has no eligible depth")
    for day, law in laws.items():
        prepared["days_data"][day]["step_laws"] = law
    prepared["correction_profile"] = profile
    manifest = destination / "json/manifest.json"
    identity = {"config_fingerprint": _configuration_fingerprint(config), "input_fingerprint": prepared["input_fingerprint"]}
    if seed is not None:
        identity["xbid_fingerprint"] = prepared["xbid_market"].fingerprint
    existing = json.loads(manifest.read_text()) if manifest.exists() else {}
    if existing.get("status") == "complete":
        if any(existing.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Completed {label} has incompatible inputs")
    else:
        replay_continuous_strategy(config, prepared, "integrated", destination, resume=destination.exists(),
            progress=lambda status: print(label, status, flush=True))
    audit = audit_case(destination, config)
    (destination / "audit.json").write_text(json.dumps(audit, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research/price_steps_xbid_january.yaml")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-prepared", action="store_true")
    parser.add_argument("--point-only", action="store_true", help="Replay the original point-forecast auction policy on prepared inputs")
    parser.add_argument("--partial-only", action="store_true", help="Compare earlier DA and DA+IDA1 policies with XBID off and the first matched seed")
    parser.add_argument("--arms", nargs="+", help="Run or resume specific named arms")
    args = parser.parse_args()
    config = load_config(args.config)
    config["_project_root"] = str(args.data_root.resolve())
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    if not args.run_prepared:
        if (output / "inputs.pkl").exists():
            raise ValueError("Prepared inputs already exist. Use --run-prepared or choose a fresh output directory")
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        prepared = prepare_continuous_inputs(config, progress=print)
        with (output / "inputs.pkl.tmp").open("wb") as stream:
            pickle.dump(prepared, stream, protocol=pickle.HIGHEST_PROTOCOL)
        (output / "inputs.pkl.tmp").replace(output / "inputs.pkl")
        (output / "inputs_config.json").write_text(json.dumps(config, sort_keys=True))
    if json.loads((output / "inputs_config.json").read_text()) != config:
        raise ValueError("Prepared benchmark configuration differs")
    if not args.run_prepared or not (output / "curves.pkl").exists():
        from bess_pv_trading.simulation.auction_step_policy import prepare_curves, fit_corrections
        with (output / "inputs.pkl").open("rb") as stream:
            prepared = pickle.load(stream)
        fits = prepare_curves(config, prepared)
        profile = fit_corrections(config)
        laws = {day: daily["step_laws"] for day, daily in prepared["days_data"].items()}
        (output / "calibration.json").write_text(json.dumps(fits, indent=2))
        (output / "correction_profile.json").write_text(json.dumps(
            [{"hour": h, "minute": m, "side": side, "probability": prob, "capacity_mwh": cap, "price": price}
             for (h, m, side), (prob, cap, price) in profile.items()], indent=2))
        with (output / "curves.tmp").open("wb") as stream:
            pickle.dump((laws, profile), stream)
        (output / "curves.tmp").replace(output / "curves.pkl")
    receipt = output / "study_input_hashes.json"
    hashes = {name: file_sha256(output / name) for name in
              ("inputs.pkl", "curves.pkl", "inputs_config.json", "calibration.json", "correction_profile.json")}
    if receipt.exists() and hashes != json.loads(receipt.read_text()):
        raise ValueError("Prepared auction or liquidity inputs differ from the benchmark receipt")
    if not receipt.exists():
        receipt.write_text(json.dumps(hashes, indent=2) + "\n")
    if args.prepare_only:
        return

    seeds = config["xbid"]["seeds"]
    tasks = []
    for policy, aware in (("fixed", False), ("stepped", False), ("stepped", True),
                          ("point", False), ("da_only", False), ("da_ida1", False)):
        if args.point_only and policy != "point":
            continue
        if args.partial_only and policy not in {"da_only", "da_ida1"}:
            continue
        matched_seeds = seeds[:1] if policy in {"da_only", "da_ida1"} else seeds
        for seed in ([] if aware else [None]) + matched_seeds:
            label = f"{policy}_" + ("off" if seed is None else f"xbid{seed}") + ("_aware" if aware else "")
            if not args.arms or label in args.arms:
                tasks.append((deepcopy(config), output, policy, seed, aware))
    if args.arms and len(tasks) != len(set(args.arms)):
        raise ValueError("Unrecognized or excluded benchmark arm")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(run_arm, tasks))


if __name__ == "__main__":
    main()
