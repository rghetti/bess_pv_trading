"""Extend the stepped study using its verified inputs and completed controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from multiprocessing import get_context
from pathlib import Path
from time import sleep

from run_da_ida1_xbid_2026 import (
    FARMS, POLICIES, ROOT, _atomic_json, _configuration_fingerprint, batch_lock,
    file_sha256, initialize_worker, pinned_price_sources, read_config, run_arm,
    source_sha256, stop_workers,
)
import pandas as pd

from report_da_ida1_xbid_2026 import _comparisons, _read_audited_daily

ADVISERS = (*POLICIES, "k25_full_day")
NEW_POLICIES = ("k25_full_day", *(f"quantity_{name}" for name in ADVISERS))
PAIRS = tuple((policy, f"quantity_{policy}") for policy in ADVISERS) + (
    ("k25_full_day", "k25"), ("quantity_k25_full_day", "quantity_k25"),
    *((f"quantity_{policy}", "quantity_auction_only") for policy in ADVISERS[1:]),
)


def load_json(path):
    return json.loads(path.read_text())


def wait_for_base_audit(base, expected_spec):
    """Wait for publication without keeping any extension solver workers alive."""
    while True:
        with (base / "run.lock").open("rb") as lock:
            current = load_json(base / "study.json")
            if any(current[key] != value for key, value in expected_spec.items()):
                raise ValueError("The stepped study specification changed")
            if current["status"] == "complete":
                return
            if current["status"] == "failed":
                raise ValueError(f"Stepped study audit failed. See {base / 'study.json'}")
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                if load_json(base / "study.json")["status"] == "complete":
                    return
                raise ValueError(f"Stepped study stopped before audit. See {base / 'replay.log'}")
        sleep(20)


def write_comparison(output, base, plan, results):
    days = pd.date_range(plan["first_day"], plan["last_day"]).strftime("%Y-%m-%d")
    old = pd.read_csv(base / "audited_totals.csv").to_dict("records")
    observed = {(row["farm"], row["policy"]) for row in old}
    if observed != {(farm, policy) for farm in FARMS for policy in POLICIES} or len(old) != len(observed):
        raise ValueError("Expected all sixteen audited stepped controls")
    daily = {(row["farm"], row["policy"]): _read_audited_daily(root, row["farm"], row["policy"], days, row)
             for root, rows in ((base, old), (output, results)) for row in rows}
    totals, monthly = _comparisons(daily, PAIRS, "matched")
    pd.DataFrame(totals).to_csv(output / "paired_totals.csv", index=False)
    pd.DataFrame(monthly).to_csv(output / "paired_monthly.csv", index=False)
    pd.DataFrame(old + results).to_csv(output / "matched_arm_totals.csv", index=False)
    lines = ["# Matched quantity and stepped auction results", "",
             f"{days[0]} through {days[-1]} across {len(days)} delivery days per farm.",
             "", "| Farm | Policy | Reference | Net EUR change | Absolute imbalance MWh change | Curtailed MWh change |",
             "|---:|---|---|---:|---:|---:|"]
    for row in totals:
        lines.append(f"| {row['farm']} | {row['policy']} | {row['reference']} | {row['delta_net_profit_eur']:+,.2f} | "
                     f"{row['delta_absolute_imbalance_mwh']:+,.3f} | {row['delta_curtailment_mwh']:+,.3f} |")
    lines += ["", "[Mathematical formulation and archived comparison](../../docs/xbid_quantity_formulations.md) · "
              "[Paired month-by-month results](paired_monthly.csv) · [Audited arm totals](matched_arm_totals.csv)", ""]
    temporary = output / "review.tmp"
    temporary.write_text("\n".join(lines))
    temporary.replace(output / "review.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--policies", nargs="+", choices=NEW_POLICIES, default=NEW_POLICIES)
    args = parser.parse_args()
    base, output = args.base.resolve(), args.output.resolve()
    if output == base or args.workers < 1 or len(set(args.policies)) != len(args.policies):
        parser.error("Use a separate output directory, positive worker count and distinct policies")
    base_plan = load_json(base / "study.json")
    if base_plan["status"] not in {"running", "complete"}:
        raise ValueError("The stepped study needs completed input preflights")
    farms, threads = base_plan["farms"], base_plan["threads_per_solve"]
    base_spec = {key: base_plan[key] for key in
                 ("first_day", "last_day", "delivery_days", "farms", "policies", "threads_per_solve")}
    expected_days = pd.date_range(base_plan["first_day"], base_plan["last_day"]).strftime("%Y-%m-%d").tolist()
    configs = {farm: read_config(ROOT / "configs/research/da_ida1_xbid_2026.yaml", args.data_root.resolve(), farm,
        base_plan["first_day"], base_plan["last_day"], threads) for farm in farms}

    with batch_lock(output):
        config = configs[farms[0]]
        sources = {**pinned_price_sources(config),
            "xbid_sha256": file_sha256(args.data_root / config["xbid"]["database"])}
        if sources != load_json(base / "sources.json"):
            raise ValueError("Pinned market inputs changed since the stepped study")
        receipts = {}
        for farm, farm_config in configs.items():
            folder = base / f"farm_{farm}"
            receipt = load_json(folder / "preflight.json")
            if (receipt["config_fingerprint"] != _configuration_fingerprint(farm_config)
                    or receipt["days"] != expected_days
                    or receipt["cache_sha256"] != file_sha256(folder / "prepared.pkl")):
                raise ValueError(f"Prepared inputs differ for farm {farm}")
            receipts[farm] = receipt
        pins = {"base": str(base), "base_study": base_spec, "sources": sources,
                "prepared_cache_sha256": {str(farm): receipt["cache_sha256"] for farm, receipt in receipts.items()},
                "source_sha256": source_sha256(), "launcher_sha256": file_sha256(Path(__file__)),
                "arm_runner_sha256": file_sha256(Path(__file__).with_name("run_da_ida1_xbid_2026.py")),
                "reporter_sha256": file_sha256(Path(__file__).with_name("report_da_ida1_xbid_2026.py"))}
        path = output / "identity.json"
        if path.exists() and load_json(path) != pins:
            raise ValueError("Extension source, base or market inputs changed")
        _atomic_json(path, pins)
        plan = {**base_plan, "policies": list(args.policies), "workers": args.workers,
                "trajectories": len(farms) * len(args.policies), "status": "running", "completed": 0, "errors": {}}
        _atomic_json(output / "study.json", plan)
        pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                   initializer=initialize_worker)
        results, errors = [], {}
        try:
            jobs = {pool.submit(run_arm, farm, policy, configs[farm], output / f"farm_{farm}", receipts[farm],
                                prepared_dir=base / f"farm_{farm}"): (farm, policy)
                    for farm in farms for policy in args.policies}
            for job in as_completed(jobs):
                try:
                    results.append(job.result())
                except Exception as error:
                    farm, policy = jobs[job]
                    errors[f"farm_{farm}/{policy}"] = str(error)
                    print(f"[farm_{farm}/{policy}] FAILED: {error}", flush=True)
                if results:
                    pd.DataFrame(results).sort_values(["farm", "policy"]).to_csv(output / "audited_totals.csv", index=False)
                _atomic_json(output / "study.json", {**plan, "completed": len(results), "errors": errors})
            if not errors and set(farms) == set(FARMS) and set(args.policies) == set(NEW_POLICIES):
                pool.shutdown(wait=True)
                try:
                    _atomic_json(output / "study.json", {**plan, "completed": len(results),
                                                        "status": "waiting_for_stepped_audit"})
                    print("Extension replays audited. Waiting for the stepped audit to publish the comparison.", flush=True)
                    wait_for_base_audit(base, base_spec)
                    write_comparison(output, base, plan, results)
                except Exception as error:
                    errors["review"] = str(error)
            _atomic_json(output / "study.json", {**plan, "completed": len(results), "errors": errors,
                                                "status": "failed" if errors else "complete"})
            if errors:
                raise RuntimeError(f"Extension failed. See {output / 'study.json'}")
        except KeyboardInterrupt:
            stop_workers(pool)
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
