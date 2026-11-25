"""Compare an exact capped intrinsic formulation with the 11- and 51-point DPs."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from multiprocessing import get_context
from pathlib import Path
import traceback

import pandas as pd

from run_chronos_soh_participation import stop_workers
from run_da_ida1_xbid_2026 import batch_lock, file_sha256, initialize_worker, source_sha256
from run_xbid_auction_policy_comparison import FARMS, prepare_farm, run_arm
from bess_pv_trading.simulation.continuous import _atomic_json
from bess_pv_trading.simulation.continuous_inputs import _fingerprint


ARMS = ("milp", "dp11", "dp51")


def report(output, totals):
    """Preserve closed-loop results and per-cutoff comparisons on one shared state path."""
    economic = pd.DataFrame(totals).sort_values(["farm", "policy"])
    economic.to_csv(output / "economic_comparison.csv", index=False)
    timing_rows, paired_rows, snapshots = [], [], []
    for arm in economic.itertuples():
        decision_path = output / f"farm_{arm.farm}/runs/{arm.policy}/csv/xbid_decisions.csv"
        decisions = pd.read_csv(decision_path).dropna(subset=["runtime_seconds"])
        timing = dict(farm=arm.farm, policy=arm.policy, cutoffs=len(decisions),
                      cap_met=int(decisions.imbalance_cap_met.eq(True).sum()))
        fields = ["runtime_seconds", "price_ladder_seconds", "ladder_and_solver_seconds"]
        if arm.policy == "milp":
            fields += ["milp_optimizer_seconds", "milp_build_seconds", "milp_nodes", "milp_variables",
                       "milp_binary_variables", "milp_linear_constraints", "milp_general_constraints",
                       "candidate_actions", "products_with_trade_choices"]
            timing.update({f"milp_{key}_cutoffs": int((decisions.milp_outcome == key).sum()) for key in
                           ("optimal", "infeasible", "time_limit", "invalid_incumbent")})
            timing["milp_incumbent_cutoffs"] = int(decisions.milp_has_valid_incumbent.eq(True).sum())
            timing["milp_numerical_retry_cutoffs"] = int(decisions.get("milp_numerical_retry", pd.Series(dtype=bool)).eq(True).sum())
            snapshots.append(decisions.assign(farm=arm.farm))
            optimal = decisions.milp_outcome.eq("optimal") & decisions.milp_has_valid_incumbent.eq(True)
            for points in (11, 51):
                prefix = f"paired_dp_{points}_"
                cap_met = decisions[prefix + "imbalance_cap_met"].eq(True)
                gap = (decisions.net_plan_value_eur - decisions[prefix + "net_plan_value_eur"])[optimal & cap_met]
                paired_rows.append(dict(farm=arm.farm, soc_points=points, snapshots=len(decisions),
                    jointly_feasible_optimal_milp=int(gap.count()),
                    milp_found_dp_missed=int((decisions.milp_has_valid_incumbent.eq(True) & ~cap_met).sum()),
                    milp_proved_infeasible=int(decisions.milp_outcome.eq("infeasible").sum()),
                    mean_milp_minus_dp_eur=gap.mean(), p95_milp_minus_dp_eur=gap.quantile(.95),
                    max_milp_minus_dp_eur=gap.max(),
                    mean_dp_seconds=decisions[prefix + "runtime_seconds"].mean(),
                    p95_dp_seconds=decisions[prefix + "runtime_seconds"].quantile(.95)))
        for name in fields:
            column = decisions[name]
            timing.update({f"{name}_mean": column.mean(), f"{name}_p50": column.quantile(.50),
                           f"{name}_p95": column.quantile(.95), f"{name}_p99": column.quantile(.99)})
        timing_rows.append(timing)
    pd.DataFrame(timing_rows).to_csv(output / "runtime_comparison.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(output / "paired_solver_comparison.csv", index=False)
    pd.concat(snapshots, ignore_index=True).to_csv(output / "paired_snapshots.csv", index=False)
    print(f"Completed comparisons in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--annual-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--milp-time-limit", type=float, default=2.)
    args = parser.parse_args()
    if args.end < args.start or not 1 <= args.workers <= len(FARMS) * len(ARMS) or not 0 < args.milp_time_limit < float("inf"):
        parser.error("Supply ordered dates, up to six workers and a positive finite MILP time limit")
    output = args.output.resolve()
    days = pd.date_range(args.start, args.end).strftime("%Y-%m-%d").tolist()
    scripts = (Path(__file__), Path(__file__).with_name("run_xbid_auction_policy_comparison.py"),
               Path(__file__).with_name("run_xbid_imbalance_dp_pilot.py"))
    code = _fingerprint([source_sha256(), *(file_sha256(path) for path in scripts)])
    settings = dict(milp=dict(solver="milp", paired_dp_grids=[11, 51], milp_time_limit_seconds=args.milp_time_limit),
                    dp11=dict(energy_grid_points=11), dp51=dict(energy_grid_points=51))
    with batch_lock(output):
        receipts = {farm: prepare_farm(args.annual_inputs.resolve(), output, farm, days, code) for farm in FARMS}
        if len({receipt["price_sha256"] for receipt in receipts.values()}) != 1:
            raise ValueError("The farms do not share identical Chronos price paths")
        _atomic_json(output / "study.json", {"days": days, "code_sha256": code, "workers": args.workers,
                     "solver_threads": 1, "auction_policy": "stepped", "chronos_sha256": receipts[FARMS[0]]["price_sha256"],
                     "imbalance_reduction_fraction": .30, "arms": settings})
        totals, failures = [], []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                 initializer=initialize_worker) as pool:
            jobs = {pool.submit(run_arm, args.data_root.resolve(), output, farm, arm, receipts[farm], code, 1,
                     auction_arm="stepped", xbid_settings={"profile_solver": True, **settings[arm]}): (farm, arm)
                    for arm in ARMS for farm in FARMS}
            try:
                for job in as_completed(jobs):
                    try:
                        totals.append(job.result())
                    except Exception as error:
                        failures.append(f"{jobs[job]} {error}")
                        print(failures[-1], flush=True)
                        traceback.print_exception(error)
            except KeyboardInterrupt:
                stop_workers(pool)
                raise
        if failures:
            raise RuntimeError("Solver comparison failures\n" + "\n".join(failures))
        report(output, totals)


if __name__ == "__main__":
    main()
