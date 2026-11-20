"""Matched historical policy comparisons, common trajectories and immutable inputs."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .continuous_inputs import _fingerprint

GATES = ("DA", "IDA1", "IDA2", "IDA3")
SOURCE = "auction_da_ida1_ida2_ida3"
ADVISERS = ("forecast_only", "forecast_soc", "dispatch_residual")


@dataclass(frozen=True)
class BenchmarkCase:
    """One continuous farm trajectory, identified independently of its output path."""
    name: str
    gates: tuple = GATES
    auction: str = "integrated"
    controller: str = "tracker"
    adviser: str = "off"
    seed: int | None = None
    liquidity: float = 1.0
    auction_pv: str = "point"
    frozen_book: bool = False
    realized: str = "reviewed"
    archive: bool = False


def benchmark_cases(settings, seeds, *, pilot):
    """Enumerate controls once so deterministic baselines have no artificial seed replication."""
    cases = []
    if pilot:
        for name, gates in (("da", GATES[:1]), ("all_auctions", GATES)):
            control = "da_only" if name == "da" else name
            cases.append(BenchmarkCase(control, gates, controller="legacy_tracker", archive=True))
            cases.extend(BenchmarkCase(f"{name}_xbid_{seed}", gates, controller="legacy_tracker",
                adviser="dispatch_residual", seed=seed, archive=True) for seed in seeds)
    for n in range(4):
        for ids in combinations(GATES[1:], n):
            gates = ("DA", *ids)
            cases.append(BenchmarkCase("auction_" + "_".join(gates).lower(), gates))
    cases.extend(BenchmarkCase(name, auction=name) for name in ("forecast_nomination", "rsm1", "rsm2"))
    cases.append(BenchmarkCase("frozen_da_pv", auction_pv="frozen"))
    cases.append(BenchmarkCase("mpc_off", controller="mpc"))
    for controller in ("tracker", "mpc"):
        for adviser in ADVISERS:
            cases.extend(BenchmarkCase(f"{controller}_{adviser}_{seed}", controller=controller,
                adviser=adviser, seed=seed) for seed in seeds)
    for controller in ("rt1", "rt2", "mpc", "ensemble_mean", "ensemble_members"):
        cases.append(BenchmarkCase("fixed_" + controller, controller=controller, frozen_book=True))
    for pv in ("ensemble_mean", "ensemble_stochastic"):
        cases.append(BenchmarkCase("auction_" + pv, auction_pv=pv))
    # Predeclare finalists and change only actual PV or available liquidity in each sensitivity.
    cases.append(BenchmarkCase("metered_mpc_off", controller="mpc", realized="metered"))
    for adviser in settings["sensitivity_advisers"]:
        for seed in seeds:
            for sensitivity in ("metered", "liquidity"):
                cases.append(BenchmarkCase(f"{sensitivity}_mpc_{adviser}_{seed}", controller="mpc",
                    adviser=adviser, seed=seed, realized="metered" if sensitivity == "metered" else "reviewed",
                    liquidity=settings["liquidity_stress_fraction"] if sensitivity == "liquidity" else 1.0))
    if len({case.name for case in cases}) != len(cases):
        raise ValueError("Duplicate benchmark trajectories")
    return cases


def case_config(base, case):
    """Keep price, hardware and settlement parameters identical for each paired contrast."""
    config = deepcopy(base)
    ensemble = config["continuous_optimization"]["pv_ensemble"]
    ensemble.update(enabled=case.auction_pv.startswith("ensemble"),
        planning_policy=case.auction_pv if case.auction_pv.startswith("ensemble") else "deterministic")
    config["gme_oracle_experiment"]["participating_auctions"] = list(case.gates)
    config["xbid"].update(enabled=case.adviser != "off", seed=case.seed, liquidity_fraction=case.liquidity,
                          adviser_policy=case.adviser if case.adviser != "off" else "dispatch_residual")
    policies = {"legacy_tracker": "track_committed_grid", "tracker": "causal_track_committed_grid",
                "ensemble_mean": "ensemble_mpc", "ensemble_members": "ensemble_mpc",
                "mpc": "deterministic_mpc", "rt1": "deterministic_mpc", "rt2": "deterministic_mpc"}
    config["execution"]["dispatch_policy"] = policies[case.controller]
    if not case.archive:
        config["benchmark_policy"] = {"auction": case.auction, "controller": case.controller,
            "freeze_auction_pv": case.auction_pv == "frozen",
            "matched_auction_loss": ensemble["enabled"] or case.auction == "forecast_nomination",
            "realized": case.realized}
        config["realtime_mpc_outputs"] = {"horizon_history": "daily_parquet"}
        if case.controller in {"rt1", "rt2"}:
            config["realtime_mpc"].update(first_interval_priority="none", first_interval_weight=1., terminal_inventory_mode="none",
                planning_objective="imbalance_then_costs" if case.controller == "rt1" else "imbalance_and_costs")
    return config


def metered_values(dataset, farm, starts):
    """Read exact delivery-quarter meter values in MW without substitutions."""
    power = dataset.power
    if power.attrs.get("units") != "kW":
        raise ValueError("Raw PV meter must declare kW")
    times = pd.DatetimeIndex(starts).tz_convert("UTC").tz_localize(None)
    values = power.sel(farm_id=farm, time=times).to_numpy().astype(float) / 1000
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Invalid raw metered AC power for farm {farm}")
    return values


def metered_inputs(prepared, values):
    """Replace only the realized trajectory and its evidence, retaining all archived forecasts."""
    result = dict(prepared, full_realized_pv=values, days_data={})
    original = prepared["provenance"]
    evidence = dict(original, days={}, measured_pv_basis="Unmodified raw metered AC MW",
                    realized_pv_fallback="none")
    offset = 0
    for day, daily in prepared["days_data"].items():
        size = len(daily["grid"].starts)
        actual = values[offset:offset + size]
        labels = dict(daily["pv_provenance"])
        labels.pop("curated_realized_pv", None)
        labels["realized_pv_source"] = "raw_metered_ac"
        result["days_data"][day] = dict(daily, realized_pv=actual, pv_provenance=labels)
        evidence["days"][day] = dict(original["days"][day], pv_provenance=labels,
                                     realized_pv_sha256=_fingerprint(actual))
        offset += size
    if offset != len(values):
        raise ValueError("Metered trajectory differs from the replay grid")
    result["provenance"] = evidence
    result["input_fingerprint"] = _fingerprint([prepared["input_fingerprint"], "raw_metered_ac", values])
    return result
