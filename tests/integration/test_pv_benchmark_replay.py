"""Exercise benchmark policies through the chronological auction and physical event loop."""
from dataclasses import asdict, replace
import json

import numpy as np
import pandas as pd
import pytest

from bess_pv_trading.simulation.continuous import ContinuousReplay
from bess_pv_trading.simulation.continuous_inputs import _fingerprint
from bess_pv_trading.simulation.literature_benchmark import BenchmarkCase, case_config
from bess_pv_trading.simulation.realtime_mpc_study import _validate_frozen, _ledger_signature
from scripts.run_pv_benchmark import save_frozen_source
from test_continuous import continuous_config
from test_realtime_continuous import mpc_prepared


def inputs(base):
    base["xbid"] = {"enabled":False}
    base["continuous_optimization"]["pv_ensemble"] = {"enabled":False,"planning_imbalance_penalty_eur_per_mwh":500,
        "include_deterministic_member":False}
    base.setdefault("realtime_mpc", {}).update(current_pv_information="forecast", ensemble_include_deterministic_member=False,
        first_interval_priority="weighted", first_interval_weight=25)
    base["experiment_outputs"]["plots"] = False
    base["continuous_optimization"]["checkpoint_enabled"] = False
    prepared = mpc_prepared(base, one_day=True)
    battery = replace(prepared["plant"].battery, daily_cycle_limit_efc=2, daily_cycle_limit_scope="auction_only")
    prepared["plant"] = replace(prepared["plant"],battery=battery)
    prepared["provenance"]["days"] = {day: {"synthetic": True} for day in prepared["days_data"]}
    for day, book in prepared["days_data"].items():
        prepared["provenance"]["pv_ensemble"][day]["values_sha256"] = _fingerprint(book["ensemble_pv"])
    return prepared


@pytest.mark.parametrize("policy", ["forecast_nomination", "rsm1", "rsm2", "frozen", "ensemble_mean", "ensemble_stochastic"])
def test_auction_reference_executes_binding_orders(continuous_config, tmp_path, policy):
    prepared = inputs(continuous_config)
    case = (BenchmarkCase(policy, auction_pv=policy) if policy.startswith("ensemble") or policy == "frozen"
            else BenchmarkCase(policy, auction=policy))
    config = case_config(continuous_config, case)
    replay = ContinuousReplay(config, prepared, "integrated", tmp_path/policy)
    replay.run()
    assert len(replay.market.accepted_trades) > 0
    assert replay.solves
    if policy.startswith("ensemble"):
        assert all(r["planning_imbalance_penalty_eur_per_mwh"] == 500 for r in replay.solves)
    if policy == "frozen":
        assert all(row["pv_forecast_policy"] == "frozen_initial" for row in replay.solves)
        assert all(row["pv_forecast_policy"] != "frozen_initial" for row in replay.realtime.state.issued_actions)
    dispatch = pd.read_csv(replay.destination/"csv/realized_dispatch.csv")
    np.testing.assert_allclose(dispatch.imbalance_mwh, dispatch.grid_mw*dispatch.duration_hours-dispatch.net_position_mwh, atol=1e-7)
    np.testing.assert_allclose(dispatch.imbalance_penalty_eur, 0)


def test_fixed_ledger_revealed_at_gates_across_control_horizons(continuous_config, tmp_path):
    prepared = inputs(continuous_config)
    base = case_config(continuous_config, BenchmarkCase("source"))
    source = ContinuousReplay(base, prepared, "integrated", tmp_path/"source")
    source.run()
    path = tmp_path/"frozen.json"
    save_frozen_source(path, base, prepared, source)
    saved = json.loads(path.read_text())
    for control in ("rt1", "rt2", "ensemble_mean", "ensemble_members", "mpc"):
        config = case_config(continuous_config, BenchmarkCase(control, controller=control, frozen_book=True))
        _validate_frozen(config, prepared, saved)
        replay = ContinuousReplay(config, dict(prepared, frozen_commitments=saved), "integrated", tmp_path/control)
        replay.run()
        assert _ledger_signature([asdict(t) for t in replay.market.accepted_trades]) == _ledger_signature(saved["accepted_trades"])
        assert not replay.solves
        assert replay.realtime.state.solves
        assert all(not row.get("fallback_applied") for row in replay.realtime.state.solves)
        first = replay.realtime.state.solves[0]
        assert first["horizon_intervals"] == (1 if control == "rt1" else len(prepared["full_grid"].starts))
        assert first["scenario_count"] == (2 if control == "ensemble_members" else 1)
        assert first["first_interval_weight"] == (1 if control.startswith("rt") else 25)


@pytest.mark.parametrize(("controller","adviser"), [
    ("tracker","forecast_only"), ("mpc","forecast_soc"), ("mpc","dispatch_residual")])
def test_xbid_and_real_time_control_share_a_chronological_ledger(continuous_config, tmp_path, controller, adviser):
    from bess_pv_trading.simulation.xbid_market import XbidMarket

    prepared = inputs(continuous_config)
    grid = prepared["full_grid"]
    start = pd.Timestamp(grid.starts[len(grid.starts)//2+12])
    printed = start-pd.Timedelta(minutes=80)
    records = pd.DataFrame([dict(product_us=start.value//1000, event_us=printed.value//1000, side=side,
        price=40., quantity=1., offer_id=side, source_id="fixture", copies=1, occurrence=1) for side in ("buy","sell")])
    day = pd.Timestamp(prepared["days"][0]).date()
    prepared["xbid_market"] = XbidMarket(records, day, day, seed=43)
    continuous_config["xbid"].update(horizon_minutes=120, planning_horizon_policy="trading_window")
    case = BenchmarkCase("cross", controller=controller, adviser=adviser, seed=43)
    cfg = case_config(continuous_config, case)
    replay = ContinuousReplay(cfg, prepared, "integrated", tmp_path/"cross")
    replay.run()
    assert len(replay.realtime.state.issued_actions) == len(grid.interval_ids)
    assert len(replay.xbid.decisions) == len(grid.interval_ids)
    orders = pd.DataFrame(replay.xbid.requests)
    assert len(orders) > 0
    assert (pd.to_datetime(orders.delivery_start_utc, utc=True) > pd.to_datetime(orders.cutoff_utc, utc=True)).all()
    dispatch = pd.read_csv(replay.destination/"csv/realized_dispatch.csv")
    np.testing.assert_allclose(dispatch.auction_position_mwh+dispatch.xbid_position_mwh, dispatch.net_position_mwh)
    np.testing.assert_allclose(dispatch.imbalance_penalty_eur, 0)
