from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import product

import numpy as np
import pytest

from bess_pv_trading.domain import BatteryParameters, DegradationSettings, DeliveryGrid, PhysicalState, PlantParameters, SolverSettings
from bess_pv_trading.optimization.mpc import MpcInput, MpcSettings
from bess_pv_trading.optimization.xbid_tracker import _build, _replay_plan, solve_xbid_tracker
from bess_pv_trading.simulation.replay import execute_interval
from bess_pv_trading.simulation.xbid_market import LOT_MWH


def inputs(pv, binding, provisional=None, *, energy=.55, loss=.003):
    starts = tuple(datetime(2026, 7, 2, tzinfo=timezone.utc) + timedelta(minutes=15*i) for i in range(len(pv)))
    ends = tuple(t + timedelta(minutes=15) for t in starts)
    grid = DeliveryGrid(tuple(t.isoformat() for t in starts), starts, ends)
    bat = BatteryParameters(capacity_mwh=1., max_power_mw=1.3, energy_min_mwh=0.,
                            converter_charge_efficiency=.91, converter_discharge_efficiency=.87, self_discharge_per_hour=loss)
    return MpcInput(starts[0], grid, PlantParameters(3., .45, 1.2, bat), PhysicalState(starts[0], energy),
                    np.array(binding), np.array([pv]), ("deterministic",), np.ones(1), DegradationSettings(5.005799),
                    provisional_ida3_mwh=provisional, information_cutoff=starts[0]-timedelta(minutes=15),
                    settings=MpcSettings(terminal_inventory_mode="soft_target", terminal_soc_target_percent=50,
                        terminal_inventory_penalty_eur_per_mwh=50, planning_imbalance_penalty_eur_per_mwh=500))


SOLVER = SolverSettings(threads=1, feasibility_tolerance=1e-8, integrality_tolerance=1e-8)


@pytest.mark.parametrize("energy", [0., .55, 1.])
def test_tracker_graph_equals_replay_with_retained_commands_and_provisional_poi(energy):
    import gurobipy as gp
    case = inputs([2.4, .1, .03, 1.55, .3, .67, 1.42, .03],
                  [.25, -.1, .09, -.05, .12, .04, .18, .09], [.7,-.9,.6,0,0,0,0,0], energy=energy)
    fixed = np.array([1, 0, -2, 1, 0, -3, -3, 2])
    with gp.Model() as model:
        model.Params.OutputFlag = 0
        model.Params.Threads = 1
        model.Params.FeasibilityTol = 1e-8
        paths, objectives = _build(model, case, fixed, fixed)
        model.setObjective(objectives[0])
        model.optimize()
        assert model.Status == gp.GRB.OPTIMAL
        state = case.state
        for i, pv in enumerate(case.pv_ac_mw[0]):
            target = (case.planning_position_mwh[i] + LOT_MWH*fixed[i]) / .25
            state, actual = execute_interval(state=state, start=case.grid.starts[i], end=case.grid.ends[i],
                pv_ac_mw=pv, requested_charge_mw=.8 if i % 2 else 0,
                requested_discharge_mw=.7 if not i % 2 else 0, requested_curtailment_mw=pv*.8,
                plant=case.plant, dispatch_policy="track_committed_grid", grid_target_mw=target)
            for name in ("charge_mw", "discharge_mw", "curtailment_mw", "grid_mw"):
                assert paths[name][i].value() == pytest.approx(actual[name], abs=1e-7)
            assert paths["energy_mwh"][i+1].value() == pytest.approx(state.energy_mwh, abs=1e-7)
        reference = _replay_plan(case, fixed)
        assert objectives[0].getValue() == pytest.approx(reference.primary_cost_eur, abs=1e-6)
        assert objectives[1].getValue() == pytest.approx(reference.total_curtailment_mwh, abs=1e-7)


def test_trade_optimizer_matches_exhaustive_integer_search_and_connection_bounds():
    case = inputs([.6,.1,1.6,2.3,.02], [.041,.095,-.073,.295,.26], [.08,.1,0,.1,0],
                  energy=.16)
    buy, sell = [0,2,1,1,0], [0,1,2,3,0]
    original = case.committed_mwh.copy()
    feasible = []
    for v in product(*(range(-b,s+1) for b,s in zip(buy,sell))):
        lots = np.asarray(v)
        binding = original + lots*LOT_MWH
        if (np.any(binding < -case.plant.poi_import_mw*.25) or np.any(binding > case.plant.poi_export_mw*.25)):
            continue
        p = _replay_plan(case, lots)
        feasible.append((p.primary_cost_eur, p.total_curtailment_mwh, p.gross_trade_mwh))
    result = solve_xbid_tracker(case, buy, sell, SOLVER)
    assert result.status == "optimal", result.diagnostics
    p = result.plan
    # Repeated arithmetic on the same primary optimum can differ at machine precision.
    primary = min(v[0] for v in feasible)
    tied = [v for v in feasible if v[0] <= primary + 1e-6]
    spill = min(v[1] for v in tied)
    volume = min(v[2] for v in tied if v[1] <= spill + 1e-8)
    assert (p.primary_cost_eur, p.total_curtailment_mwh, p.gross_trade_mwh) == pytest.approx((primary, spill, volume))
    assert p.signed_lots[0] == p.signed_lots[-1] == 0 and p.signed_lots[3] <= 0
    assert p.terminal_cost_eur == pytest.approx(50*abs(p.energy_mwh[-1]-.5))
    assert p.wear_cost_eur == pytest.approx(5.005799*.25*(p.charge_mw+p.discharge_mw).sum())
    np.testing.assert_array_equal(original, case.committed_mwh)
    assert all(s["validated"] for s in result.diagnostics["stages"])


def test_secondary_objective_sells_spilled_pv_then_avoids_churn():
    case = inputs([1., 0.], [.2,0], energy=1., loss=0)
    case = replace(case, settings=replace(case.settings, terminal_soc_target_percent=100))
    result = solve_xbid_tracker(case, [0,1], [4,1], SOLVER)
    assert result.status == "optimal", result.diagnostics
    np.testing.assert_array_equal(result.plan.signed_lots, [2,0])
    assert result.plan.total_curtailment_mwh == 0
    assert result.plan.primary_cost_eur == pytest.approx(0)


def test_fixed_horizon_no_liquidity_and_expired_budget_keep_replayed_zero_plan():
    case = inputs([.8,.05], [.2,.13])
    rx = solve_xbid_tracker(case, [0,0], [0,0], SOLVER)
    assert rx.status == "optimal" and rx.diagnostics["selected_stage"] == "fixed_zero_lots"
    assert not rx.diagnostics["stages"]
    budget = solve_xbid_tracker(case, [1,1], [1,1], replace(SOLVER, time_limit_seconds=0))
    assert budget.status == "zero_trade_fallback"
    np.testing.assert_array_equal(budget.plan.signed_lots, [0,0])
    assert budget.plan.primary_cost_eur == rx.plan.primary_cost_eur
    with pytest.raises(ValueError, match="integer"):
        solve_xbid_tracker(case, [0,.25], [0,0], SOLVER)
