"""Check the physical and economic rolling-intrinsic recurrence independently."""
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from bess_pv_trading.optimization.xbid_intrinsic import solve_rolling_intrinsic, tracker_step
from bess_pv_trading.optimization.xbid_tracker import _replay_plan
from bess_pv_trading.simulation.xbid_market import LOT_MWH
from test_xbid_tracker_solver import inputs


def _unit_battery(pv, commitments, energy=0.):
    case = inputs(pv, commitments, energy=energy, loss=0.)
    battery = replace(case.plant.battery, converter_charge_efficiency=1., converter_discharge_efficiency=1.)
    return replace(case, plant=replace(case.plant, battery=battery),
                   degradation=replace(case.degradation, cost_eur_per_mwh_throughput=0.),
                   settings=replace(case.settings, terminal_inventory_mode="none"))


@pytest.fixture
def capped_solver(monkeypatch):
    """Load the experimental controller from the campaign scripts."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from run_xbid_imbalance_dp_pilot import solve_imbalance_capped_dp

    return solve_imbalance_capped_dp


def test_imbalance_cap_can_require_an_uneconomic_buyback(capped_solver):
    case = _unit_battery([0., 0.], [3 * LOT_MWH, 0.])
    result = capped_solver(case, [[(90., 1)], []], [[], []], fee=.10, fraction=1 / 3)

    np.testing.assert_array_equal(result.plan.signed_lots, [-1, 0])
    assert result.diagnostics["imbalance_cap_met"]
    assert result.diagnostics["forecast_absolute_imbalance_mwh"] == pytest.approx(2 * LOT_MWH)
    assert result.diagnostics["net_plan_value_eur"] == pytest.approx(-(90 + .10) * LOT_MWH)


def test_imbalance_cap_does_not_book_a_partial_reduction(capped_solver):
    case = _unit_battery([0.], [6 * LOT_MWH])
    result = capped_solver(case, [[(90., 1)]], [[]], fee=.10, fraction=1 / 3)

    np.testing.assert_array_equal(result.plan.signed_lots, [0])
    assert result.status == "imbalance_cap_not_found"
    assert not result.diagnostics["imbalance_cap_met"]
    assert result.diagnostics["forecast_absolute_imbalance_mwh"] == pytest.approx(6 * LOT_MWH)


@pytest.mark.parametrize("price,lots", [(90., -1), (110., 0)])
def test_soft_target_values_a_partial_hedge_at_its_incremental_cost(monkeypatch, price, lots):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from run_xbid_imbalance_dp_pilot import solve_soft_imbalance_dp

    case = _unit_battery([0.], [6 * LOT_MWH])
    result = solve_soft_imbalance_dp(case, [[(price, 1)]], [[]], fee=.10, fraction=1/3, penalty=100.)
    np.testing.assert_array_equal(result.plan.signed_lots, [lots])
    assert result.diagnostics["soft_target_penalty_eur"] == pytest.approx(100 * (2 + lots) * LOT_MWH)
    assert result.diagnostics["net_plan_value_eur"] == pytest.approx(lots * (price + .10) * LOT_MWH)


def test_intrinsic_uses_visible_depth_beyond_two_hours_and_charges_each_side():
    # Ten delivery quarters separate the cheap purchase and the profitable sale.
    case = _unit_battery([0.] * 11, [0.] * 11)
    buys = [[(10., 2), (90., 2)]] + [[] for _ in range(10)]
    sells = [[] for _ in range(10)] + [[(80., 4)]]
    out = solve_rolling_intrinsic(case, buys, sells, energy_grid_points=41, fee_eur_per_mwh=1.)
    np.testing.assert_array_equal(out.plan.signed_lots, [-2] + [0] * 9 + [2])
    assert out.diagnostics["net_plan_value_eur"] == pytest.approx(2 * LOT_MWH * (80 - 10 - 2))
    np.testing.assert_allclose(out.plan.imbalance_mwh, 0., atol=1e-12)


def test_intrinsic_will_not_sell_unbacked_lots_or_spend_negative_margin():
    case = _unit_battery([0., 0.], [0., 0.])
    first = solve_rolling_intrinsic(case, [[], []], [[(1000., 8)], []])
    assert not np.any(first.plan.signed_lots)
    expensive = solve_rolling_intrinsic(case, [[(80., 4)], []], [[], [(81., 4)]], fee_eur_per_mwh=2.)
    assert not np.any(expensive.plan.signed_lots)


def test_intrinsic_hybrid_matches_exhaustive_signed_lot_portfolios_with_midpoint_inventory_cost():
    case = _unit_battery([.2, 0., .1], [0., .05, 0.], energy=.025)
    case = replace(case, soft_target_boundary_index=2, settings=replace(case.settings,
        terminal_inventory_mode="soft_target", terminal_soc_target_percent=5.,
        terminal_inventory_penalty_eur_per_mwh=20.), import_fee_eur_per_mwh=5.)
    prices = [(-10., 15.), (50., 70.), (20., 15.)]
    buys = [[(buy, 2)] for buy, sell in prices]
    sells = [[(sell, 2)] for buy, sell in prices]
    result = solve_rolling_intrinsic(case, buys, sells, energy_grid_points=41, fee_eur_per_mwh=3.)
    zero = _replay_plan(case, np.zeros(3, dtype=int))
    best = -np.inf
    for trades in product(range(-2, 3), repeat=3):
        plan = _replay_plan(case, np.asarray(trades))
        if np.any(plan.imbalance_mwh < np.minimum(0., zero.imbalance_mwh) - 1e-8):
            continue
        if np.any(plan.imbalance_mwh > np.maximum(0., zero.imbalance_mwh) + 1e-8):
            continue
        cash = sum(lots * LOT_MWH * prices[t][int(lots > 0)] for t, lots in enumerate(trades))
        imports = np.maximum(-plan.grid_mw, 0.) @ case.grid.delta_hours
        best = max(best, cash - 3. * plan.gross_trade_mwh - 5. * imports - plan.terminal_cost_eur)
    assert result.diagnostics["net_plan_value_eur"] == pytest.approx(best)
    assert result.diagnostics["net_plan_value_eur"] > result.diagnostics["zero_trade_plan_value_eur"]


def test_intrinsic_vectorized_projection_agrees_with_greedy_tracker_and_poi_protection():
    case = inputs([2.4, .1, 1.5, .01], [.25, -.1, .09, -.05], [.7, -.9, .6, 0.])
    lots = np.array([1, -2, 0, -1])
    plan = _replay_plan(case, lots)
    for t in range(len(lots)):
        end, grid, throughput = tracker_step(case, t, plan.energy_mwh[t], case.planning_position_mwh[t] + LOT_MWH * lots[t])
        assert end == pytest.approx(plan.energy_mwh[t + 1])
        assert grid == pytest.approx(.25 * plan.grid_mw[t])
        assert throughput == pytest.approx(.25 * (plan.charge_mw[t] + plan.discharge_mw[t]))
