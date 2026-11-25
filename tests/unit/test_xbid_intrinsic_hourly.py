"""Verify native hourly linkage, matching and cash on the quarter-hour grid."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from bess_pv_trading.optimization.xbid_intrinsic_hourly import solve_mixed_product_intrinsic
from test_xbid_intrinsic import _unit_battery


EMPTY = [()] * 4


def test_one_hourly_sale_settles_four_equal_quarters():
    case = _unit_battery([.4] * 4, [0.] * 4, energy=1.)
    result = solve_mixed_product_intrinsic(case, EMPTY, EMPTY, {0: ((), ((100., 4),))}, ([-4] * 4, [4] * 4),
                                           fee=.10, weight=0., energy_grid_points=51)
    np.testing.assert_array_equal(result.plan.hourly_signed_lots, [4, 0, 0, 0])
    np.testing.assert_array_equal(result.plan.quarter_hour_signed_lots, [0, 0, 0, 0])
    np.testing.assert_array_equal(result.plan.signed_lots, [4] * 4)
    assert result.plan.gross_trade_mwh == pytest.approx(.4)
    assert result.diagnostics["net_plan_value_eur"] == pytest.approx(39.96)


def test_hourly_trade_can_be_reshaped_by_quarter_trade_and_fees_apply_to_both():
    case = _unit_battery([0., .4, .4, .4], [0.] * 4)
    buys = [((10., 2),), (), (), ()]
    hours = {0: ((), ((100., 2),))}
    result = solve_mixed_product_intrinsic(case, buys, EMPTY, hours, ([-4] * 4, [4] * 4),
                                           fee=3., weight=0., energy_grid_points=51)
    np.testing.assert_array_equal(result.plan.hourly_signed_lots, [2, 0, 0, 0])
    np.testing.assert_array_equal(result.plan.quarter_hour_signed_lots, [-2, 0, 0, 0])
    np.testing.assert_array_equal(result.plan.signed_lots, [0, 2, 2, 2])
    assert result.plan.gross_trade_mwh == pytest.approx(.25)
    assert result.diagnostics["net_plan_value_eur"] == pytest.approx(18.75)


def test_hourly_order_requires_last_quarter_headroom_and_complete_hour():
    case = _unit_battery([.4] * 4, [0.] * 4, energy=1.)
    result = solve_mixed_product_intrinsic(case, EMPTY, EMPTY, {0: ((), ((100., 4),))}, ([-4] * 4, [4, 4, 4, 0]),
                                           fee=.10, weight=0., energy_grid_points=51)
    assert not result.plan.signed_lots.any()
    partial = _unit_battery([.4] * 3, [0.] * 3, energy=1.)
    with pytest.raises(ValueError, match="complete hours"):
        solve_mixed_product_intrinsic(partial, EMPTY[:3], EMPTY[:3], {0: ((), ((100., 4),))}, ([-4] * 3, [4] * 3),
                                      fee=.10, weight=0., energy_grid_points=51)


def test_hourly_buyback_can_meet_the_imbalance_cap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from run_xbid_imbalance_dp_pilot import solve_imbalance_capped_dp

    case = _unit_battery([0.] * 4, [.05] * 4)
    result = solve_imbalance_capped_dp(case, EMPTY, EMPTY, fee=.10, fraction=.30,
                                      hour_ladders={0: (((90., 1),), ())}, lot_bounds=([-4] * 4, [4] * 4))
    assert result.diagnostics["imbalance_cap_met"]
    np.testing.assert_array_equal(result.plan.hourly_signed_lots, [-1, 0, 0, 0])
    assert result.diagnostics["forecast_absolute_imbalance_mwh"] == pytest.approx(.10)
    assert result.diagnostics["net_plan_value_eur"] == pytest.approx(-9.01)


def test_hourly_product_ordinals_keep_the_repeated_dst_hour(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from import_xbid_hourly_awards import hour_start

    autumn = date(2025, 10, 26)
    assert hour_start(autumn, 4) - hour_start(autumn, 3) == timedelta(hours=1)
    assert hour_start(autumn, 25) + timedelta(hours=1) == hour_start(autumn + timedelta(days=1), 1)
    with pytest.raises(ValueError, match="ordinal"):
        hour_start(date(2026, 3, 29), 24)
