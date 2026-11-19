"""Advisory decisions and binding position updates at the greedy replay boundary."""

from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bess_pv_trading.domain import BatteryParameters, DegradationSettings, DeliveryGrid, MarketState, PhysicalState, PlantParameters
from bess_pv_trading.simulation.continuous import ContinuousReplay
from bess_pv_trading.simulation.xbid_control import XbidControl
from bess_pv_trading.transaction_fees import TransactionFeeSettings


class PartialPool:
    """Expose the start exactly two hours ahead, including across local midnight."""

    def __init__(self):
        self.used = 0.0

    def fork(self):
        return PartialPool()

    def open_products(self, cutoff, starts):
        return [start for start in starts if start == cutoff + timedelta(hours=2)]

    def available_mwh(self, cutoff, start, side):
        return 0.075 - self.used

    def match(self, cutoff, start, requested):
        filled = float(np.clip(requested, -0.075, 0.075))
        self.used += abs(filled)
        return [dict(signed_mwh=filled, price_eur_per_mwh=20, cashflow_eur=filled * 20,
                     row_id="one-row", historical_side="buy" if filled > 0 else "sell")]

    def checkpoint(self):
        return {"used": self.used}

    def restore(self, state):
        self.used = state["used"]


def make_replay():
    replay = object.__new__(ContinuousReplay)
    starts = pd.date_range("2026-07-03 23:00", periods=12, freq="15min", tz="Europe/Rome").tz_convert("UTC")
    ends = starts + timedelta(minutes=15)
    products = tuple(start.isoformat() for start in starts)
    grid = DeliveryGrid(products, tuple(starts), tuple(ends))
    replay.config = {"xbid": {"enabled": True, "horizon_minutes": 120},
                     "realtime_mpc": {"first_interval_priority": "weighted", "first_interval_weight": 25},
                     "solver": {}}
    replay.prepared = {"xbid_market": PartialPool()}
    replay.grid, replay.starts = grid, starts
    replay.day_for_product = dict(zip(products, starts.tz_convert("Europe/Rome").strftime("%Y-%m-%d")))
    replay.index = dict(zip(products, range(len(products))))
    replay.day_offsets = {"2026-07-03": 0, "2026-07-04": 4}
    replay.daily = {day: {"grid": SimpleNamespace(interval_ids=[p for p in products if replay.day_for_product[p] == day])}
                    for day in replay.day_offsets}
    replay.days = tuple(replay.day_offsets)
    replay.submitted = {day: {"DA": {p: 0.2 for p in info["grid"].interval_ids}} for day, info in replay.daily.items()}
    replay.plant = PlantParameters(1, 2, 2, BatteryParameters(2, 1,
        converter_charge_efficiency=1, converter_discharge_efficiency=1, daily_cycle_limit_efc=2))
    replay.aging = DegradationSettings()
    replay.state = PhysicalState(starts[0], 1.0)
    replay.dispatch_policy = "track_committed_grid"
    replay.perfect = False
    replay.fees = TransactionFeeSettings(mode="flat", flat_eur_per_mwh=1)
    replay.trading = {"grid_import_fee_eur_per_mwh": 0}
    replay.numerical_tolerances = SimpleNamespace(physical_absolute=1e-6)
    replay.market = MarketState(transaction_fee_state=replay.fees.initial_state)
    replay.fee_records = {}
    replay.pending = {products[0]: dict(commands=(0, 0, 0), policy="track_committed_grid", target=0.8)}
    replay.xbid = XbidControl(replay)
    return replay


@pytest.mark.parametrize(("planned_mw", "use_fraction", "desired", "intent"), [(1.5, 0.5, 0.3, 0.3), (0.0, 0.77, -0.085, -0.075)])
def test_midnight_future_correction_keeps_current_state_and_projects_causally(monkeypatch, planned_mw, use_fraction, desired, intent):
    replay = make_replay()
    cutoff = replay.starts[0]

    def forecast(at, starts, role, causal):
        assert causal and at == cutoff
        assert starts[0] == cutoff and starts[-1] == cutoff + timedelta(hours=2)
        return np.full(len(starts), 2.0), {"pv_forecast_available_at_utc": at.isoformat()}

    def solve(inputs, solver):
        # The first weighted quarter is after greedy execution of the in-flight quarter.
        assert inputs.grid.starts[0] == cutoff + timedelta(minutes=15)
        assert len(inputs.grid.starts) == 8
        assert inputs.state.energy_mwh > replay.state.energy_mwh
        assert inputs.plant.battery.daily_cycle_limit_efc is None
        assert inputs.settings.first_interval_weight == 25
        plan = SimpleNamespace(grid_mw=np.full((1, 8), planned_mw),
            actions=[SimpleNamespace(pv_utilization_fraction=use_fraction)] * 8)
        return SimpleNamespace(plan=plan, status="optimal", diagnostics={})

    replay._forecast = forecast
    monkeypatch.setattr("bess_pv_trading.simulation.xbid_control.solve_mpc", solve)
    replay.xbid.correct(0, cutoff)
    order, = replay.xbid.requests
    assert replay.state.energy_mwh == 1.0
    assert replay._position(replay.grid.interval_ids[0]) == pytest.approx(0.2)
    assert order["desired_mwh"] == pytest.approx(desired)
    assert order["requested_mwh"] == pytest.approx(intent)
    assert order["filled_mwh"] == pytest.approx(np.sign(intent) * .075)
    assert replay._position(order["interval_id"]) == pytest.approx(.2 + order["filled_mwh"])
    trade, = replay.market.accepted_trades
    assert trade.cashflow_eur == pytest.approx(20 * order["filled_mwh"])
    assert trade.transaction_fee_eur == pytest.approx(.075)
    restored = XbidControl(replay)
    restored.restore(replay.xbid.checkpoint())
    assert restored.positions == replay.xbid.positions
    assert restored.pool.used == pytest.approx(.075)
