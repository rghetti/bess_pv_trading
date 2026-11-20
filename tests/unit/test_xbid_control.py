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


def make_replay(start="2026-07-03 23:00", periods=12):
    replay = object.__new__(ContinuousReplay)
    starts = pd.date_range(start, periods=periods, freq="15min", tz="Europe/Rome").tz_convert("UTC")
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
    replay.day_offsets = {}
    for i, day in enumerate(replay.day_for_product.values()):
        replay.day_offsets.setdefault(day, i)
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


def test_adviser_policy_defaults_to_dispatch_residual_and_rejects_unknown_policy():
    replay = make_replay()
    assert replay.xbid.adviser_policy == "dispatch_residual"
    replay.config["xbid"]["adviser_policy"] = "unknown"
    with pytest.raises(ValueError, match="Unknown XBID adviser policy"):
        XbidControl(replay)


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
        plan = SimpleNamespace(energy_mwh=np.ones(9), components={"terminal_cost_eur": 0.0}, grid_mw=np.full((1, 8), planned_mw),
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


@pytest.mark.parametrize("lots", [-2, 1])
def test_tracker_matches_optimized_lots_and_books_only_the_fill(monkeypatch, tmp_path, lots):
    replay = make_replay()
    replay.config["xbid"]["adviser_policy"] = "tracker_lot_milp"
    replay.config["realtime_mpc"].update(first_interval_priority="none", first_interval_weight=1)
    replay.xbid = XbidControl(replay)
    cutoff = replay.starts[0]
    product_start = cutoff + timedelta(hours=2)
    liquidity_calls = []

    def available(at, start, side):
        assert at == cutoff and start == product_start
        liquidity_calls.append(side)
        return 5 if side == "buy" else 1

    replay.xbid.pool.available_lots = available
    replay._forecast = lambda at, starts, role, causal: (np.ones(len(starts)), {})

    def solve(inputs, buy_lots, sell_lots, solver):
        np.testing.assert_equal(buy_lots, [0] * 7 + [5])
        np.testing.assert_equal(sell_lots, [0] * 7 + [1])
        assert inputs.information_cutoff == cutoff
        assert inputs.grid.starts[0] == cutoff + timedelta(minutes=15)
        signed_lots = np.zeros(8, dtype=int)
        signed_lots[-1] = lots
        dispatch = np.ones(8)
        imb = .25 * dispatch - inputs.planning_position_mwh - signed_lots * .025
        plan = SimpleNamespace(signed_lots=signed_lots, grid_mw=dispatch, charge_mw=np.zeros(8),
            discharge_mw=np.zeros(8), curtailment_mw=np.zeros(8), energy_mwh=np.ones(9), imbalance_mwh=imb,
            terminal_cost_eur=0., primary_cost_eur=100., wear_cost_eur=0., total_curtailment_mwh=0.,
            gross_trade_mwh=abs(lots) * .025)
        return SimpleNamespace(status="optimal", plan=plan, diagnostics={"selected_stage":"volume",
            "volume_certified":True, "stages":[], "validation_residuals":{"grid_mw":0.}})

    monkeypatch.setattr("bess_pv_trading.optimization.xbid_tracker.solve_xbid_tracker", solve)
    replay.xbid.correct(0, cutoff)
    order, = replay.xbid.requests
    assert liquidity_calls == ["buy", "sell"]
    assert order["optimized_signed_lots"] == lots
    assert order["available_mwh"] == pytest.approx((5 if lots < 0 else 1) * .025)
    assert order["filled_mwh"] == order["requested_mwh"] == lots * .025
    assert order["planned_imbalance_after_trade_mwh"] == pytest.approx(order["residual_mwh"] - order["filled_mwh"])
    assert replay._position(order["interval_id"]) == pytest.approx(.2 + order["filled_mwh"])
    assert replay.state.energy_mwh == 1.
    decision, = replay.xbid.decisions
    assert decision["adviser_policy"] == "tracker_lot_milp"
    assert decision["tracker_selected_stage"] == "volume"
    assert decision["tracker_gross_trade_mwh"] == abs(lots) * .025
    assert decision["tracker_validation_residuals_json"] == '{"grid_mw": 0.0}'
    # The solver plan is hypothetical; only the archived match fixes the historical cash price.
    trade, = replay.market.accepted_trades
    assert trade.cashflow_eur == pytest.approx(order["filled_mwh"] * 20)
    replay.xbid.pool.provenance = {}
    (tmp_path / "csv").mkdir()
    (tmp_path / "json").mkdir()
    replay.xbid.save(tmp_path)
    saved = pd.read_csv(tmp_path / "csv/xbid_requests.csv").iloc[0]
    assert saved.optimized_signed_lots == lots
    assert pd.isna(saved.binding_limited_desired_mwh)


def test_two_delivery_books_use_only_known_ida2_orders_and_bound_the_confirmed_sale(monkeypatch):
    replay = make_replay()
    at = replay.starts[0]
    source = at - timedelta(hours=2)
    replay.config["gme_oracle_experiment"] = {"participating_auctions": ["DA", "IDA1", "IDA2", "IDA3"]}
    replay.plan_snapshots = {}
    target = replay.grid.interval_ids[8]
    first = replay.grid.interval_ids[1]
    # Two artificial calendars deliberately overlap the test window and include the
    # first future quarter. The different delivery days have independent IDA2 books.
    for day, daily in replay.daily.items():
        keys = daily["grid"].interval_ids
        daily["schedule"] = [SimpleNamespace(auction="IDA3", available=True, submission_at=at + timedelta(hours=3),
                                 eligible_intervals=tuple(range(len(keys))))]
        replay.submitted[day]["IDA2"] = {}
        replay.plan_snapshots[day] = {"IDA2": [dict(interval_id=key, optimizer_cutoff_utc=source.isoformat(),
            planned_trade_IDA3_mwh=-0.15 if key == target else 0.1 if key == first else 0.0) for key in keys]}
    replay._forecast = lambda cutoff, starts, role, causal: (np.full(len(starts), 2.0),
                                {"pv_forecast_available_at_utc": cutoff.isoformat()})
    observed = []
    def solve(inputs, solver):
        observed.append(inputs)
        plan = SimpleNamespace(energy_mwh=np.ones(9), components={"terminal_cost_eur": 0.0}, grid_mw=np.full((1, 8), 2.0),
                               actions=[SimpleNamespace(pv_utilization_fraction=1.0)] * 8)
        return SimpleNamespace(plan=plan, status="optimal", diagnostics={})
    monkeypatch.setattr("bess_pv_trading.simulation.xbid_control.solve_mpc", solve)
    replay.xbid.correct(0, at)
    model, = observed
    assert model.provisional_ida3_mwh[0] == pytest.approx(.1)
    assert model.information_cutoff == at
    assert model.committed_mwh[-1] == pytest.approx(.2)
    assert model.planning_position_mwh[-1] == pytest.approx(.05)
    order = replay.xbid.requests[-1]
    assert order["residual_mwh"] == pytest.approx(.45)
    assert order["binding_limited_desired_mwh"] == pytest.approx(.30)
    assert order["requested_mwh"] == pytest.approx(.30)
    assert order["provisional_ida3_source_cutoff_utc"] == source.isoformat()
    assert replay.xbid.decisions[-1]["provisional_ida3_products"] == 8
    assert replay.xbid.decisions[-1]["provisional_ida3_gross_mwh"] == pytest.approx(.25)
    assert len(replay.xbid.provisional_rows) == 8
    assert replay.xbid.decisions[-1]["tradable_provisional_ida3_gross_mwh"] == pytest.approx(.15)
    assert replay.pending[replay.grid.interval_ids[0]]["target"] == pytest.approx(.8)

    # Once submitted (even unpublished), actual auction MWh replace the old forecast.
    day = replay.day_for_product[target]
    replay.submitted[day]["IDA3"] = {target: .04}
    replay.xbid.correct(0, at)
    assert observed[-1].provisional_ida3_mwh[-1] == 0
    assert observed[-1].committed_mwh[-1] == pytest.approx(.2 + .075 + .04)
    assert replay.xbid.requests[-1]["provisional_ida3_source_cutoff_utc"] is None


def test_retained_hourly_order_respects_xbid_fill_in_one_quarter():
    replay = make_replay()
    keys = replay.grid.interval_ids[:4]
    replay.xbid.positions[keys[1]] = .21
    inputs = SimpleNamespace(grid=replay.grid, native_interval_minutes_by_auction={"IDA1": 60},
                             market_timezone="Europe/Rome", plant=replay.plant, position_validation_tolerance_mwh=1e-6)
    adjusted = replay.xbid.limit_retained_auction_orders(inputs, "IDA1", dict.fromkeys(keys, .20))
    assert set(adjusted) == set(keys)
    for quantity in adjusted.values():
        assert quantity == pytest.approx(.09)


@pytest.mark.parametrize(("at", "expected_index", "next_midnight_utc"), [
    ("2026-03-29 01:00", None, "2026-03-29T22:00:00Z"),  # spring day is 23 hours
    ("2026-10-25 00:00", None, "2026-10-25T23:00:00Z"),  # autumn day is 25 hours
    ("2026-07-03 21:45", None, "2026-07-03T22:00:00Z"),  # final delivery ends at midnight; cutoff+2h is earlier
    ("2026-07-03 22:00", 7, "2026-07-03T22:00:00Z"),  # inclusive +2h product begins at midnight
    ("2026-07-03 23:45", 0, "2026-07-03T22:00:00Z"),  # locked current action fixes midnight energy
    ("2026-07-04 00:00", None, "2026-07-04T22:00:00Z"),
])
def test_two_hour_battery_horizon_and_local_midnight_boundary(monkeypatch, at, expected_index, next_midnight_utc):
    replay = make_replay(at, 100)
    replay.config["xbid"].update(planning_horizon_policy="trading_window", terminal_soc_policy="midnight_in_trading_window")
    replay.xbid = XbidControl(replay)
    cutoff = replay.starts[0]
    replay._forecast = lambda at, starts, role, causal: (np.ones(len(starts)), {})
    # One tradable product; the physical timeline still includes every interval through +2h.
    replay.xbid.pool.open_products = lambda at, starts: list(starts[2:3])
    def solve(inputs, solver):
        assert inputs.grid.starts[0] == cutoff + timedelta(minutes=15)
        assert inputs.grid.starts[-1] == cutoff + timedelta(hours=2)
        assert inputs.grid.ends[-1] == cutoff + timedelta(hours=2, minutes=15)
        assert inputs.soft_target_boundary_index == expected_index
        assert inputs.settings.terminal_inventory_mode == ("none" if expected_index is None else "soft_target")
        return SimpleNamespace(plan=None, status="synthetic_no_order", diagnostics={})
    monkeypatch.setattr("bess_pv_trading.simulation.xbid_control.solve_mpc", solve)
    replay.xbid.correct(0, cutoff)
    decision = replay.xbid.decisions[-1]
    assert pd.Timestamp(decision["next_midnight_utc"]) == pd.Timestamp(next_midnight_utc)
    assert decision["soft_target_applied"] == (expected_index is not None)
    if expected_index is not None:
        assert pd.Timestamp(decision["soft_target_boundary_utc"]) == pd.Timestamp(next_midnight_utc)
    assert decision["horizon_intervals"] == 8


def test_trading_window_truncates_at_scored_end_and_keeps_midnight_target(monkeypatch):
    replay = make_replay("2026-07-31 22:30", 6)  # final scored interval ends at local 00:00
    replay.config["xbid"].update(planning_horizon_policy="trading_window", terminal_soc_policy="midnight_in_trading_window")
    replay.xbid = XbidControl(replay)
    replay._forecast = lambda at, starts, role, causal: (np.ones(len(starts)), {})
    replay.xbid.pool.open_products = lambda at, starts: list(starts[-1:])
    def solve(inputs, solver):
        assert len(inputs.grid.starts) == 5
        assert inputs.soft_target_boundary_index == 5
        assert inputs.grid.ends[-1] == replay.grid.ends[-1]
        return SimpleNamespace(plan=None, status="synthetic_no_order", diagnostics={})
    monkeypatch.setattr("bess_pv_trading.simulation.xbid_control.solve_mpc", solve)
    replay.xbid.correct(0, replay.starts[0])
    assert replay.xbid.decisions[-1]["soft_target_applied"]
    replay.xbid.correct(5, replay.starts[5])
    assert replay.xbid.decisions[-1]["status"] == "no_open_products"
    assert not replay.xbid.decisions[-1]["soft_target_applied"]


def test_short_adviser_excludes_later_provisional_ida3_and_legacy_reproduces_it(monkeypatch):
    replay = make_replay("2026-07-03 09:00", 60)
    at = replay.starts[0]
    day = replay.days[0]
    replay.submitted[day]["IDA2"] = {}
    replay.daily[day]["schedule"] = [SimpleNamespace(auction="IDA3", available=True,
        submission_at=at + timedelta(minutes=45), eligible_intervals=tuple(range(12, 60)))]
    replay.plan_snapshots = {day: {"IDA2": [dict(interval_id=key, optimizer_cutoff_utc=at.isoformat(),
        planned_trade_IDA3_mwh=.1) for key in replay.grid.interval_ids]}}
    replay._forecast = lambda cutoff, starts, role, causal: (np.ones(len(starts)), {})

    def solve(inputs, solver):
        return SimpleNamespace(plan=None, status="synthetic_no_order", diagnostics={})
    monkeypatch.setattr("bess_pv_trading.simulation.xbid_control.solve_mpc", solve)
    replay.xbid.correct(0, at)
    historical = replay.xbid.decisions[-1]
    assert historical["provisional_ida3_products"] == 48
    assert historical["horizon_intervals"] == historical["soft_target_boundary_index"] == 59
    assert historical["planning_horizon_policy"] == "legacy_remainder_of_day"
    assert historical["terminal_soc_policy"] == "legacy_horizon_end"
    replay.config["xbid"].update(planning_horizon_policy="trading_window", terminal_soc_policy="midnight_in_trading_window")
    replay.xbid = XbidControl(replay)
    replay.xbid.correct(0, at)
    short = replay.xbid.decisions[-1]
    assert short["provisional_ida3_products"] == 0
    assert short["horizon_intervals"] == 8
    assert not short["soft_target_applied"]
