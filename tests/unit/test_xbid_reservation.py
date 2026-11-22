"""Exercise physical opportunity costs, gate vintage and reserved connection headroom."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bess_pv_trading.simulation.xbid_reservation import ReservationForecasts, correction_plan
from bess_pv_trading.transaction_fees import TransactionFeeSettings
from test_xbid_control import make_replay
from test_xbid_tracker_solver import inputs


def test_residual_sale_releases_pv_spill_and_accounts_for_the_value_of_stored_solar():
    case = inputs([1.0], [0.0], energy=1., loss=0.)
    quotes = np.array([[40., 80., 120.]])
    pool = SimpleNamespace(price_ladder=lambda *args, max_lots: [(20., max_lots)])
    fees = TransactionFeeSettings(mode="flat", flat_eur_per_mwh=1)
    def choose(energy):
        return correction_plan(case, 0, energy, quotes, (-.1, .3), pool, fees, fees.initial_state)
    # At full SOC the alternative is curtailment, so sales generate cash. With
    # spare capacity, storing this PV is worth more than selling at the same price.
    assert choose(1.)[2:] == pytest.approx((10, 10, 1., 20., 4.75))
    assert choose(0.)[2] == 0


def test_residual_purchase_wins_when_buying_cheaper_than_uncovered_shortfall():
    case = inputs([0.], [.1], energy=0., loss=0.)
    quotes = np.array([[40., 60., 100.]])
    pool = SimpleNamespace(price_ladder=lambda *args, max_lots: [(60., 1), (150., max_lots - 1)])
    fees = TransactionFeeSettings(mode="flat", flat_eur_per_mwh=2.)
    desired, _, lots, available, average_limit, price, gain = correction_plan(
        case, 0, 0., quotes, (-.15, .2), pool, fees, fees.initial_state)
    assert (desired, lots, available, average_limit, price, gain) == pytest.approx((-.1, -1, 4, 98., 60., .95))


def test_chronos_reservation_uses_only_latest_issued_own_gate_for_each_product():
    start = pd.Timestamp("2026-07-01T10:00Z")
    first, later = start - pd.Timedelta(hours=20), start - pd.Timedelta(hours=4)
    curves = {}
    for gate, issue, level in (("DA", first, 0), ("IDA1", later, 100)):
        curves[(start.date(), gate, issue)] = SimpleNamespace(gate=gate, starts=[start],
            quantiles=np.array([[10., 15., 20.]]) + level)
    provider = SimpleNamespace(levels=(.2,.5,.8), curves=curves, provenance={"kind":"chronos2_gate_database"})
    daily = {str(start.date()): {"schedule": [SimpleNamespace(auction=key) for key in ("DA", "IDA1")]}}
    forecasts = ReservationForecasts(provider, daily)
    assert forecasts.at(later - pd.Timedelta(seconds=1), [start])[0] == (first, "DA", (10., 15., 20.))
    assert forecasts.at(later, [start])[0] == (later, "IDA1", (110., 115., 120.))
    with pytest.raises(ValueError, match="No issued"):
        forecasts.at(first - pd.Timedelta(seconds=1), [start])


def test_k25_reserves_both_pending_curve_extremes_and_releases_on_publication():
    replay = make_replay()
    product = replay.grid.interval_ids[1]
    day = replay.day_for_product[product]
    replay.step_policy = True
    replay.offers = {day: {"DA": [{"product_id": product, "side": "sell", "quantity_mwh": .1}],
                          "IDA1": [{"product_id": product, "side": "buy", "quantity_mwh": .2}]}}
    replay.known = {day: []}
    assert replay.xbid._order_bounds(product, .25, .1) == pytest.approx((-.4, .3))
    replay.known[day].append("DA")
    assert replay.xbid._order_bounds(product, .25, .1) == pytest.approx((-.4, .4))


@pytest.mark.parametrize(("policy", "clock", "expected_horizon"), [
    ("rolling_intrinsic_dp", "12:00", 14),
    ("forecast_reservation", "12:15", 13),
])
def test_new_advisers_book_visible_quote_on_their_own_clock(tmp_path, policy, clock, expected_horizon):
    from test_xbid_market import make_pool
    from bess_pv_trading.simulation.xbid_control import XbidControl

    replay = make_replay(start=f"2026-07-01 {clock}", periods=expected_horizon + 1)
    cutoff = replay.starts[0]
    replay.config["xbid"].update(adviser_policy=policy, execution_priority="best_price", depth_decay="linear_60min")
    replay.prepared["xbid_market"] = make_pool(tmp_path)
    replay._forecast = lambda at, starts, role, causal: (np.full(len(starts), 2.0), {})
    if policy == "forecast_reservation":
        first = cutoff - pd.Timedelta(hours=20)
        day = replay.days[0]
        replay.daily[day]["schedule"] = [SimpleNamespace(auction="DA")]
        curve = SimpleNamespace(gate="DA", starts=replay.starts, quantiles=np.zeros((len(replay.starts), 3)))
        replay.prepared["energy_price_provider"] = SimpleNamespace(levels=(.2,.5,.8),
            curves={(pd.Timestamp(day).date(), "DA", first): curve}, provenance={"kind": "chronos2_gate_database"})
    replay.xbid = XbidControl(replay)
    replay.xbid.correct(0, cutoff)
    assert replay.xbid.decisions[0]["horizon_intervals"] == expected_horizon
    assert replay.xbid.fills
    target = pd.Timestamp("2026-07-01 14:15", tz="Europe/Rome")
    assert all(pd.Timestamp(fill["delivery_start_utc"]) == target for fill in replay.xbid.fills)
    assert all(pd.Timestamp(fill["event_time_utc"]) < cutoff for fill in replay.xbid.fills)
    if policy == "rolling_intrinsic_dp":
        assert target - cutoff > pd.Timedelta(hours=2)
    else:
        assert target - cutoff == pd.Timedelta(hours=2)
        assert replay.xbid.requests[-1]["chronos_gate"] == "DA"
