"""A zero-liquidity advisory runs full event, checkpoint, reporting and settlement paths."""

from copy import deepcopy
import json

import duckdb
import pandas as pd
import pytest

from test_continuous import continuous_config
from test_realtime_continuous import mpc_prepared
from bess_pv_trading.simulation.continuous import ContinuousReplay


@pytest.mark.parametrize("short_adviser", [False, True])
def test_zero_liquidity_replay_matches_greedy_and_resumes(tmp_path, continuous_config, short_adviser):
    config = continuous_config
    config["execution"]["dispatch_policy"] = "track_committed_grid"
    config["realtime_mpc"] = {"first_interval_priority": "weighted", "first_interval_weight": 25,
                              "terminal_inventory_mode": "soft_target", "current_pv_information": "forecast"}
    prepared = mpc_prepared(config, one_day=True)
    auction_provider = prepared["forecast_provider"]
    def updated_provider(cutoff, starts):
        # A new forecast after DA submission generates executable surplus-sale requests.
        bundle = auction_provider(cutoff, starts)
        if cutoff >= prepared["full_grid"].starts[0]:
            daylight = pd.DatetimeIndex(starts).tz_convert("Europe/Rome").hour
            bundle.values.loc[(daylight >= 10) & (daylight < 15), "pv_ac_mw"] = 2.0
        return bundle

    prepared["forecast_provider"] = updated_provider
    path = tmp_path / "empty_market.duckdb"
    with duckdb.connect(str(path)) as connection:
        connection.execute("CREATE TABLE source_file_days(kind VARCHAR, file_day DATE)")
        connection.execute("INSERT INTO source_file_days VALUES ('electricity', ?)", [prepared["days"][0]])
        connection.execute("""CREATE TABLE xbid_accepted_offers(delivery_day DATE, product_code VARCHAR,
            product_start_utc TIMESTAMPTZ, event_time_utc TIMESTAMPTZ, market VARCHAR,
            price_eur_per_mwh DOUBLE, quantity DOUBLE, side VARCHAR, offer_id VARCHAR, source_id VARCHAR)""")
    for row in prepared["days_data"].values():
        row["schedule"] = tuple(auction for auction in row["schedule"] if auction.auction == "DA")
    baseline = ContinuousReplay(config, prepared, "integrated", tmp_path / "baseline")
    plain = baseline.run()
    with_xbid = deepcopy(config)
    with_xbid["xbid"] = {"enabled": True, "seed": 72, "horizon_minutes": 120, "database": str(path)}
    if short_adviser:
        with_xbid["xbid"].update(planning_horizon_policy="trading_window",
                                 terminal_soc_policy="midnight_in_trading_window")
    directory = tmp_path / "advisory"
    treated = ContinuousReplay(with_xbid, prepared, "integrated", directory)
    active = treated.run()
    if short_adviser:
        decisions = pd.read_csv(directory / "csv/xbid_decisions.csv")
        solved = decisions[decisions.has_plan.eq(True)]
        assert solved.soft_target_applied.any() and not solved.soft_target_applied.all()
        assert solved.horizon_intervals.between(1, 8).all()
        applied = solved[solved.soft_target_applied]
        assert (pd.to_datetime(applied.soft_target_boundary_utc) == pd.to_datetime(applied.next_midnight_utc)).all()
        assert (applied.soft_target_cost_eur - 50 * (
            applied.soft_target_forecast_energy_mwh - applied.soft_target_energy_mwh).abs()).abs().max() < 1e-6
        assert solved.loc[~solved.soft_target_applied, "soft_target_cost_eur"].eq(0).all()
    orders = pd.read_csv(directory / "csv/xbid_requests.csv")
    assert len(orders) and orders.filled_mwh.eq(0).all()
    assert orders.requested_mwh.abs().max() > 0
    assert baseline.market == treated.market
    assert plain["net_profit_eur"] == pytest.approx(active["net_profit_eur"])
    assert baseline.state == treated.state
    assert baseline.records == treated.records
    assert not treated.xbid.fills
    assert treated.xbid.pool.fingerprint == json.loads((directory / "json/replay_identity.json").read_text())["xbid_fingerprint"]

    restored = ContinuousReplay(with_xbid, prepared, "integrated", directory, resume=True)
    assert len(restored.xbid.requests) == len(orders)
    resumed = restored.run()
    assert resumed["net_profit_eur"] == pytest.approx(active["net_profit_eur"])
    assert restored.market == treated.market

    # Add one historical opposing leg just before a known nonzero request. No earlier
    # decision can see it. With one lot the effect remains independently reconcilable.
    from bess_pv_trading.simulation.xbid_market import market_phase
    for order in orders.loc[orders.requested_mwh.ne(0)].itertuples():
        at = pd.Timestamp(order.cutoff_utc)
        start = pd.Timestamp(order.delivery_start_utc)
        phase = market_phase(at, start)
        earlier = at - pd.Timedelta(seconds=1)
        if earlier >= phase[1]:
            break
    else:
        pytest.fail("The synthetic revised forecast generated no active-phase counterparty")
    day = prepared["days"][0]
    product_code = day.replace("-", "") + "-H1-QH1-NORD"
    side = "buy" if order.requested_mwh > 0 else "sell"
    with duckdb.connect(str(path)) as connection:
        connection.execute("INSERT INTO xbid_accepted_offers VALUES (?, ?, ?, ?, 'MI-XBID', 42, 0.1, ?, 'A', 's.zip')",
                           [day, product_code, start, earlier, side])
    with pytest.raises(ValueError, match="different configuration, inputs or policy"):
        ContinuousReplay(with_xbid, prepared, "integrated", directory, resume=True)
    directory = tmp_path / "one-lot"
    one_lot = ContinuousReplay(with_xbid, prepared, "integrated", directory)
    one_lot.run()
    filled, = one_lot.xbid.fills
    quantity = filled["signed_mwh"]
    assert abs(quantity) == pytest.approx(.025)
    assert filled["cutoff_utc"] == order.cutoff_utc
    dispatch = pd.read_csv(directory / "csv/realized_dispatch.csv").set_index("interval_id")
    product = dispatch.loc[order.interval_id]
    assert product.xbid_position_mwh == pytest.approx(quantity)
    assert product.xbid_cashflow_eur == pytest.approx(42 * quantity)
    assert product.net_position_mwh == pytest.approx(product.auction_position_mwh + quantity)
    assert product.grid_target_mw == pytest.approx(product.net_position_mwh / .25)
    assert product.imbalance_mwh == pytest.approx(product.grid_mw * .25 - product.net_position_mwh)
    assert product.xbid_fee_eur == pytest.approx(abs(quantity) * .01)
    renewed = ContinuousReplay(with_xbid, prepared, "integrated", directory, resume=True)
    assert renewed.xbid.positions == one_lot.xbid.positions
    assert renewed.xbid.pool.checkpoint() == one_lot.xbid.pool.checkpoint()


def test_later_ida3_optimizes_with_previously_executed_xbid_product(tmp_path, continuous_config, monkeypatch):
    """An already matched adjustment enters a later auction's immutable opening position once."""
    from types import SimpleNamespace
    from bess_pv_trading.simulation.events import EventKind
    from bess_pv_trading.simulation.xbid_control import XbidControl

    config = continuous_config
    config["execution"]["dispatch_policy"] = "track_committed_grid"
    prepared = mpc_prepared(config, one_day=True)
    replay = ContinuousReplay(config, prepared, "integrated", tmp_path / "all-auctions")
    for event in replay.events:
        if event.kind == EventKind.AUCTION_SUBMISSION and event.payload.event.auction == "IDA3":
            break
        replay._handle(event)
    else:
        pytest.fail("Fixture must have an available IDA3")
    day = event.payload.delivery_day
    start = replay.daily[day]["grid"].starts[event.payload.event.eligible_intervals[0]]
    product = replay.daily[day]["grid"].interval_ids[event.payload.event.eligible_intervals[0]]
    prior = replay._position(product)
    quantity = .025 if prior + .025 <= replay.plant.poi_export_mw * .25 else -.025
    # Inject an acknowledged earlier fill to isolate the accounting boundary. The July
    # 2h lookahead and actual IDA3 calendar normally preclude overlap in this product.
    config["xbid"] = {"horizon_minutes": 120}
    config["realtime_mpc"] = {"current_pv_information": "forecast"}
    replay.prepared["xbid_market"] = SimpleNamespace(fork=lambda: None)
    replay.xbid = XbidControl(replay)
    earlier = event.at - pd.Timedelta(minutes=15)
    replay.xbid._book(earlier, start, product, dict(row_id="synthetic-earlier-fill", price_eur_per_mwh=33,
                         signed_mwh=quantity, cashflow_eur=33 * quantity))
    original = replay._planning_inputs
    def check_opening_position(instance, cutoff):
        inputs, diagnostics = original(instance, cutoff)
        t = inputs.grid.interval_ids.index(product)
        fixed = inputs.market.positions(inputs.grid)[t] + inputs.pending_position_mwh[t]
        assert fixed == pytest.approx(prior + quantity)
        assert len([trade for trade in inputs.market.accepted_trades if trade.auction == "XBID"]) == 1
        return inputs, diagnostics

    monkeypatch.setattr(replay, "_planning_inputs", check_opening_position)
    replay._handle(event)
    assert replay.solves[-1]["current_auction"] == "IDA3" and not replay.solves[-1]["fallback_applied"]
    expected = prior + quantity + replay.submitted[day]["IDA3"][product]
    assert replay._position(product) == pytest.approx(expected)
    assert -replay.plant.poi_import_mw * .25 - 1e-6 <= expected <= replay.plant.poi_export_mw * .25 + 1e-6
    assert replay._commands(product)[-1] * .25 == pytest.approx(expected)


def test_tracker_lot_books_three_hour_order_and_resumes(tmp_path, continuous_config):
    """A historical phase-II lot for noon can clear at 09:30 under the new forward window."""

    config = continuous_config
    config["execution"]["dispatch_policy"] = "track_committed_grid"
    config["realtime_mpc"] = {
        "current_pv_information": "forecast", "planning_objective": "imbalance_and_costs",
        "planning_imbalance_penalty_eur_per_mwh": 500., "first_interval_priority": "none",
        "first_interval_weight": 1., "terminal_inventory_mode": "soft_target",
        "terminal_soc_target_percent": 50., "terminal_inventory_penalty_eur_per_mwh": 50.,
    }
    prepared = mpc_prepared(config, one_day=True)
    previous_forecast = prepared["forecast_provider"]
    for daily in prepared["days_data"].values():
        daily["schedule"] = tuple(event for event in daily["schedule"] if event.auction == "DA")
    day = prepared["days"][0]
    noon = pd.Timestamp(day, tz="Europe/Rome") + pd.Timedelta(hours=12)
    at = noon - pd.Timedelta(minutes=150)

    def forecast(cutoff, starts):
        bundle = previous_forecast(cutoff, starts)
        if cutoff >= at:
            hours = pd.DatetimeIndex(starts).tz_convert("Europe/Rome").hour
            bundle.values.loc[(hours >= 10) & (hours < 15), "pv_ac_mw"] = 2.
        return bundle

    prepared["forecast_provider"] = forecast
    db = tmp_path / "one_lot.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE TABLE source_file_days(kind VARCHAR, file_day DATE)")
        conn.execute("INSERT INTO source_file_days VALUES ('electricity', ?)", [day])
        conn.execute("""CREATE TABLE xbid_accepted_offers(delivery_day DATE, product_code VARCHAR,
            product_start_utc TIMESTAMPTZ, event_time_utc TIMESTAMPTZ, market VARCHAR,
            price_eur_per_mwh DOUBLE, quantity DOUBLE, side VARCHAR, offer_id VARCHAR, source_id VARCHAR)""")
        conn.execute("""INSERT INTO xbid_accepted_offers VALUES (?, ?, ?, ?, 'MI-XBID', 42,
            0.1, 'buy', 'noon-lot', 'source')""",
            [day, day.replace("-", "") + "-H13-QH49-NORD", noon, at - pd.Timedelta(seconds=1)])
    config["xbid"] = dict(enabled=True, adviser_policy="tracker_lot_milp", database=str(db), seed=43,
                          horizon_minutes=180, planning_horizon_policy="legacy_remainder_of_day",
                          terminal_soc_policy="legacy_horizon_end")
    destination = tmp_path / "tracker"
    live = ContinuousReplay(config, prepared, "integrated", destination)
    metrics = live.run()
    fill, = live.xbid.fills
    assert pd.Timestamp(fill["cutoff_utc"]) == at
    assert fill["signed_mwh"] == pytest.approx(.025)
    assert fill["cashflow_eur"] == pytest.approx(.025 * 42)
    record = live.records[fill["interval_id"]]
    assert record["grid_target_mw"] * .25 == pytest.approx(record["net_position_mwh"])
    resumed = ContinuousReplay(config, prepared, "integrated", destination, resume=True)
    assert resumed.run()["net_profit_eur"] == pytest.approx(metrics["net_profit_eur"])
    assert resumed.xbid.pool.checkpoint() == live.xbid.pool.checkpoint()
