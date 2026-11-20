"""Verify auction publication and the XBID planning credit independently."""
from dataclasses import asdict, replace
from datetime import timedelta

import numpy as np
import pytest

from bess_pv_trading.domain import BatteryParameters, DABidSettings, InformationNode, SolverSettings
from bess_pv_trading.optimization import build_model, solve_model, validate_solution
from bess_pv_trading.optimization.model import SolverUnavailableError
from bess_pv_trading.optimization.validation import evaluate_components
from bess_pv_trading.simulation.da_contingent_replay import simulated_awards
from bess_pv_trading.transaction_fees import TransactionFeeSettings
from test_optimization_contracts import example_inputs


def _inputs(*, intervals=1, hours=1.0, soc_constraint="pathwise", contingent=True,
            fees=0.0, profit_cvar_weight=0.2, auction="DA"):
    """Two price outcomes are observed before any battery action."""
    prices = np.array([[-20.0] * intervals, [100.0] * intervals])
    battery = BatteryParameters(1.0, 1.0, converter_charge_efficiency=1, converter_discharge_efficiency=1)
    inputs = example_inputs(prices, pv=np.zeros_like(prices), battery=battery, hours=hours,
                            auctions={auction: prices}, start="2026-01-02T12:00:00+00:00")
    root, *leaves = inputs.tree.nodes
    clearing = tuple(InformationNode(f"known{s}", root.node_id, inputs.grid.starts[0] - timedelta(minutes=30),
                                    0.5, observations=(f"auction:{auction}",)) for s in range(2))
    tree = replace(inputs.tree,
        nodes=(root, *clearing, *(replace(leaf, parent_id=node.node_id, conditional_probability=1.0)
                                  for leaf, node in zip(leaves, clearing))),
        control_nodes=tuple((node.node_id,) * intervals for node in clearing))
    settings = DABidSettings(((4000.0,),) * intervals, ((-500.0, 50.0),) * intervals)
    return replace(inputs, tree=tree, state=replace(inputs.state, energy_mwh=0.5),
        plant=replace(inputs.plant, poi_import_mw=1.0, poi_export_mw=1.0),
        optimize_imbalances=False, terminal_target_mwh=None,
        native_interval_minutes_by_auction={auction: 60},
        soc_constraint=soc_constraint, profit_cvar_weight=profit_cvar_weight,
        transaction_fees=TransactionFeeSettings(mode="flat", flat_eur_per_mwh=fees),
        auction_submission_times={auction: root.cutoff},
        **{f"{auction.lower()}_bid_settings": settings if contingent else None})


def _solve(inputs):
    try:
        built = build_model(inputs)
    except SolverUnavailableError as error:
        pytest.skip(str(error))
    try:
        result = solve_model(built, SolverSettings(threads=1))
    finally:
        built.model.dispose()
    assert result.has_incumbent, result.message
    validation = validate_solution(inputs, result)
    assert validation.valid, validation.violations
    return result


@pytest.mark.parametrize("auction", ["DA", "IDA1", "IDA2", "IDA3"])
def test_clearing_each_shared_offer_matches_solver_awards(auction):
    inputs = _inputs(auction=auction)
    result = _solve(inputs)
    product, = inputs.grid.interval_ids
    steps = [asdict(step) for step in getattr(result, f"{auction.lower()}_bid_steps")]
    for scenario, clearing in enumerate((-20.0, 100.0)):
        awarded, _, _ = simulated_awards(steps, {product: clearing}, 1.)
        assert awarded[product] == pytest.approx(result.arrays[f"{auction.lower()}_awarded_mwh"][scenario, 0])
    np.testing.assert_allclose(result.arrays[f"{auction.lower()}_awarded_mwh"], [[0.], [.5]])


def test_correction_value_is_capped_by_physical_mismatch_and_liquidity():
    base = replace(_inputs(contingent=False), optimize_imbalances=True, imbalance_penalty_eur_per_mwh=100.)
    profile = (((.5, .1, 30.), (.25, .4, 40.)),)
    inputs = replace(base, xbid_continuation=profile)
    result = _solve(inputs)
    arrays = dict(result.arrays, grid_mw=np.array([[.3], [-.2]]), net_position_mwh=np.zeros((2, 1)))
    values = evaluate_components(inputs, arrays, result.trades)
    prices = inputs.scenarios.imbalance_prices_eur_per_mwh[:, 0]
    np.testing.assert_allclose(values["imbalance_penalty"],
        [30 - .5 * .1 * max(0, 100 + 30 - prices[0]), 20 - .25 * .2 * max(0, 100 - 40 + prices[1])])
    with pytest.raises(ValueError, match="exclusive imbalance"):
        build_model(inputs, continuous_imbalance=True)
    with pytest.raises(ValueError, match="Invalid XBID"):
        replace(base, xbid_continuation=(((1.1, .1, 30.), (.25, .4, 40.)),))


def test_intervening_xbid_fill_can_precede_booking_a_submitted_offer():
    from datetime import datetime, timezone
    from bess_pv_trading.transaction_fees import account_trade_fees

    tariff = TransactionFeeSettings(mode="flat", flat_eur_per_mwh=2.)
    submit, match, publish = [datetime(2026, 1, 2, hour, tzinfo=timezone.utc) for hour in (10, 11, 12)]
    fill = dict(auction="XBID", submission_time=match, trade_id="fill", quantity_mwh=-.025)
    award = dict(auction="DA", submission_time=submit, fee_booking_time=publish, trade_id="offer", quantity_mwh=.1)
    state, _, _ = account_trade_fees(tariff, tariff.initial_state, [fill])
    final, _, _ = account_trade_fees(tariff, state, [award])
    checked, ledger, _ = account_trade_fees(tariff, tariff.initial_state, [award, fill])
    assert checked == final
    assert [row["trade_id"] for row in ledger] == ["fill", "offer"]
    assert ledger[-1]["submission_time"] == submit
    assert final.cumulative_fees_eur == pytest.approx(.25)


def test_planned_correction_uses_open_phase_on_both_sides_of_gate_change():
    import pandas as pd
    from bess_pv_trading.simulation.auction_step_policy import correction_opportunity
    from bess_pv_trading.simulation.xbid_market import market_phase

    for day, lead in [("2025-12-18", 75), ("2026-01-15", 45)]:
        product = pd.Timestamp(day + " 15:00", tz="Europe/Rome")
        cutoff = correction_opportunity(product, 180)
        assert cutoff == product - pd.Timedelta(minutes=lead)
        assert market_phase(cutoff, product)
        assert market_phase(cutoff + pd.Timedelta(minutes=15), product) is None
