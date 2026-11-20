"""Information and clearing for the price-curve bidding study."""

from __future__ import annotations

from collections import defaultdict
from math import isclose

import numpy as np
import pandas as pd

from ..domain import DABidSettings, InformationNode, InformationTree, ScenarioBundle
from ..optimization.da_bidding import da_step_fill


def da_bid_settings(settings, law):
    """Keep aggressive volume available on either side with four candidate prices."""
    floor = float(settings["floor"])
    cap = float(settings["cap"])
    buys = tuple(tuple(price for price in steps if price > floor) for steps in law.steps_eur_per_mwh)
    sells = tuple(tuple(price for price in steps if price < cap) for steps in law.steps_eur_per_mwh)
    return DABidSettings(buys, sells, float(settings["marginal_fill_fraction"]))


def _auction_price_pv_tree(current_auction, grid, schedule, cutoff, future_prices, law,
                           pv, pv_ids, pv_weights, imbalance_price):
    """Branch on the current auction's clearing curve, leaving PV uncertainty unresolved.

    Later IDA submissions and battery controls can depend on the published curve.
    Curtailment uses the same immediate PV feedback convention as shared
    dispatch, independently within each known price history.
    """
    current = next(event for event in schedule if event.auction == current_auction)
    auction_slug = current_auction.lower()
    observation = f"auction:{current_auction}"
    root = InformationNode("root", None, cutoff.to_pydatetime())
    nodes, leaves, controls, curtailment = [root], [], [], []
    owners = {event.auction: [] for event in schedule}
    scenarios, weights, pv_rows, clearing_prices = [], [], [], []
    unique = defaultdict(float)
    for prices, mass in zip(law.prices_eur_per_mwh, law.probabilities):
        unique[tuple(prices)] += float(mass)
    intervals = len(grid.interval_ids)
    for index, (curve, price_mass) in enumerate(unique.items()):
        price_node = f"{auction_slug}_price_{index}"
        nodes.append(InformationNode(price_node, root.node_id, current.results_at.to_pydatetime(), price_mass,
            observations=(observation,), observation_available_at={observation: current.results_at.to_pydatetime()}))
        for pv_index, (values, pv_id, pv_mass) in enumerate(zip(pv, pv_ids, pv_weights)):
            leaf = f"{price_node}_pv_{pv_index}"
            nodes.append(InformationNode(leaf, price_node, grid.ends[0], float(pv_mass)))
            leaves.append(leaf)
            scenarios.append(f"{price_node}/{pv_id}")
            weights.append(price_mass * float(pv_mass))
            pv_rows.append(values)
            clearing_prices.append(curve)
            controls.append((price_node,) * intervals)
            curtailment.append((leaf,) * intervals)
            for auction, bid_nodes in owners.items():
                bid_nodes.append(root.node_id if auction == current_auction else price_node)
    count = len(leaves)
    prices = {current_auction: np.asarray(clearing_prices)}
    prices.update({auction: np.broadcast_to(future_prices[auction], (count, intervals)).copy()
        for auction in owners if auction != current_auction})
    convention = f"published_{auction_slug}_adaptation_and_observed_pv_curtailment"
    bundle = ScenarioBundle(tuple(scenarios), np.asarray(weights), np.asarray(pv_rows), prices,
        np.broadcast_to(imbalance_price, (count, intervals)).copy(), origin=f"chronos_{auction_slug}_price_x_eligible_pv",
        provenance={"pv_recourse_equal_observation": True, "execution_convention": convention,
            "price_branches": len(unique), "pv_members": len(pv_ids), "pv_price_dependence": "independent",
            "future_ida_prices": f"point_forecasts_at_{auction_slug}"})
    tree = InformationTree(tuple(nodes), tuple(leaves), {auction: tuple(bids) for auction, bids in owners.items()},
        tuple(controls), tuple(curtailment), execution_convention=convention)
    return bundle, tree


def simulated_awards(steps, prices, marginal_fill_fraction):
    """Determine signed awards and marginal exposure from the submitted curve."""
    quantities = dict.fromkeys(prices, 0.0)
    marginal = dict.fromkeys(prices, 0.0)
    gross_marginal = dict.fromkeys(prices, 0.0)
    for step in steps:
        interval = step["product_id"]
        limit = step["price_eur_per_mwh"]
        price = prices[interval]
        magnitude = step["quantity_mwh"]
        signed = magnitude if step["side"] == "sell" else -magnitude
        quantities[interval] += signed * da_step_fill(step["side"], limit, price, marginal_fill_fraction)
        if isclose(price, limit, rel_tol=0.0, abs_tol=1e-9):
            marginal[interval] += signed
            gross_marginal[interval] += magnitude
    return quantities, marginal, gross_marginal
