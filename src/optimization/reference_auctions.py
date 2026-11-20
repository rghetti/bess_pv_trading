"""Price-taking deterministic rescheduling references on the Italian auction calendar."""

import numpy as np

from .market_regime import configured_auction_product_groups, ordered_auctions


def forecast_increments(inputs, auction, committed):
    """Move the current native product toward mean available PV, within all POI limits."""
    duration = inputs.grid.delta_hours
    lower = -inputs.plant.poi_import_mw * duration
    upper = inputs.plant.poi_export_mw * duration
    desired = np.minimum(inputs.scenarios.pv_ac_mw[0] * duration, upper) - committed
    lo, hi = np.maximum(lower, lower - committed), np.minimum(upper, upper - committed)
    increments = np.clip(desired, lo, hi)
    # Native orders use the same MW throughout the product. Clip once to shared headroom.
    for group in configured_auction_product_groups(inputs.grid, auction,
            inputs.native_interval_minutes_by_auction.get(auction), inputs.market_timezone):
        eligible = [t for t in group if inputs.auction_eligibility[auction][t]]
        if eligible:
            mw = np.clip(desired[eligible].sum() / duration[eligible].sum(),
                         max(lo[eligible] / duration[eligible]), min(hi[eligible] / duration[eligible]))
            increments[eligible] = mw * duration[eligible]
    return increments


def reference_trading(model, inputs, gp, policy):
    """Write the RSM cumulative nomination recursion independently of the integrated trade model.

    RSM-1 receives the current auction only. RSM-2 optimizes across all remaining
    sessions but only the order at the current gate becomes binding in replay.
    Both receive one point trajectory and use the shared physical and fee model.
    """
    auctions = ordered_auctions(inputs)
    if policy not in {"forecast_nomination", "rsm1", "rsm2"}:
        raise ValueError(f"Unknown reference auction policy {policy}")
    if len(inputs.scenarios.scenario_ids) != 1 or inputs.stepped_auction is not None:
        raise ValueError("Reference rescheduling requires point forecasts and price-taking orders")
    if policy != "rsm2" and len(auctions) != 1:
        raise ValueError("Current-gate rescheduling requires a single open auction")
    committed = inputs.market.positions(inputs.grid).copy()
    if inputs.pending_position_mwh is not None:
        committed += np.asarray(inputs.pending_position_mwh)
    increments = forecast_increments(inputs, auctions[0], committed) if policy == "forecast_nomination" else None
    trades, positions = {}, {}
    revenue = gp.LinExpr(0.0)
    for t, duration in enumerate(inputs.grid.delta_hours):
        lo, hi = -inputs.plant.poi_import_mw * duration, inputs.plant.poi_export_mw * duration
        previous = float(committed[t])
        # Position at one session is the opening position at the next session.
        for auction in auctions:
            if not inputs.auction_eligibility[auction][t]:
                continue
            node = inputs.tree.bid_nodes[auction][0]
            bid = model.addVar(lb=lo if increments is None else increments[t],
                               ub=hi if increments is None else increments[t], name=f"order[{auction},{t}]")
            nomination = model.addVar(lb=lo, ub=hi, name=f"nomination[{auction},{t}]")
            model.addConstr(nomination == previous + bid)
            revenue += float(inputs.scenarios.auction_prices_eur_per_mwh[auction][0, t]) * bid
            trades[auction, node, t] = bid
            previous = nomination
        final = model.addVar(lb=lo, ub=hi, name=f"final_nomination[{t}]")
        model.addConstr(final == previous)
        positions[0, t] = final
    return {"trades": trades, "positions": positions, "auction_revenue": {0: revenue}}
