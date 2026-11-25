"""Grid-based intrinsic DP with linked hourly and quarter-hour orders."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from ..simulation.xbid_market import LOT_MWH, QUARTERS_PER_HOUR
from .xbid_intrinsic import (_inventory_cost, _objective, _orders, _sweep_orders,
                            _validate_intrinsic_inputs, tracker_step)
from .xbid_tracker import TrackerResult, _replay_plan


def solve_mixed_product_intrinsic(inputs, buys, sells, hour_ladders, lot_bounds, *, fee, weight, energy_grid_points):
    """Choose an hourly signed lot once, then carry it through four DP stages.

    The bound on every constituent quarter applies to the combined position.
    Hourly prices apply to the full delivery energy and fees to gross volume.
    """
    started = perf_counter()
    _validate_intrinsic_inputs(inputs, buys, sells, fee)
    count = len(inputs.grid.starts)
    lower, upper = np.asarray(lot_bounds, dtype=int)
    if (lower.shape != (count,) or upper.shape != (count,) or np.any(lower > 0) or np.any(upper < 0)
            or any(j < 0 or j + QUARTERS_PER_HOUR > count or inputs.grid.starts[j].minute != 0 for j in hour_ladders)
            or not isinstance(energy_grid_points, (int, np.integer)) or energy_grid_points < 2):
        raise ValueError("Mixed-product DP requires complete hours, valid lot bounds and at least two SOC knots")

    # Split the horizon into full hours with eligible depth and the remaining individual quarters.
    blocks = []
    j = 0
    while j < count:
        end = j + (QUARTERS_PER_HOUR if j in hour_ladders else 1)
        if j in hour_ladders:
            hour_buys, hour_sells = hour_ladders[j]
            lots, cash = _sweep_orders(hour_buys, hour_sells, -max(lower[j:end]), min(upper[j:end]))
            cash = (cash - fee * LOT_MWH * np.abs(lots)) * QUARTERS_PER_HOUR
        else:
            lots, cash = np.zeros(1, dtype=int), np.zeros(1)
        blocks.append((j, end, lots, cash))
        j = end

    baseline = _replay_plan(inputs, np.zeros(count, dtype=int))
    reference = np.abs(baseline.imbalance_mwh).sum()
    baseline_value = _objective(inputs, baseline, 0., fee)
    battery = inputs.plant.battery
    grid = np.linspace(battery.energy_min_mwh, battery.maximum_energy, energy_grid_points)
    knots = [np.unique(np.append(grid, e)) for e in baseline.energy_mwh]
    quarter_orders = [_orders(inputs, j, buys[j], sells[j]) for j in range(count)]
    tolerance = 1e-8
    lo = np.minimum(baseline.imbalance_mwh, 0.) - tolerance
    hi = np.maximum(baseline.imbalance_mwh, 0.) + tolerance

    def candidates(j, energy, hour_lots, continuation):
        """Evaluate all quarter-hour choices conditional on a fixed hourly order."""
        quarter_lots, quarter_cash = quarter_orders[j]
        signed = hour_lots[:, None, None] + quarter_lots[None, None, :]
        target = inputs.planning_position_mwh[j] + signed * LOT_MWH
        ending, exchange, throughput = tracker_step(inputs, j, energy[None, :, None], target)
        error = exchange - target
        anchor = baseline.energy_mwh[j + 1]
        ending = np.where(np.abs(ending - anchor) <= 1e-12, anchor, ending)
        with np.errstate(invalid="ignore"):
            downstream = np.stack([np.interp(states, knots[j + 1], future)
                                   for states, future in zip(ending, continuation)])
        quarter_net = quarter_cash - fee * LOT_MWH * np.abs(quarter_lots)
        value = (quarter_net + downstream - inputs.degradation.cost_eur_per_mwh_throughput * throughput
                 - inputs.import_fee_eur_per_mwh * np.maximum(-exchange, 0.)
                 + weight * (abs(baseline.imbalance_mwh[j]) - np.abs(error)))
        feasible = (signed >= lower[j]) & (signed <= upper[j]) & (error >= lo[j]) & (error <= hi[j])
        return np.where(feasible & np.isfinite(downstream), value, -np.inf), ending

    # Interpolate conditional values inside each hour, releasing the hourly decision at its first quarter.
    future = -_inventory_cost(inputs, count, knots[count])
    continuations = [None] * count
    for start, end, hour_lots, hour_cash in reversed(blocks):
        inside_hour = np.broadcast_to(future, (len(hour_lots), len(future)))
        for j in reversed(range(start, end)):
            continuations[j] = inside_hour
            scores, _ = candidates(j, knots[j], hour_lots, inside_hour)
            inside_hour = scores.max(axis=2) - _inventory_cost(inputs, j, knots[j])
        future = (inside_hour + hour_cash[:, None]).max(axis=0)

    # Recover all orders using the actual forward SOC. The chosen hourly lot index stays fixed in its block.
    energy = np.array([inputs.state.energy_mwh])
    quarter_selected, hour_selected = np.zeros(count, dtype=int), np.zeros(count, dtype=int)
    cash = 0.
    valid = True
    for start, end, hour_lots, hour_cash in blocks:
        scores, ending = candidates(start, energy, hour_lots, continuations[start])
        scores = scores + hour_cash[:, None, None]
        hour_choice, _, quarter_choice = np.unravel_index(np.argmax(scores), scores.shape)
        if not np.isfinite(scores[hour_choice, 0, quarter_choice]):
            valid = False
            break
        hour = hour_lots[hour_choice]
        hour_selected[start] = hour
        cash += hour_cash[hour_choice] + fee * LOT_MWH * abs(hour) * (end - start)
        for j in range(start, end):
            if j > start:
                conditional = continuations[j][hour_choice:hour_choice + 1]
                scores, ending = candidates(j, energy, np.array([hour]), conditional)
                quarter_choice = int(np.argmax(scores[0, 0]))
                if not np.isfinite(scores[0, 0, quarter_choice]):
                    valid = False
                    break
            else:
                ending = ending[hour_choice:hour_choice + 1]
            quarter_lots, quarter_prices = quarter_orders[j]
            quarter_selected[j] = quarter_lots[quarter_choice]
            cash += quarter_prices[quarter_choice]
            energy = ending[0, :, quarter_choice]
        if not valid:
            break

    # Replay the combined physical target and charge fees on both native orders, including offsetting lots.
    plan, value = baseline, baseline_value
    backed = valid
    if valid:
        combined = quarter_selected.copy()
        for start, end, _, _ in blocks:
            combined[start:end] += hour_selected[start]
        gross = LOT_MWH * (np.abs(quarter_selected).sum() + QUARTERS_PER_HOUR * np.abs(hour_selected).sum())
        candidate = replace(_replay_plan(inputs, combined), gross_trade_mwh=float(gross),
                            quarter_hour_signed_lots=quarter_selected, hourly_signed_lots=hour_selected)
        error = candidate.imbalance_mwh
        backed = bool(np.all((error >= lo) & (error <= hi)) and np.all((combined >= lower) & (combined <= upper)))
        value = _objective(inputs, candidate, cash, fee) + weight * (reference - np.abs(error).sum())
        if backed and value > baseline_value + tolerance:
            plan = candidate
    if plan is baseline:
        value, cash = baseline_value, 0.
    return TrackerResult("rolling_intrinsic_mixed_product_dp", plan, {
        "runtime_seconds": perf_counter() - started, "energy_grid_points": energy_grid_points,
        "projected_xbid_cash_eur": float(cash), "net_plan_value_eur": float(value),
        "zero_trade_plan_value_eur": float(baseline_value), "forward_path_feasible": bool(valid),
        "within_no_order_imbalance_envelope": bool(backed), "no_order_absolute_imbalance_mwh": float(reference),
        "forecast_absolute_imbalance_mwh": float(np.abs(plan.imbalance_mwh).sum()),
    })
