"""Roll a storage-position DP over the currently visible Italian XBID execution proxy.

The Bellman time index is the delivery quarter. Every proposed trade in a solve
uses the same cutoff's book. A future solve receives new prints and positions.
"""
from time import perf_counter

import numpy as np

from ..simulation.xbid_market import LOT_MWH
from .xbid_tracker import TrackerResult, _replay_plan


def tracker_step(inputs, t, start_energy, position_mwh):
    """Broadcast the committed-grid delivery law, returning end SOC, grid and AC throughput in MWh."""
    # MpcInput checks quarter-hour duration for the full physical horizon.
    duration = 0.25
    plant = inputs.plant
    battery = plant.battery
    pv = inputs.pv_ac_mw[0, t] * duration
    retained = np.asarray(start_energy) * (1 - battery.self_discharge_per_hour) ** duration
    power_limit = battery.max_power_mw * duration
    charge_room = np.maximum(battery.maximum_energy - retained, 0.) / battery.eta_charge
    discharge_room = np.maximum(retained - battery.energy_min_mwh, 0.) * battery.eta_discharge
    surplus = pv - np.asarray(position_mwh)
    charge = np.minimum(np.maximum(surplus, 0.), np.minimum(power_limit, charge_room))
    discharge = np.minimum(np.maximum(-surplus, 0.), np.minimum(power_limit, discharge_room))
    spill = np.minimum(np.maximum(surplus - charge, 0.), pv)
    grid = pv - spill + discharge - charge
    # Physical protection reduces battery charging/import or battery discharging/export first.
    charge = charge - np.minimum(charge, np.maximum(-plant.poi_import_mw * duration - grid, 0.))
    discharge = discharge - np.minimum(discharge, np.maximum(grid - plant.poi_export_mw * duration, 0.))
    grid = np.clip(grid, -plant.poi_import_mw * duration, plant.poi_export_mw * duration)
    end = retained + battery.eta_charge * charge - discharge / battery.eta_discharge
    return end, grid, charge + discharge


def _depth_cash(ladder, limit, side):
    """Integrate best-price-first legs to the binding lot limit, preserving actual marginal prices."""
    remaining = limit
    blocks = []
    previous = -np.inf if side == "buy" else np.inf
    for price, lots in ladder:
        if not np.isfinite(price) or not isinstance(lots, (int, np.integer)) or lots < 0:
            raise ValueError("Invalid whole-lot XBID ladder")
        if (side == "buy" and price < previous) or (side == "sell" and price > previous):
            raise ValueError("XBID ladder must be in best-price-first execution order")
        previous = price
        taken = min(remaining, lots)
        if taken:
            blocks.append(np.full(taken, price * LOT_MWH))
        remaining -= taken
        if remaining == 0:
            break
    return np.cumsum(np.concatenate(blocks)) if blocks else np.empty(0)


def _sweep_orders(buys, sells, buy_room, sell_room):
    """Price each signed lot choice, putting the smallest volume first for ties."""
    buy_costs = _depth_cash(buys, buy_room, "buy")
    sell_revenues = _depth_cash(sells, sell_room, "sell")
    lots = np.arange(-len(buy_costs), len(sell_revenues) + 1)
    cash = np.concatenate((-buy_costs[::-1], [0.], sell_revenues))
    # On exact ties choose the action that consumes the fewest lots.
    order = np.argsort(np.abs(lots), kind="stable")
    return lots[order], cash[order]


def _orders(inputs, t, buys, sells):
    """Express each quarter-hour order as incremental cash against the current stack."""
    base = inputs.committed_mwh[t]
    h = 0.25
    buy_room = max(0, int(np.floor((base + h * inputs.plant.poi_import_mw) / LOT_MWH + 1e-9)))
    sell_room = max(0, int(np.floor((h * inputs.plant.poi_export_mw - base) / LOT_MWH + 1e-9)))
    return _sweep_orders(buys, sells, buy_room, sell_room)


def _inventory_cost(inputs, boundary, energy):
    if inputs.settings.terminal_inventory_mode == "soft_target" and boundary == inputs.inventory_cost_index:
        target = inputs.plant.battery.capacity_mwh * inputs.settings.terminal_soc_target_percent / 100
        return inputs.settings.terminal_inventory_penalty_eur_per_mwh * np.abs(energy - target)
    return np.zeros_like(energy)


def _objective(inputs, plan, gross_cash, fee):
    imports = np.maximum(-plan.grid_mw, 0.) @ inputs.grid.delta_hours
    return (gross_cash - fee * plan.gross_trade_mwh - inputs.import_fee_eur_per_mwh * imports
            - plan.wear_cost_eur - plan.terminal_cost_eur)


def _validate_intrinsic_inputs(inputs, buy_ladders, sell_ladders, fee_eur_per_mwh):
    """Check assumptions shared by both intrinsic solvers."""
    count = len(inputs.grid.interval_ids)
    if len(buy_ladders) != count or len(sell_ladders) != count or len(inputs.weights) != 1:
        raise ValueError("Rolling intrinsic requires one deterministic PV path and ladders for every physical quarter")
    if not np.isfinite(fee_eur_per_mwh) or fee_eur_per_mwh < 0:
        raise ValueError("Expected a nonnegative finite marginal trading fee")
    if (inputs.degradation.mode != "constant_throughput" or inputs.plant.battery.daily_cycle_limit_efc is not None
            or inputs.settings.terminal_inventory_mode not in {"none", "soft_target"}
            or inputs.hard_terminal_target_mwh is not None or inputs.hard_terminal_minimum_mwh is not None
            or inputs.hard_terminal_target_soc_percent is not None or inputs.hard_terminal_minimum_soc_percent is not None):
        raise ValueError("Rolling intrinsic supports the throughput-wear adviser with no hard terminal or cycle constraint")


def solve_rolling_intrinsic(inputs, buy_ladders, sell_ladders, *, fee_eur_per_mwh=0.0, energy_grid_points=51):
    """Maximize visible net trading value with the no-order forecast imbalance envelope."""
    started = perf_counter()
    _validate_intrinsic_inputs(inputs, buy_ladders, sell_ladders, fee_eur_per_mwh)
    if not isinstance(energy_grid_points, (int, np.integer)) or energy_grid_points < 2:
        raise ValueError("Rolling intrinsic requires at least two SOC grid points")
    count = len(inputs.grid.interval_ids)
    orders = [_orders(inputs, t, buy_ladders[t], sell_ladders[t]) for t in range(count)]
    no_order = _replay_plan(inputs, np.zeros(count, dtype=int))
    baseline_value = _objective(inputs, no_order, 0., fee_eur_per_mwh)
    battery = inputs.plant.battery
    grid = np.linspace(battery.energy_min_mwh, battery.maximum_energy, energy_grid_points)
    # The baseline SOC at each boundary is also a knot to retain a feasible reference portfolio.
    knots = [np.unique(np.append(grid, energy)) for energy in no_order.energy_mwh]
    future = [None] * (count + 1)
    future[-1] = -_inventory_cost(inputs, count, knots[-1])
    positions = inputs.planning_position_mwh
    tolerance = 1e-8

    def action_values(t, energy):
        lots, gross = orders[t]
        target = positions[t] + lots * LOT_MWH
        end, exchange, throughput = tracker_step(inputs, t, energy[:, None], target)
        mismatch = exchange - target
        baseline = no_order.imbalance_mwh[t]
        feasible = (mismatch >= min(0., baseline) - tolerance) & (mismatch <= max(0., baseline) + tolerance)
        # Clamp tiny floating-point differences at the known feasible boundary.
        anchor = no_order.energy_mwh[t + 1]
        end = np.where(np.abs(end - anchor) <= 1e-12, anchor, end)
        with np.errstate(invalid="ignore"):
            continuation = np.interp(end, knots[t + 1], future[t + 1])
        cash = gross - np.abs(lots) * (LOT_MWH * fee_eur_per_mwh)
        cost = (inputs.degradation.cost_eur_per_mwh_throughput * throughput
                + inputs.import_fee_eur_per_mwh * np.maximum(-exchange, 0.))
        values = np.where(feasible & np.isfinite(continuation), cash - cost + continuation, -np.inf)
        return values, end

    # Optimize over all visible products at once by backward induction in delivery order.
    for t in reversed(range(count)):
        scores, _ = action_values(t, knots[t])
        future[t] = np.max(scores, axis=1) - _inventory_cost(inputs, t, knots[t])

    # Re-evaluate at the exact SOC carried forward. Discrete actions are never interpolated.
    selected = np.zeros(count, dtype=int)
    gross_cash = 0.
    energy = np.array([inputs.state.energy_mwh])
    valid = True
    for t in range(count):
        scores, endings = action_values(t, energy)
        pick = int(np.argmax(scores[0]))
        if not np.isfinite(scores[0, pick]):
            valid = False
            break
        selected[t] = orders[t][0][pick]
        gross_cash += orders[t][1][pick]
        energy = endings[:, pick]
    chosen = _replay_plan(inputs, selected) if valid and selected.any() else no_order
    value = _objective(inputs, chosen, gross_cash, fee_eur_per_mwh)
    # Verify the independently replayed physical plan and choose zero on non-improvement.
    improvement = value > baseline_value + 1e-8
    physically_backed = np.all((chosen.imbalance_mwh >= np.minimum(no_order.imbalance_mwh, 0) - tolerance)
                               & (chosen.imbalance_mwh <= np.maximum(no_order.imbalance_mwh, 0) + tolerance))
    if not valid or not improvement or not physically_backed:
        chosen, gross_cash, value = no_order, 0., baseline_value
    diagnostics = {"runtime_seconds": perf_counter() - started, "energy_grid_points": energy_grid_points,
                   "projected_xbid_cash_eur": float(gross_cash), "net_plan_value_eur": float(value),
                   "zero_trade_plan_value_eur": float(baseline_value), "forward_path_feasible": bool(valid),
                   "within_no_order_imbalance_envelope": bool(physically_backed)}
    return TrackerResult("rolling_intrinsic_dp", chosen, diagnostics)
