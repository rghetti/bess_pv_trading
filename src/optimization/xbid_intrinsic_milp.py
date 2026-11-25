"""Exact, continuous-SOC model of one imbalance-capped intrinsic decision."""

from time import perf_counter

import numpy as np

from ..simulation.xbid_market import LOT_MWH
from .xbid_intrinsic import _objective, _orders, _validate_intrinsic_inputs
from .xbid_tracker import TrackerResult, _magnitude, _physical_step, _positive, _replay_plan, _Term


def _net_ladder_value(model, lots, levels, cash, fee, name):
    """Map signed integer lots to exact sweep proceeds less the fee on gross volume."""
    net = cash - (fee * LOT_MWH) * np.abs(levels)
    if len(levels) == 1:
        return float(net[0])
    order = np.argsort(levels)
    x, y = levels[order], net[order]
    slopes = np.diff(y)
    knots = np.r_[True, np.abs(np.diff(slopes)) > 1e-10, True]
    x, y = x[knots], y[knots]
    slopes = np.diff(y) / np.diff(x)
    if len(slopes) == 1:
        return y[0] + slopes[0] * (lots - x[0])
    value = model.addVar(lb=float(y.min()), ub=float(y.max()), name=name)
    if np.all(np.diff(slopes) <= 1e-10):
        # For concave cash curves a hypograph gives equality at a maximizing solution.
        for k, slope in enumerate(slopes):
            model.addConstr(value <= y[k] + slope * (lots - x[k]))
    else:
        # The historical trade proxy can give crossed buy and sell prices.
        model.addGenConstrPWL(lots, value, x.tolist(), y.tolist(), name=f"{name}_curve")
    return value


def solve_imbalance_capped_milp(inputs, buys, sells, *, fee, fraction, solver, warm_lots=None, numeric_focus=0):
    """Maximize sweep value under the original tracker and the direct imbalance cap.

    Return the solver's feasible, independently replayed incumbent and its bound.
    Any no-trade fallback after a timeout or infeasibility is flagged separately.
    """
    import gurobipy as gp

    started = perf_counter()
    _validate_intrinsic_inputs(inputs, buys, sells, fee)
    if not 0 < fraction < 1:
        raise ValueError("Required imbalance reduction must be between zero and one")
    tolerance = 1e-8
    count = len(inputs.grid.starts)
    orders = [_orders(inputs, j, buys[j], sells[j]) for j in range(count)]
    baseline = _replay_plan(inputs, np.zeros(count, dtype=int))
    reference = float(np.abs(baseline.imbalance_mwh).sum())
    cap = (1 - fraction) * reference
    baseline_value = float(_objective(inputs, baseline, 0., fee))
    diag = dict(required_reduction_fraction=fraction, planning_xbid_fee_eur_per_mwh=fee,
                imbalance_cap_mwh=cap, no_order_absolute_imbalance_mwh=reference,
                zero_trade_plan_value_eur=baseline_value, energy_grid_points=None,
                candidate_actions=sum(len(levels) for levels, _ in orders),
                products_with_trade_choices=sum(len(levels) > 1 for levels, _ in orders),
                milp_variables=0, milp_integer_variables=0, milp_binary_variables=0,
                milp_linear_constraints=0, milp_general_constraints=0,
                milp_nodes=0., milp_optimizer_seconds=0., milp_build_seconds=0.,
                milp_objective_bound_eur=None, milp_relative_gap=None, milp_has_valid_incumbent=False)

    def finish(outcome, plan, gross, valid):
        forecast_imbalance = float(np.abs(plan.imbalance_mwh).sum())
        diag.update(milp_outcome=outcome, milp_has_valid_incumbent=valid,
                    forecast_absolute_imbalance_mwh=forecast_imbalance,
                    imbalance_cap_met=forecast_imbalance <= cap + tolerance,
                    within_no_order_imbalance_envelope=True, forward_path_feasible=True,
                    projected_xbid_cash_eur=float(gross), net_plan_value_eur=float(_objective(inputs, plan, gross, fee)),
                    runtime_seconds=perf_counter() - started)
        return TrackerResult(f"rolling_intrinsic_milp_{outcome}", plan, diag)

    if not diag["products_with_trade_choices"]:
        if reference <= cap + tolerance:
            diag.update(milp_objective_bound_eur=baseline_value, milp_relative_gap=0.)
            return finish("optimal", baseline, 0., True)
        return finish("infeasible", baseline, 0., False)

    # Build the same greedy plant transition as the real replay with continuous MWh state.
    with gp.Model("xbid_imbalance_capped_intrinsic") as model:
        model.Params.OutputFlag = int(solver.output_flag)
        model.Params.Threads = solver.threads
        model.Params.Seed = solver.seed
        model.Params.NumericFocus = numeric_focus
        model.Params.TimeLimit = solver.time_limit_seconds
        model.Params.MIPGap = solver.mip_gap
        # The model must meet the replay's 1e-8 MWh cap check after lot rounding.
        model.Params.FeasibilityTol = 1e-9
        model.Params.IntFeasTol = 1e-9
        energy = [_Term.constant(inputs.state.energy_mwh)]
        lot_path, imbalance_path = [], []
        net = gp.LinExpr()
        absolute_imbalance = gp.LinExpr()
        for j, ((levels, cash), mismatch, duration) in enumerate(zip(orders, baseline.imbalance_mwh, inputs.grid.delta_hours)):
            low, high = int(levels.min()), int(levels.max())
            lots = _Term.constant(low)
            if low != high:
                variable = model.addVar(lb=low, ub=high, vtype=gp.GRB.INTEGER, name=f"lots_{j}")
                lots = _Term(variable, low, high, 0.)
                if warm_lots is not None:
                    variable.Start = float(warm_lots[j])
                elif reference <= cap + tolerance:
                    variable.Start = 0.
                net += _net_ladder_value(model, variable, levels, cash, fee, f"value_{j}")
            lot_path.append(lots)
            charge, discharge, _, grid, next_energy, imbalance = _physical_step(model, j, inputs, energy[-1], lots)
            energy.append(next_energy)
            imbalance_path.append(imbalance)
            # Locked products can yield a constant imbalance. Keep their comparisons symbolic too.
            residual = gp.LinExpr() + imbalance.expr
            mismatch = float(mismatch)
            model.addConstr(residual >= min(0., mismatch), name=f"imbalance_floor_{j}")
            model.addConstr(residual <= max(0., mismatch), name=f"imbalance_ceiling_{j}")
            absolute_imbalance += float(np.sign(mismatch)) * residual
            net -= duration * inputs.degradation.cost_eur_per_mwh_throughput * (charge.expr + discharge.expr)
            if inputs.import_fee_eur_per_mwh:
                imported = _positive(model, -grid, f"import_{j}")
                net -= duration * inputs.import_fee_eur_per_mwh * imported.expr
        model.addConstr(absolute_imbalance <= cap, name="horizon_absolute_imbalance")
        if inputs.settings.terminal_inventory_mode == "soft_target":
            target = inputs.plant.battery.capacity_mwh * inputs.settings.terminal_soc_target_percent / 100
            deviation = _magnitude(model, energy[inputs.inventory_cost_index] - target, "inventory_deviation")
            net -= inputs.settings.terminal_inventory_penalty_eur_per_mwh * deviation.expr
        model.setObjective(net, gp.GRB.MAXIMIZE)
        model.update()
        diag.update(milp_variables=model.NumVars, milp_integer_variables=model.NumIntVars,
                    milp_binary_variables=model.NumBinVars, milp_linear_constraints=model.NumConstrs,
                    milp_general_constraints=model.NumGenConstrs, milp_build_seconds=perf_counter() - started)
        model.optimize()

        # Verify the commercial lots and every physical quarter independently before booking.
        outcomes = {gp.GRB.OPTIMAL: "optimal", gp.GRB.INFEASIBLE: "infeasible",
                    gp.GRB.TIME_LIMIT: "time_limit", gp.GRB.NUMERIC: "numeric"}
        outcome = outcomes.get(model.Status, f"status_{model.Status}")
        diag.update(milp_nodes=float(model.NodeCount), milp_optimizer_seconds=float(model.Runtime))
        if model.Status != gp.GRB.INFEASIBLE and np.isfinite(model.ObjBound) and abs(model.ObjBound) < gp.GRB.INFINITY:
            diag["milp_objective_bound_eur"] = float(model.ObjBound)
        if not model.SolCount:
            return finish(outcome, baseline, 0., False)
        values = np.array([term.value() for term in lot_path])
        selected = np.rint(values).astype(int)
        if np.max(np.abs(values - selected)) > tolerance:
            raise ValueError("Intrinsic MILP returned fractional market lots")
        gross = sum(float(cash[levels == lot].item()) for (levels, cash), lot in zip(orders, selected))
        plan = _replay_plan(inputs, selected)
        errors = plan.imbalance_mwh
        valid = (np.all(errors >= np.minimum(0., baseline.imbalance_mwh) - tolerance)
                 and np.all(errors <= np.maximum(0., baseline.imbalance_mwh) + tolerance)
                 and np.abs(errors).sum() <= cap + tolerance)
        matches_replay = (np.allclose(plan.energy_mwh, [term.value() for term in energy], atol=1e-7, rtol=0)
                          and np.allclose(errors, [term.value() for term in imbalance_path], atol=1e-7, rtol=0))
        if not valid or not matches_replay or abs(_objective(inputs, plan, gross, fee) - model.ObjVal) > 1e-5:
            diag["milp_validation_failed"] = True
            return finish("invalid_incumbent", baseline, 0., False)
        diag["milp_relative_gap"] = float(model.MIPGap) if np.isfinite(model.MIPGap) else None
        return finish(outcome, plan, gross, True)


def resolve_intrinsic_bound(result, feasible_reference, retry):
    """Retry a MILP bound contradicted by a forward-verified reference trajectory."""
    if feasible_reference is None:
        return result
    lower = feasible_reference.diagnostics["net_plan_value_eur"]

    def contradicts_bound(candidate):
        diag = candidate.diagnostics
        upper = diag["milp_objective_bound_eur"]
        return diag["milp_outcome"] == "infeasible" or (upper is not None and upper < lower - 1e-5)

    if not contradicts_bound(result):
        return result
    checked = retry(feasible_reference.plan.signed_lots)
    diag = checked.diagnostics.copy()
    for key in ("runtime_seconds", "milp_optimizer_seconds", "milp_build_seconds", "milp_nodes"):
        diag[key] += result.diagnostics[key]
    diag.update(milp_numerical_retry=True, milp_first_outcome=result.diagnostics["milp_outcome"],
                milp_first_objective_bound_eur=result.diagnostics["milp_objective_bound_eur"])
    if contradicts_bound(checked):
        diag.update(milp_objective_bound_eur=None, milp_relative_gap=None)
    if not diag["milp_has_valid_incumbent"] or diag["net_plan_value_eur"] < lower - 1e-5:
        # The feasible reference remains a valid action even if neither MILP call certifies it.
        for key in ("net_plan_value_eur", "forecast_absolute_imbalance_mwh", "projected_xbid_cash_eur",
                    "imbalance_cap_met", "forward_path_feasible", "within_no_order_imbalance_envelope"):
            diag[key] = feasible_reference.diagnostics[key]
        upper = diag["milp_objective_bound_eur"]
        diag.update(milp_outcome="uncertified_reference", milp_has_valid_incumbent=False,
                    milp_relative_gap=(upper - lower) / abs(lower) if upper is not None and lower != 0. else None)
        return TrackerResult("rolling_intrinsic_milp_uncertified_reference", feasible_reference.plan, diag)
    if diag["milp_objective_bound_eur"] is None and diag["milp_outcome"] == "optimal":
        diag["milp_outcome"] = "uncertified_incumbent"
        return TrackerResult("rolling_intrinsic_milp_uncertified_incumbent", checked.plan, diag)
    return TrackerResult(checked.status, checked.plan, diag)
