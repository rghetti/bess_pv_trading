"""Price-blind XBID lot optimization with the committed-grid tracker inside the MILP."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..domain import SolverSettings
from ..simulation.replay import execute_interval
from ..simulation.xbid_market import LOT_MWH
from .mpc import MpcInput


@dataclass
class TrackerPlan:
    signed_lots: np.ndarray
    charge_mw: np.ndarray
    discharge_mw: np.ndarray
    curtailment_mw: np.ndarray
    grid_mw: np.ndarray
    energy_mwh: np.ndarray
    imbalance_mwh: np.ndarray
    primary_cost_eur: float
    wear_cost_eur: float
    terminal_cost_eur: float
    total_curtailment_mwh: float
    gross_trade_mwh: float
    quarter_hour_signed_lots: np.ndarray | None = None
    hourly_signed_lots: np.ndarray | None = None


@dataclass
class TrackerResult:
    status: str
    plan: TrackerPlan | None
    diagnostics: dict


def _terminal_cost(inputs, energy):
    settings = inputs.settings
    if settings.terminal_inventory_mode == "none":
        return 0.0
    target = inputs.plant.battery.capacity_mwh * settings.terminal_soc_target_percent / 100
    return settings.terminal_inventory_penalty_eur_per_mwh * abs(energy[inputs.inventory_cost_index] - target)


def _replay_plan(inputs, lots):
    """Independently execute every target through the same physical entry point as the farm."""
    state = inputs.state
    energy = [state.energy_mwh]
    duration = inputs.grid.delta_hours
    target = inputs.planning_position_mwh + lots * LOT_MWH
    records = []
    for i, power in enumerate(target / duration):
        state, record = execute_interval(state=state, start=inputs.grid.starts[i], end=inputs.grid.ends[i],
            pv_ac_mw=inputs.pv_ac_mw[0, i], requested_charge_mw=0.0, requested_discharge_mw=0.0,
            requested_curtailment_mw=0.0, plant=inputs.plant, degradation_settings=inputs.degradation,
            dispatch_policy="track_committed_grid", grid_target_mw=power)
        records.append(record)
        energy.append(state.energy_mwh)
    charge, discharge, spill, grid = (np.array([r[k] for r in records])
        for k in ("charge_mw", "discharge_mw", "curtailment_mw", "grid_mw"))
    imbalance = grid * duration - target
    wear = inputs.degradation.cost_eur_per_mwh_throughput * np.sum((charge + discharge) * duration)
    terminal = _terminal_cost(inputs, energy)
    primary = inputs.settings.planning_imbalance_penalty_eur_per_mwh * np.sum(np.abs(imbalance)) + wear + terminal
    return TrackerPlan(lots.copy(), charge, discharge, spill, grid, np.asarray(energy), imbalance,
        float(primary), float(wear), float(terminal), float(spill @ duration), float(LOT_MWH * np.abs(lots).sum()))


@dataclass
class _Term:
    """Affine expression, finite bounds, and a start value for its zero-lot trajectory."""
    expr: object
    lo: float
    hi: float
    start: float

    @classmethod
    def constant(cls, x):
        return cls(float(x), float(x), float(x), float(x))

    def __add__(self, other):
        other = other if isinstance(other, _Term) else self.constant(other)
        return _Term(self.expr + other.expr, self.lo + other.lo, self.hi + other.hi, self.start + other.start)

    def __neg__(self):
        return _Term(-self.expr, -self.hi, -self.lo, -self.start)

    def __sub__(self, other):
        return self + (-other)

    def scale(self, positive):
        return _Term(self.expr * positive, self.lo * positive, self.hi * positive, self.start * positive)

    def value(self):
        if isinstance(self.expr, (int, float)):
            return self.expr
        return self.expr.getValue() if hasattr(self.expr, "getValue") else self.expr.X


def _minimum(model, a, b, name):
    """Enforce min exactly; allocate a binary only when tightened operand ranges overlap."""
    if a.hi <= b.lo:
        return a
    if b.hi <= a.lo:
        return b
    lower, upper = min(a.lo, b.lo), min(a.hi, b.hi)
    result = model.addVar(lb=lower, ub=upper, name=name)
    right = model.addVar(vtype="B", name=f"{name}_right")
    result.Start, right.Start = min(a.start, b.start), int(a.start > b.start)
    model.addConstr(result <= a.expr)
    model.addConstr(result <= b.expr)
    model.addConstr(result >= a.expr - (a.hi - b.lo) * right)
    model.addConstr(result >= b.expr - (b.hi - a.lo) * (1 - right))
    return _Term(result, lower, upper, min(a.start, b.start))


def _positive(model, term, name):
    return -_minimum(model, -term, _Term.constant(0.0), name)


def _magnitude(model, term, name):
    if term.lo >= 0:
        return term
    if term.hi <= 0:
        return -term
    # An epigraph is sufficient for this minimized cost or its upper-bound constraint.
    value = model.addVar(ub=max(-term.lo, term.hi), name=name)
    value.Start = abs(term.start)
    model.addConstr(value >= term.expr)
    model.addConstr(value >= -term.expr)
    return _Term(value, 0, max(-term.lo, term.hi), abs(term.start))


def _physical_step(model, i, inputs, energy, order):
    """Greedy physics after its PV recovery, followed by connection protection."""
    plant, dt = inputs.plant, inputs.grid.delta_hours[i]
    bat, pv = plant.battery, float(inputs.pv_ac_mw[0, i])
    target = (order.scale(LOT_MWH) + inputs.planning_position_mwh[i]).scale(1 / dt)
    retained = energy.scale((1 - bat.self_discharge_per_hour) ** dt)
    max_c = _positive(model, -retained + bat.maximum_energy, f"room_c_{i}").scale(1 / (bat.eta_charge * dt))
    max_d = _positive(model, retained - bat.energy_min_mwh, f"room_d_{i}").scale(bat.eta_discharge / dt)
    rating = _Term.constant(bat.max_power_mw)
    surplus = _positive(model, -target + pv, f"excess_pv_{i}")
    deficit = _positive(model, target - pv, f"missing_pv_{i}")
    charge = _minimum(model, max_c, _minimum(model, rating, surplus, f"want_c_{i}"), f"charge_{i}")
    discharge = _minimum(model, max_d, _minimum(model, rating, deficit, f"want_d_{i}"), f"discharge_{i}")
    spill = _minimum(model, surplus - charge, _Term.constant(pv), f"spill_{i}")
    grid = -spill + pv + discharge - charge
    # A provisional forecast can take the target beyond the contractual envelope.
    # Match the replay: trim charging on excess import and trim discharge before spilling PV on excess export.
    if target.lo < -plant.poi_import_mw:
        excess = _positive(model, -grid - plant.poi_import_mw, f"poi_import_{i}")
        charge = charge - excess
        grid = grid + excess
    if target.hi > plant.poi_export_mw:
        excess = _positive(model, grid - plant.poi_export_mw, f"poi_export_{i}")
        reduction = _minimum(model, discharge, excess, f"trim_discharge_{i}")
        discharge = discharge - reduction
        spill = spill + excess - reduction
        grid = grid - excess
    update = retained + charge.scale(dt * bat.eta_charge) - discharge.scale(dt / bat.eta_discharge)
    lo, hi = bat.energy_min_mwh, bat.maximum_energy
    if target.lo >= -plant.poi_import_mw and target.hi <= plant.poi_export_mw:
        # In this range the next state is monotone in retained energy and nonincreasing in target MW.
        def advance(e, t):
            c = min(max(0., pv-t), bat.max_power_mw, max(0., bat.maximum_energy-e) / (dt*bat.eta_charge))
            d = min(max(0., t-pv), bat.max_power_mw, max(0., e-bat.energy_min_mwh) * bat.eta_discharge/dt)
            return e + c*dt*bat.eta_charge - d*dt/bat.eta_discharge
        lo = max(lo, advance(retained.lo, target.hi) - 1e-11)
        hi = min(hi, advance(retained.hi, target.lo) + 1e-11)
    if lo > hi + 1e-9:
        raise ValueError("No physically feasible greedy state in the planning horizon")
    state = model.addVar(lb=min(lo, hi), ub=hi, name=f"energy_{i+1}")
    state.Start = min(hi, max(lo, update.start))
    model.addConstr(state == update.expr)
    return charge, discharge, spill, grid, _Term(state, min(lo, hi), hi, update.start), (grid-target).scale(dt)


def _build(model, inputs, lower, upper):
    """Build a bounded model for the full physical horizon and just the current opportunity to trade."""
    import gurobipy as gp
    dt = inputs.grid.delta_hours
    energy = [_Term.constant(inputs.state.energy_mwh)]
    paths = {key:[] for key in ("signed_lots", "charge_mw", "discharge_mw", "curtailment_mw", "grid_mw", "imbalance_mwh")}
    primary, volume = gp.LinExpr(), gp.LinExpr()
    for i, (lo, hi) in enumerate(zip(lower, upper)):
        if lo == hi:
            lots = _Term.constant(lo)
        else:
            k = model.addVar(lb=int(lo), ub=int(hi), vtype="I", name=f"signed_lots_{i}")
            k.Start = int(np.clip(0, lo, hi))
            lots = _Term(k, int(lo), int(hi), int(np.clip(0, lo, hi)))
        c, d, spill, grid, state, imbalance = _physical_step(model, i, inputs, energy[-1], lots)
        energy.append(state)
        for key, term in zip(paths, (lots, c, d, spill, grid, imbalance)):
            paths[key].append(term)
        primary += _magnitude(model, imbalance, f"abs_imb_{i}").expr * inputs.settings.planning_imbalance_penalty_eur_per_mwh
        primary += (c.expr + d.expr) * dt[i] * inputs.degradation.cost_eur_per_mwh_throughput
        volume += _magnitude(model, lots, f"abs_lots_{i}").expr * LOT_MWH
    paths["energy_mwh"] = energy
    if inputs.settings.terminal_inventory_mode == "soft_target":
        target = inputs.plant.battery.capacity_mwh * inputs.settings.terminal_soc_target_percent / 100
        deviation = energy[inputs.inventory_cost_index] - target
        primary += _magnitude(model, deviation, "abs_terminal").expr * inputs.settings.terminal_inventory_penalty_eur_per_mwh
    curtailment = gp.quicksum(x.expr * dt[i] for i, x in enumerate(paths["curtailment_mw"]))
    return paths, (primary, curtailment, volume)


def _validate(inputs, paths, lower, upper, primary, tolerance, integrality_tolerance):
    raw = {key:np.array([x.value() for x in terms]) for key, terms in paths.items()}
    raw_lots = raw.pop("signed_lots")
    lots = np.rint(raw_lots).astype(int)
    if (max(abs(lots - raw_lots)) > integrality_tolerance
            or np.any(lots < lower) or np.any(lots > upper)):
        raise ValueError("Tracker solution has invalid trade lots")
    plan = _replay_plan(inputs, lots)
    errors = {key:float(np.abs(values - getattr(plan, key)).max()) for key, values in raw.items()}
    if max(errors.values()) > tolerance:
        raise ValueError(f"Tracker solution differs from physical replay: {errors}")
    errors["primary_cost_eur"] = abs(float(primary.getValue()) - plan.primary_cost_eur)
    # Power and energy validation are per quarter; price the observed rounding residuals in their own units.
    price = inputs.settings.planning_imbalance_penalty_eur_per_mwh
    allowance = price * np.sum(abs(raw["imbalance_mwh"] - plan.imbalance_mwh))
    allowance += inputs.degradation.cost_eur_per_mwh_throughput * (inputs.grid.delta_hours @ (
        abs(raw["charge_mw"] - plan.charge_mw) + abs(raw["discharge_mw"] - plan.discharge_mw)))
    allowance += abs(_terminal_cost(inputs, raw["energy_mwh"]) - plan.terminal_cost_eur)
    if errors["primary_cost_eur"] > allowance + tolerance * (len(lots) * price + 1):
        raise ValueError("Tracker solution objective differs from physical replay")
    return plan, errors


def solve_xbid_tracker(inputs: MpcInput, buy_lots, sell_lots, solver: SolverSettings) -> TrackerResult:
    """Minimize forecast imbalance cost, AC wear and SOC deviation, then spill and gross trading."""
    import gurobipy as gp
    started = perf_counter()
    n = len(inputs.grid.starts)
    settings, plant = inputs.settings, inputs.plant
    if (inputs.policy != "deterministic_mpc" or inputs.degradation.mode != "constant_throughput"
            or settings.terminal_inventory_mode not in {"none", "soft_target"}
            or settings.planning_objective != "imbalance_and_costs" or settings.first_interval_weight != 1
            or settings.first_interval_priority == "lexicographic" or settings.current_pv_information != "forecast"
            or inputs.import_fee_eur_per_mwh != 0 or any(x is not None for x in (
                inputs.oracle, inputs.price_forecast, inputs.hard_terminal_target_mwh, inputs.hard_terminal_minimum_mwh,
                inputs.hard_terminal_target_soc_percent, inputs.hard_terminal_minimum_soc_percent))):
        raise ValueError("XBID trade optimization requires price-blind equal-weight tracking and fixed AC throughput wear")
    counts = [np.asarray(lots) for lots in (buy_lots, sell_lots)]
    if any(lots.shape != (n,) or lots.dtype.kind not in "iu" or np.any(lots < 0) for lots in counts):
        raise ValueError("Directional lot capacities must be nonnegative integer vectors covering the physical horizon")
    binding = inputs.committed_mwh
    lower = np.maximum(-counts[0].astype(np.int64), np.ceil(
        (-plant.poi_import_mw * inputs.grid.delta_hours - binding) / LOT_MWH - 1e-10)).astype(int)
    upper = np.minimum(counts[1], np.floor(
        (plant.poi_export_mw * inputs.grid.delta_hours - binding) / LOT_MWH + 1e-10)).astype(int)
    diag = dict(stages=[], primary_certified=False, curtailment_certified=False, volume_certified=False,
                mip_gap=solver.mip_gap, primary_cap_tolerance_eur=1e-6, curtailment_cap_tolerance_mwh=1e-8,
                zero_trade_primary_cost_eur=None, selected_stage=None, validation_residuals={})
    def finish(status, plan):
        diag["runtime_seconds"] = perf_counter() - started
        return TrackerResult(status, plan, diag)
    if np.any(lower > upper):
        diag["failure_reason"] = "No feasible lot increment within binding connection limits"
        return finish("infeasible", None)
    baseline = None
    if np.all(lower <= 0) and np.all(upper >= 0):
        try:
            baseline = _replay_plan(inputs, np.zeros(n, dtype=int))
        except ValueError as error:
            diag["zero_trade_failure_reason"] = str(error)
    if baseline is not None:
        diag["zero_trade_primary_cost_eur"] = baseline.primary_cost_eur
        diag["selected_stage"] = "zero_trade"
        if np.all(lower == upper) or (baseline.primary_cost_eur == 0 and baseline.total_curtailment_mwh == 0):
            diag.update(primary_certified=True, curtailment_certified=True, volume_certified=True,
                        selected_stage="fixed_zero_lots" if np.all(lower == upper) else "zero_lower_bound",
                        validation_residuals=dict.fromkeys(("grid_mw","charge_mw","discharge_mw","curtailment_mw",
                                                           "energy_mwh","imbalance_mwh","primary_cost_eur"), 0.0))
            return finish("optimal", baseline)

    best = baseline
    model = None
    try:
        model = gp.Model("xbid_tracker")
        for key, val in dict(OutputFlag=int(solver.output_flag), Threads=solver.threads, Seed=solver.seed,
                MIPGap=solver.mip_gap, FeasibilityTol=solver.feasibility_tolerance,
                IntFeasTol=solver.integrality_tolerance).items():
            if val is not None:
                model.setParam(key, val)
        paths, objectives = _build(model, inputs, lower, upper)
        deadline = started + min(settings.solver_time_limit_seconds, solver.time_limit_seconds)
        primary_cap = curtailment_cap = None
        for stage, expr in zip(("primary", "curtailment", "volume"), objectives):
            remaining = deadline - perf_counter()
            if remaining <= 0:
                diag["failure_reason"] = f"Time budget exhausted before {stage}"
                break
            model.setParam("TimeLimit", remaining)
            model.setObjective(expr, gp.GRB.MINIMIZE)
            model.optimize()
            certified = model.Status == gp.GRB.OPTIMAL
            info = dict(name=stage, status="optimal" if certified else "time_limit" if model.Status == gp.GRB.TIME_LIMIT
                        else f"gurobi_{model.Status}", has_incumbent=bool(model.SolCount), validated=False,
                        runtime_seconds=float(model.Runtime), objective_value=None)
            diag["stages"].append(info)
            if not model.SolCount:
                diag["failure_reason"] = f"No incumbent at {stage}: {info['status']}"
                break
            candidate, errors = _validate(inputs, paths, lower, upper, objectives[0],
                max(1e-7, 2*model.Params.FeasibilityTol), model.Params.IntFeasTol + 1e-10)
            info.update(validated=True, objective_value=float(model.ObjVal), objective_bound=float(model.ObjBound))
            if ((primary_cap is not None and candidate.primary_cost_eur > primary_cap + 1e-7)
                    or (curtailment_cap is not None and candidate.total_curtailment_mwh > curtailment_cap + 1e-8)
                    or (baseline is not None and candidate.primary_cost_eur > baseline.primary_cost_eur + 1e-7)):
                diag["failure_reason"] = f"{stage} candidate exceeds independently checked objective bound"
                break
            if (stage == "curtailment" and best is not None and candidate.total_curtailment_mwh > best.total_curtailment_mwh + 1e-8
                    or stage == "volume" and best is not None and candidate.gross_trade_mwh > best.gross_trade_mwh + 1e-8):
                diag["failure_reason"] = f"{stage} candidate is worse than the retained feasible plan"
                break
            best = candidate
            diag["selected_stage"] = stage
            diag["validation_residuals"] = errors
            diag[f"{stage}_certified"] = certified
            if not certified:
                diag["failure_reason"] = f"{stage} ended with {info['status']}"
                break
            if stage == "primary":
                primary_cap = candidate.primary_cost_eur + 1e-6
                model.addConstr(expr <= primary_cap, name="preserve_primary")
            elif stage == "curtailment":
                curtailment_cap = candidate.total_curtailment_mwh + 1e-8
                model.addConstr(expr <= curtailment_cap, name="preserve_curtailment")
    except (gp.GurobiError, ValueError) as error:
        diag["failure_reason"] = str(error)
    finally:
        if model is not None:
            model.dispose()
    if diag["volume_certified"]:
        return finish("optimal", best)
    if diag["selected_stage"] == "zero_trade":
        return finish("zero_trade_fallback", best)
    if diag["selected_stage"] and not diag[diag["selected_stage"] + "_certified"]:
        return finish("validated_incumbent", best)
    return finish({"primary":"primary_only", "curtailment":"curtailment_only"}.get(diag["selected_stage"], "invalid_or_failed_solve"), best)
