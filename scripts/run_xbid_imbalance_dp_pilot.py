"""Compare a horizon-matched profit DP and imbalance-weighted DP against K25 on Farm 910."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import date
import json
from multiprocessing import get_context
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import pandas as pd

from run_da_ida1_xbid_2026 import (ROOT, audit_arm, audit_proxy_fills, batch_lock, check_coverage,
                                  file_sha256, initialize_worker, prepare, read_config)
from run_xbid_quantile_backstop import WindowedMarket
from bess_pv_trading.domain import SolverSettings
from bess_pv_trading.optimization.xbid_intrinsic import (_inventory_cost, _objective, _orders,
                                                        solve_rolling_intrinsic, tracker_step)
from bess_pv_trading.optimization.xbid_intrinsic_hourly import solve_mixed_product_intrinsic
from bess_pv_trading.optimization.xbid_intrinsic_milp import resolve_intrinsic_bound, solve_imbalance_capped_milp
from bess_pv_trading.optimization.xbid_tracker import TrackerResult, _replay_plan
from bess_pv_trading.simulation.continuous import ContinuousReplay, _atomic_json, _configuration_fingerprint
from bess_pv_trading.simulation.xbid_control import XbidControl
from bess_pv_trading.simulation.xbid_market import LOT_MWH, QUARTERS_PER_HOUR, market_phase

WEIGHTS = {"k25": None, "profit_dp": 0., "imbalance_dp_100": 100., "imbalance_dp_500": 500.}


class HourlyWindowedMarket(WindowedMarket):
    """Keep native hourly depth separate, expressing 0.1 MW lots in per-quarter MWh."""

    product_pattern = r"[0-9]{8}-H[0-9]{2}-NORD"


def set_terminal_penalty(config, penalty):
    """Set the shared XBID soft-target penalty for K25 and all DP arms."""
    if penalty is not None:
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError("Terminal SOC penalty must be finite and nonnegative")
        config["realtime_mpc"]["terminal_inventory_penalty_eur_per_mwh"] = penalty
    return config["realtime_mpc"]["terminal_inventory_penalty_eur_per_mwh"]


def solve_weighted_dp(inputs, buy_ladders, sell_ladders, *, fee, weight, energy_grid_points=51,
                      hour_ladders=None, lot_bounds=None):
    """Apply a reward for reducing forecast imbalance below the no-trade path."""
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Imbalance weight must be finite and nonnegative")
    if hour_ladders:
        return solve_mixed_product_intrinsic(inputs, buy_ladders, sell_ladders, hour_ladders, lot_bounds,
                                             fee=fee, weight=weight, energy_grid_points=energy_grid_points)
    count = len(inputs.grid.interval_ids)
    no_order = _replay_plan(inputs, np.zeros(count, dtype=int))
    baseline_imbalance = np.abs(no_order.imbalance_mwh).sum()
    if weight == 0 or baseline_imbalance <= 1e-8:
        result = solve_rolling_intrinsic(inputs, buy_ladders, sell_ladders, fee_eur_per_mwh=fee,
                                         energy_grid_points=energy_grid_points)
        return TrackerResult(result.status, result.plan, {**result.diagnostics,
            "no_order_absolute_imbalance_mwh": float(baseline_imbalance),
            "forecast_absolute_imbalance_mwh": float(np.abs(result.plan.imbalance_mwh).sum())})

    started = perf_counter()
    # Share the same lot prices, tracker, SOC knots and no-order fallback as the profit DP.
    options = [_orders(inputs, j, buy_ladders[j], sell_ladders[j]) for j in range(count)]
    battery = inputs.plant.battery
    grid = np.linspace(battery.energy_min_mwh, battery.maximum_energy, energy_grid_points)
    knots = [np.unique(np.r_[grid, e]) for e in no_order.energy_mwh]
    future = [None] * (count + 1)
    future[-1] = -_inventory_cost(inputs, count, knots[-1])
    lo = np.minimum(0., no_order.imbalance_mwh) - 1e-8
    hi = np.maximum(0., no_order.imbalance_mwh) + 1e-8

    def candidates(j, energy):
        lots, sweep_cash = options[j]
        target = inputs.planning_position_mwh[j] + lots * LOT_MWH
        ending, exchange, throughput = tracker_step(inputs, j, energy[:, None], target)
        error = exchange - target
        anchor = no_order.energy_mwh[j + 1]
        ending = np.where(np.abs(ending - anchor) <= 1e-12, anchor, ending)
        with np.errstate(invalid="ignore"):
            continuation = np.interp(ending, knots[j + 1], future[j + 1])
        value = (sweep_cash - fee * abs(lots * LOT_MWH)
                 - inputs.degradation.cost_eur_per_mwh_throughput * throughput
                 - inputs.import_fee_eur_per_mwh * np.maximum(-exchange, 0)
                 + weight * (abs(no_order.imbalance_mwh[j]) - np.abs(error)) + continuation)
        return np.where((error >= lo[j]) & (error <= hi[j]) & np.isfinite(continuation), value, -np.inf), ending

    for j in reversed(range(count)):
        values, _ = candidates(j, knots[j])
        future[j] = values.max(axis=1) - _inventory_cost(inputs, j, knots[j])
    energy = np.array([inputs.state.energy_mwh])
    selected = np.zeros(count, dtype=int)
    cash = 0.
    valid = True
    for j in range(count):
        values, endings = candidates(j, energy)
        choice = int(np.argmax(values[0]))
        if not np.isfinite(values[0, choice]):
            valid = False
            break
        selected[j] = options[j][0][choice]
        cash += options[j][1][choice]
        energy = endings[:, choice]
    chosen = _replay_plan(inputs, selected) if valid else no_order
    baseline_value = _objective(inputs, no_order, 0., fee)
    value = _objective(inputs, chosen, cash, fee) + weight * (baseline_imbalance - np.abs(chosen.imbalance_mwh).sum())
    backed = np.all((chosen.imbalance_mwh >= lo) & (chosen.imbalance_mwh <= hi))
    if not valid or not backed or value <= baseline_value + 1e-8:
        chosen, value, cash = no_order, baseline_value, 0.
    return TrackerResult("rolling_intrinsic_weighted_dp", chosen, {
        "runtime_seconds": perf_counter() - started, "net_plan_value_eur": float(value),
        "zero_trade_plan_value_eur": float(baseline_value), "projected_xbid_cash_eur": float(cash),
        "no_order_absolute_imbalance_mwh": float(baseline_imbalance),
        "forecast_absolute_imbalance_mwh": float(np.abs(chosen.imbalance_mwh).sum()),
        "forward_path_feasible": bool(valid), "within_no_order_imbalance_envelope": bool(backed)})


def solve_imbalance_capped_dp(inputs, buys, sells, *, fee, fraction, energy_grid_points=51,
                              hour_ladders=None, lot_bounds=None):
    """Search multiplier solutions and execute only a forward-verified cap-feasible plan."""
    started = perf_counter()
    if not 0 < fraction < 1:
        raise ValueError("Required imbalance reduction must be between zero and one")
    tolerance = 1e-8

    def solve(weight):
        return solve_weighted_dp(inputs, buys, sells, fee=fee, weight=weight, energy_grid_points=energy_grid_points,
                                 hour_ladders=hour_ladders, lot_bounds=lot_bounds)

    intrinsic = solve(0.)
    reference = intrinsic.diagnostics["no_order_absolute_imbalance_mwh"]
    cap = (1 - fraction) * reference

    def meets_cap(candidate):
        return candidate.diagnostics["forecast_absolute_imbalance_mwh"] <= cap + tolerance

    def profit(candidate):
        return _objective(inputs, candidate.plan, candidate.diagnostics["projected_xbid_cash_eur"], fee)

    calls, multiplier = 1, 0.
    chosen = intrinsic if meets_cap(intrinsic) else None
    if chosen is None and (hour_ladders or any(buys + sells)):
        # Locate a qualifying reduction, then refine near the profit/reduction trade-off.
        lower = 0.
        for upper in (500., 1_000_000.):
            candidate = solve(upper)
            calls += 1
            if meets_cap(candidate):
                chosen, multiplier = candidate, upper
                break
            lower = upper
        if chosen is not None:
            for _ in range(5):
                trial = np.sqrt(lower * upper) if lower else upper / 2
                candidate = solve(trial)
                calls += 1
                if meets_cap(candidate):
                    upper = trial
                    if profit(candidate) > profit(chosen):
                        chosen, multiplier = candidate, trial
                else:
                    lower = trial

    if chosen is None:
        no_trade = _replay_plan(inputs, np.zeros(len(inputs.grid.interval_ids), dtype=int))
        value = _objective(inputs, no_trade, 0., fee)
        chosen = TrackerResult("imbalance_cap_not_found", no_trade, {
            "net_plan_value_eur": value, "zero_trade_plan_value_eur": value,
            "projected_xbid_cash_eur": 0., "no_order_absolute_imbalance_mwh": reference,
            "forecast_absolute_imbalance_mwh": reference, "forward_path_feasible": True,
            "within_no_order_imbalance_envelope": True})
        multiplier = None
    return TrackerResult(chosen.status, chosen.plan, {**chosen.diagnostics,
        "runtime_seconds": perf_counter() - started, "net_plan_value_eur": float(profit(chosen)),
        "required_reduction_fraction": fraction, "imbalance_cap_mwh": cap,
        "imbalance_cap_met": meets_cap(chosen), "multiplier_search_eur_per_mwh": multiplier,
        "multiplier_search_solves": calls, "planning_xbid_fee_eur_per_mwh": fee,
        "energy_grid_points": energy_grid_points})


def solve_soft_imbalance_dp(inputs, buys, sells, *, fee, fraction, penalty,
                            energy_grid_points=51, hour_ladders=None, lot_bounds=None):
    """Score forward-replayed DP policies with a hinge on the horizon's absolute imbalance."""
    if not (0 < fraction < 1 and np.isfinite(penalty) and penalty > 0):
        raise ValueError("A soft target requires a reduction fraction and a positive finite penalty")
    started = perf_counter()

    def solve(weight):
        return solve_weighted_dp(inputs, buys, sells, fee=fee, weight=weight,
                                 energy_grid_points=energy_grid_points,
                                 hour_ladders=hour_ladders, lot_bounds=lot_bounds)

    intrinsic = solve(0.)
    reference = intrinsic.diagnostics["no_order_absolute_imbalance_mwh"]
    target = (1 - fraction) * reference
    baseline = _replay_plan(inputs, np.zeros(len(inputs.grid.interval_ids), dtype=int))
    no_order = TrackerResult("no_order", baseline, dict(
        forecast_absolute_imbalance_mwh=reference, projected_xbid_cash_eur=0.,
        within_no_order_imbalance_envelope=True, forward_path_feasible=True))
    candidates = [(0., no_order), (0., intrinsic)]
    calls = 1
    if intrinsic.diagnostics["forecast_absolute_imbalance_mwh"] > target + 1e-8:
        endpoint = solve(penalty)
        calls += 1
        candidates.append((penalty, endpoint))
        if endpoint.diagnostics["forecast_absolute_imbalance_mwh"] < target:
            # Explore both sides of the hinge. Discrete lots need not trace a convex frontier.
            lower, upper = 0., penalty
            for _ in range(5):
                weight = (lower + upper) / 2
                candidate = solve(weight)
                calls += 1
                candidates.append((weight, candidate))
                if candidate.diagnostics["forecast_absolute_imbalance_mwh"] <= target:
                    upper = weight
                else:
                    lower = weight

    def economics(candidate):
        info = candidate.diagnostics
        net = _objective(inputs, candidate.plan, info["projected_xbid_cash_eur"], fee)
        miss = max(0., info["forecast_absolute_imbalance_mwh"] - target)
        return net, miss

    def score(item):
        candidate = item[1]
        net, miss = economics(candidate)
        return net - penalty * miss, -candidate.plan.gross_trade_mwh

    weight, chosen = max(candidates, key=score)
    net, miss = economics(chosen)
    return TrackerResult("rolling_intrinsic_soft_imbalance", chosen.plan, {
        **chosen.diagnostics, "runtime_seconds": perf_counter() - started, "energy_grid_points": energy_grid_points,
        "no_order_absolute_imbalance_mwh": reference, "soft_target_imbalance_mwh": target,
        "soft_target_miss_mwh": miss, "soft_target_penalty_eur": penalty * miss,
        "soft_penalty_eur_per_mwh": penalty, "net_plan_value_eur": net,
        "soft_objective_eur": net - penalty * miss, "planning_xbid_fee_eur_per_mwh": fee,
        "multiplier_search_eur_per_mwh": weight, "multiplier_search_solves": calls})


class MatchedDPControl(XbidControl):
    """Price and book the DP's separate market orders against one frozen snapshot."""

    def __init__(self, replay):
        super().__init__(replay)
        hourly = replay.prepared.get("xbid_hourly_market")
        self.hourly_pool = None
        if hourly is not None:
            self.hourly_pool = hourly.fork(liquidity_fraction=self.pool.provenance["liquidity_fraction"])
            self.hourly_pool.configure_execution(price_priority=self.pool.price_priority,
                                                 linear_depth_decay=self.pool.linear_depth_decay)

    def checkpoint(self):
        saved = super().checkpoint()
        if self.hourly_pool is not None:
            saved["hourly_pool"] = self.hourly_pool.checkpoint()
        return saved

    def restore(self, saved):
        super().restore(saved)
        if self.hourly_pool is not None:
            self.hourly_pool.restore(saved["hourly_pool"])

    def save(self, destination):
        super().save(destination)
        if self.hourly_pool is not None:
            hourly = {**self.hourly_pool.provenance, "lot_mwh": QUARTERS_PER_HOUR * LOT_MWH,
                      "quarter_allocation_lot_mwh": LOT_MWH}
            _atomic_json(destination / "json/xbid_market.json", {**self.pool.provenance, "hourly": hourly})

    def _hour_ladders(self, cutoff, starts, open_set, lower, upper):
        """Read each eligible native hour once, with headroom across all constituent quarters."""
        ladders = {}
        if self.hourly_pool is None:
            return ladders
        for j, start in enumerate(starts):
            stop = j + QUARTERS_PER_HOUR
            if (start.minute or stop > len(starts) or not all(quarter in open_set for quarter in starts[j:stop])
                    or market_phase(cutoff, start) is None):
                continue
            buy = self.hourly_pool.price_ladder(cutoff, start, "buy", max_lots=-max(lower[j:stop]))
            sell = self.hourly_pool.price_ladder(cutoff, start, "sell", max_lots=min(upper[j:stop]))
            if buy or sell:
                ladders[j] = buy, sell
        return ladders

    def _book_hourly_orders(self, cutoff, grid, orders):
        """Match a native hourly order once and allocate each fill across its four quarters."""
        if orders is None:
            return
        for j in np.flatnonzero(orders):
            hour = grid.starts[j]
            per_quarter_mwh = int(orders[j]) * LOT_MWH
            fills = self.hourly_pool.match(cutoff, hour, per_quarter_mwh)
            if abs(sum(fill["signed_mwh"] for fill in fills) - per_quarter_mwh) > 1e-8:
                raise ValueError("Hourly fills differ from the unchanged DP liquidity snapshot")
            # The ledger is quarter-hourly and cash settles exactly once over the four allocations.
            for fill in fills:
                native_row = fill["row_id"]
                for offset in range(QUARTERS_PER_HOUR):
                    allocation = {**fill, "row_id": f"hourly:{native_row}:{offset}",
                                  "liquidity_group_id": f"hourly:{fill['liquidity_group_id']}",
                                  "native_hourly_row_id": native_row}
                    self._book(cutoff, grid.starts[j + offset], grid.interval_ids[j + offset], allocation)

    def _correct_reservation(self, cutoff, inputs, open_set, committed, provisional, forecasts, decision):
        ladder_started = perf_counter()
        grid = inputs.grid
        buys, sells, lower, upper = [], [], [], []
        for product, start, duration, position in zip(grid.interval_ids, grid.starts, grid.delta_hours, committed):
            lo, hi = self._order_bounds(product, duration, position)
            lower.append(-self._lot_capacity(-lo))
            upper.append(self._lot_capacity(hi))
            buys.append(self.pool.price_ladder(cutoff, start, "buy", max_lots=-lower[-1])
                        if start in open_set else ())
            sells.append(self.pool.price_ladder(cutoff, start, "sell", max_lots=upper[-1])
                         if start in open_set else ())
        hourly = self._hour_ladders(cutoff, grid.starts, open_set, lower, upper)
        ladder_seconds = perf_counter() - ladder_started
        month = self.replay.fees.month(cutoff)
        volume = self.replay.fees.starting_volume(self.replay.market.transaction_fee_state, month)
        fee = self.replay.fees.increment(month, volume, LOT_MWH) / LOT_MWH
        settings = self.replay.config["imbalance_dp_pilot"]
        weight = settings["weight"]
        requirement = settings.get("required_reduction_fraction")
        energy_grid_points = settings.get("energy_grid_points", 51)
        soft = settings.get("soft_imbalance_target")
        if soft is not None:
            if requirement is not None or settings.get("solver") == "milp":
                raise ValueError("Select exactly one imbalance policy for the DP")
            fee += settings["xbid_surcharge_eur_per_mwh"]
            result = solve_soft_imbalance_dp(inputs, buys, sells, fee=fee, fraction=soft["fraction"],
                penalty=soft["penalty_eur_per_mwh"], energy_grid_points=energy_grid_points,
                hour_ladders=hourly, lot_bounds=(lower, upper))
        elif requirement is None:
            result = solve_weighted_dp(inputs, buys, sells, fee=fee, weight=weight,
                                       energy_grid_points=energy_grid_points, hour_ladders=hourly, lot_bounds=(lower, upper))
        else:
            fee += settings["xbid_surcharge_eur_per_mwh"]
            if settings.get("solver") == "milp":
                solver = SolverSettings(**{**self.replay.config["solver"],
                    "time_limit_seconds": settings["milp_time_limit_seconds"]})
                result = solve_imbalance_capped_milp(inputs, buys, sells, fee=fee, fraction=requirement, solver=solver)
                # Both DPs see the same frozen state and pool for the paired comparison and bound check.
                references = []
                for points in settings.get("paired_dp_grids", ()):
                    shadow = solve_imbalance_capped_dp(inputs, buys, sells, fee=fee, fraction=requirement,
                                                       energy_grid_points=points)
                    if shadow.diagnostics["imbalance_cap_met"]:
                        references.append(shadow)
                    for key in ("runtime_seconds", "imbalance_cap_met", "net_plan_value_eur", "multiplier_search_solves"):
                        decision[f"paired_dp_{points}_{key}"] = shadow.diagnostics[key]
                reference = max(references, key=lambda r: r.diagnostics["net_plan_value_eur"], default=None)
                result = resolve_intrinsic_bound(result, reference, lambda lots: solve_imbalance_capped_milp(
                    inputs, buys, sells, fee=fee, fraction=requirement, solver=solver, warm_lots=lots, numeric_focus=2))
            else:
                result = solve_imbalance_capped_dp(inputs, buys, sells, fee=fee, fraction=requirement,
                    energy_grid_points=energy_grid_points, hour_ladders=hourly, lot_bounds=(lower, upper))
        if settings.get("profile_solver"):
            decision.update(price_ladder_seconds=ladder_seconds,
                            ladder_and_solver_seconds=ladder_seconds + result.diagnostics["runtime_seconds"])
        plan = result.plan
        decision.update(status=result.status, has_plan=True, imbalance_weight_eur_per_mwh=weight,
                        horizon_start_utc=grid.starts[0].isoformat(), horizon_end_utc=grid.ends[-1].isoformat(),
                        projected_energy_mwh=inputs.state.energy_mwh,
                        soft_target_cost_eur=plan.terminal_cost_eur, **result.diagnostics)
        if self.hourly_pool is not None:
            hours = plan.hourly_signed_lots
            decision.update(hourly_products_with_depth=len(hourly), hourly_products_traded=int(np.count_nonzero(hours))
                            if hours is not None else 0)
            self._book_hourly_orders(cutoff, grid, hours)
        quarter_orders = plan.signed_lots if plan.quarter_hour_signed_lots is None else plan.quarter_hour_signed_lots
        for j, (product, start, duration) in enumerate(zip(grid.interval_ids, grid.starts, grid.delta_hours)):
            if start not in open_set or not (buys[j] or sells[j]):
                continue
            request = int(quarter_orders[j]) * LOT_MWH
            matched = self.pool.match(cutoff, start, request) if request else ()
            for fill in matched:
                self._book(cutoff, start, product, fill)
            ladder = buys[j] if request < 0 else sells[j] if request > 0 else ()
            self.requests.append(dict(cutoff_utc=cutoff.isoformat(), interval_id=product,
                delivery_start_utc=start.isoformat(), binding_position_mwh=committed[j],
                provisional_ida3_mwh=provisional[j], planning_position_mwh=inputs.planning_position_mwh[j],
                planned_grid_mwh=plan.grid_mw[j] * duration, planned_curtailment_mwh=plan.curtailment_mw[j] * duration,
                requested_mwh=request, available_mwh=sum(v for _, v in ladder) * LOT_MWH,
                filled_mwh=sum(fill["signed_mwh"] for fill in matched)))
            if abs(sum(fill["signed_mwh"] for fill in matched) - request) > 1e-8:
                raise ValueError("Matched lots differ from the unchanged DP liquidity snapshot")


class MatchedDPReplay(ContinuousReplay):
    def _install_controller(self):
        if self.config["imbalance_dp_pilot"]["weight"] is not None and not isinstance(self.xbid, MatchedDPControl):
            self.xbid = MatchedDPControl(self)
            if self.xbid.hourly_pool is not None:
                self.identity["xbid_hourly_fingerprint"] = self.xbid.hourly_pool.fingerprint

    def _restore(self, checkpoint):
        self._install_controller()
        super()._restore(checkpoint)

    def _events(self):
        self._install_controller()
        return super()._events()


def run_policy(policy, base_config, output, receipt, *, prepared_path=None, prepared=None,
               echo_progress=False, label=None, strategy="integrated", log_directory=None):
    config = deepcopy(base_config)
    auction_only = policy == "auction_only"
    weight = None if auction_only else WEIGHTS[policy]
    config["imbalance_dp_pilot"]["weight"] = weight
    if auction_only:
        config["xbid"]["enabled"] = False
    config["xbid"]["adviser_policy"] = "dispatch_residual" if weight is None else "forecast_reservation"
    if prepared is None:
        with (prepared_path or output / "prepared.pkl").open("rb") as stream:
            prepared = pickle.load(stream)
    if prepared["input_fingerprint"] != receipt["input_fingerprint"]:
        raise ValueError(f"Prepared inputs changed for {policy}")
    gates = config["gme_oracle_experiment"]["participating_auctions"]
    if len(gates) < 4:
        from bess_pv_trading.simulation.continuous_participation import _profile_inputs

        prepared = _profile_inputs(prepared, gates)
    lookback = config["imbalance_dp_pilot"]["lookback_minutes"]
    if not auction_only:
        prepared["xbid_market"] = WindowedMarket.from_database(
            Path(config["_project_root"]) / config["xbid"]["database"],
            prepared["days"][0], prepared["days"][-1], config["xbid"]["seed"])
        prepared["xbid_market"].lookback_minutes = lookback
    hourly_database = config["imbalance_dp_pilot"].get("hourly_database")
    if hourly_database is not None and weight is not None:
        if config["imbalance_dp_pilot"].get("solver") == "milp":
            raise ValueError("Native hourly contracts are supported by the mixed-product DP")
        hourly = HourlyWindowedMarket.from_database(Path(config["_project_root"]) / hourly_database,
            prepared["days"][0], prepared["days"][-1], config["xbid"]["seed"])
        hourly.lookback_minutes = lookback
        prepared["xbid_hourly_market"] = hourly
    farm = config["plant"]["farm_id"]
    label = label or policy
    destination = output / f"farm_{farm}" / "runs" / label
    manifest = destination / "json/manifest.json"
    if manifest.exists() and (record := json.loads(manifest.read_text()))["status"] == "complete":
        if (record["strategy"] != strategy
                or record["config_fingerprint"] != _configuration_fingerprint(config)
                or record["input_fingerprint"] != receipt["input_fingerprint"]):
            raise ValueError(f"Saved {policy} replay uses different inputs")
        if hourly_database is not None and weight is not None:
            saved_market = json.loads((destination / "json/xbid_market.json").read_text())
            if saved_market["hourly"]["records_sha256"] != hourly.provenance["records_sha256"]:
                raise ValueError("Saved replay uses a different hourly liquidity catalog")
    else:
        with ((log_directory or output) / f"{label}.log").open("a", buffering=1) as log:
            def progress(message):
                print(message, file=log, flush=True)
                if echo_progress:
                    prefix = f"Farm {farm} | {label} | " if log_directory is not None else ""
                    print(prefix + message, flush=True)
            MatchedDPReplay(config, prepared, strategy, destination, resume=destination.exists(), progress=progress).run()
    summary, daily = audit_arm(destination, skipped_auctions=receipt["skipped_auctions"])
    if list(daily.index) != receipt["days"]:
        raise ValueError(f"{policy} audited dates differ from the preflight")
    if auction_only:
        if summary["XBID_gross_mwh"] != 0 or (destination / "csv/xbid_fills.csv").exists():
            raise ValueError("Auction-only replay unexpectedly produced XBID fills")
        print(f"{label} audited for {len(daily)} delivery days", flush=True)
        return {"policy": label, "weight_eur_per_mwh": None, "lookback_minutes": None,
                "xbid_surcharge_eur": 0., "net_eur_after_xbid_surcharge": summary["net_eur"], **summary}, daily
    audit_proxy_fills(destination)
    fills = pd.read_csv(destination / "csv/xbid_fills.csv")
    provenance = json.loads((destination / "json/xbid_market.json").read_text())
    if provenance["lookback_minutes"] != lookback:
        raise ValueError(f"{policy} used a different liquidity lookback")
    if "hourly" in provenance:
        if provenance["hourly"]["lookback_minutes"] != lookback:
            raise ValueError(f"{policy} used a different hourly liquidity lookback")
        native_hourly = fills.get("native_hourly_row_id", pd.Series(index=fills.index, dtype=object)).notna()
        summary.update(XBID_hourly_gross_mwh=float(fills.loc[native_hourly, "signed_mwh"].abs().sum()),
                       XBID_hourly_eur=float(fills.loc[native_hourly, "cashflow_eur"].sum()))
    if not fills.empty:
        cutoff = pd.to_datetime(fills.cutoff_utc, utc=True, format="mixed")
        delivery = pd.to_datetime(fills.delivery_start_utc, utc=True, format="mixed")
        events = pd.to_datetime(fills.event_time_utc, utc=True, format="mixed")
        age_us = (cutoff - events).dt.as_unit("us").astype("int64")
        window_us = lookback * 60_000_000
        lots = np.rint(fills.awarded_quantity_mw * 10).astype("int64")
        visible_mwh = (lots * (window_us - age_us) // window_us) * LOT_MWH
        if config["xbid"].get("remainder_of_delivery_day"):
            zone = config["gme_oracle_experiment"]["timezone"]
            in_window = delivery.dt.tz_convert(zone).dt.date.eq(cutoff.dt.tz_convert(zone).dt.date)
            extension = config["xbid"].get("cross_midnight_minutes", 0)
            if extension:
                in_window |= delivery <= cutoff + pd.Timedelta(minutes=extension)
        else:
            in_window = delivery <= cutoff + pd.Timedelta(minutes=config["xbid"]["horizon_minutes"])
        if (not ((delivery > cutoff) & in_window).all()
                or not ((age_us > 0) & (age_us < window_us)).all()
                or (fills.signed_mwh.abs() > visible_mwh + 1e-9).any()):
            raise ValueError(f"{policy} fills violate the trading horizon or liquidity decay")
    settings = config["imbalance_dp_pilot"]
    if "xbid_surcharge_eur_per_mwh" in settings:
        surcharge = float(fills.signed_mwh.abs().sum()) * settings["xbid_surcharge_eur_per_mwh"]
        summary.update(xbid_surcharge_eur=surcharge, net_eur_after_xbid_surcharge=summary["net_eur"] - surcharge)
    if weight is not None:
        decisions = pd.read_csv(destination / "csv/xbid_decisions.csv").dropna(subset=["no_order_absolute_imbalance_mwh"])
        summary["cutoffs_with_forecast_imbalance"] = int(decisions.no_order_absolute_imbalance_mwh.gt(1e-8).sum())
        summary["cutoffs_reducing_forecast_imbalance"] = int((decisions.no_order_absolute_imbalance_mwh
                                                          - decisions.forecast_absolute_imbalance_mwh).gt(1e-8).sum())
        if settings.get("required_reduction_fraction") is not None:
            cap = decisions.no_order_absolute_imbalance_mwh * (1 - settings["required_reduction_fraction"])
            meets_cap = decisions.forecast_absolute_imbalance_mwh.le(cap + 1e-8)
            if (not np.allclose(decisions.imbalance_cap_mwh, cap, rtol=0, atol=1e-10)
                    or not decisions.imbalance_cap_met.isin([True, False]).all()
                    or not np.array_equal(decisions.imbalance_cap_met, meets_cap)
                    or not fills.cutoff_utc.isin(decisions.cutoff_utc[meets_cap]).all()):
                raise ValueError("A capped XBID execution did not respect the forecast imbalance requirement")
            summary.update(cutoffs_meeting_positive_imbalance_cap=int(
                    (meets_cap & decisions.no_order_absolute_imbalance_mwh.gt(1e-8)).sum()),
                cutoffs_without_qualifying_plan=int((~meets_cap).sum()))
        if (soft := settings.get("soft_imbalance_target")) is not None:
            target = (1 - soft["fraction"]) * decisions.no_order_absolute_imbalance_mwh
            miss = (decisions.forecast_absolute_imbalance_mwh - target).clip(lower=0.)
            np.testing.assert_allclose(decisions.soft_target_imbalance_mwh, target, atol=1e-8, rtol=0)
            np.testing.assert_allclose(decisions.soft_target_penalty_eur, soft["penalty_eur_per_mwh"] * miss,
                                       atol=1e-8, rtol=0)
            np.testing.assert_allclose(decisions.soft_objective_eur,
                                       decisions.net_plan_value_eur - decisions.soft_target_penalty_eur,
                                       atol=1e-8, rtol=0)
    print(f"{policy} audited for {len(daily)} delivery days", flush=True)
    return {"policy": label, "weight_eur_per_mwh": weight, "lookback_minutes": lookback, **summary}, daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 7, 2))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 7, 4))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lookback-minutes", type=int, default=60)
    parser.add_argument("--terminal-penalty-eur-per-mwh", type=float)
    args = parser.parse_args()
    if args.end < args.start or args.workers < 1 or not 1 <= args.lookback_minutes <= 60:
        parser.error("Require ordered delivery days, positive worker count and a 1–60 minute liquidity window")
    output = args.output.resolve()
    config = read_config(ROOT / "configs/research/da_ida1_xbid_2026.yaml", args.data_root.resolve(), 910,
                         args.start.isoformat(), args.end.isoformat(), 2)
    terminal_penalty = set_terminal_penalty(config, args.terminal_penalty_eur_per_mwh)
    config["imbalance_dp_pilot"] = {
        "source_sha256": file_sha256(Path(__file__)),
        "market_source_sha256": file_sha256(Path(__file__).with_name("run_xbid_quantile_backstop.py")),
        "lookback_minutes": args.lookback_minutes,
    }
    with batch_lock(output):
        check_coverage({910: config}, args.start, args.end)
        receipt = prepare(910, config, output)
        plan = {"farm": 910, "days": receipt["days"], "weights": WEIGHTS, "workers": args.workers,
                "liquidity_lookback_minutes": args.lookback_minutes,
                "terminal_inventory_penalty_eur_per_mwh": terminal_penalty,
                "commercial_horizon_minutes": config["xbid"]["horizon_minutes"], "status": "running"}
        _atomic_json(output / "study.json", plan)
        summaries, daily = [], []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                 initializer=initialize_worker) as workers:
            for job in as_completed([workers.submit(run_policy, policy, config, output, receipt) for policy in WEIGHTS]):
                summary, rows = job.result()
                summaries.append(summary)
                daily.append(rows[["net_profit_eur", "absolute_imbalance_mwh", "curtailment_mwh",
                                   "pv_realized_energy_mwh"]].assign(policy=summary["policy"]).reset_index())
        pd.DataFrame(summaries).sort_values("policy").to_csv(output / "audited_totals.csv", index=False)
        pd.concat(daily).sort_values(["delivery_day", "policy"]).to_csv(output / "audited_daily.csv", index=False)
        _atomic_json(output / "study.json", {**plan, "status": "complete"})


if __name__ == "__main__":
    main()
