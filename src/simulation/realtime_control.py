"""Physical MPC integration for the existing chronological auction runner."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from ..domain import DeliveryGrid, SolverSettings
from ..optimization.mpc import (CAUSAL_TRACKER, MpcAction, MpcControllerState,
    MpcInput, MpcSettings, OraclePrices, RESEARCH_MPC_POLICIES, solve_mpc)
from ..reporting.mpc_history import archive_completed_history, validate_mpc_history_settings
from .energy_price_inputs import (settlement_forecasts, transform_mpc_scenarios,
    conditional_terminal_value)
from .replay import execute_interval
from .battery_health import forecast_health_record, relative_terminal_soc
from .validation_diagnostics import mpc_validation_record


def provisional_ida3_orders(replay, day, products, cutoff, mode):
    """Read signed IDA3 forecasts from the known IDA2 snapshot for one delivery day."""
    submitted = replay.submitted[day]
    if mode == "submitted_only" or "IDA2" not in submitted or "IDA3" in submitted:
        return {}
    # Submission plans can drive dispatch as soon as the quantity binds.
    # Release their provisional IDA3 quantity to XBID at IDA2 publication.
    if getattr(replay, "reuse_ida_quantity_dispatch", False) and "IDA2" not in replay.known[day]:
        return {}
    participating = replay.config.get("gme_oracle_experiment", {}).get("participating_auctions")
    if participating is not None and "IDA3" not in participating:
        return {}
    daily = replay.daily[day]
    ida3 = next((event for event in daily["schedule"] if event.auction == "IDA3"), None)
    snapshot = replay.plan_snapshots[day].get("IDA2")
    if ida3 is None or not ida3.available or not snapshot or cutoff >= pd.Timestamp(ida3.submission_at):
        return {}
    eligible = {daily["grid"].interval_ids[t] for t in ida3.eligible_intervals}
    rows = {row["interval_id"]: row for row in snapshot}
    orders = {}
    for product in products:
        if product not in eligible:
            continue
        row = rows.get(product, {})
        if "planned_trade_IDA3_mwh" not in row:
            raise ValueError("IDA2 snapshot lacks the eligible provisional IDA3 order")
        source_cutoff = pd.Timestamp(row["optimizer_cutoff_utc"])
        if source_cutoff.tzinfo is None or source_cutoff > cutoff:
            raise ValueError("Provisional IDA3 plan is unavailable at the MPC cutoff")
        orders[product] = (float(row["planned_trade_IDA3_mwh"]), source_cutoff.tz_convert("UTC").isoformat())
    return orders


class RealtimeControl:
    """Retain issued actions and common plans without owning any market ledger."""

    def __init__(self, replay):
        # The real-time controller has not yet been adapted to the new health state.
        if replay.aging.mode == "linear_soh":
            raise ValueError("linear_soh is not yet supported by real-time MPC; use the grid-tracking controller")
        self.replay = replay
        self.settings = MpcSettings.from_config(replay.config)
        self.reference = replay.config.get("benchmark_policy", {}).get("controller")
        self.control_plant = replay.plant
        if replay.plant.battery.daily_cycle_limit_scope == "auction_only":
            self.control_plant = replace(replay.plant, battery=replace(replay.plant.battery, daily_cycle_limit_efc=None))
        self.state = MpcControllerState()
        self.horizon_history_mode = validate_mpc_history_settings(replay.config)
        self.history_archives = []
        self.scenario_artifact_cache = {}
        self.mpc_execution_policy = ("follow_battery_plan_recover_curtailment"
            if replay.config.get("execution", {}).get("mpc_curtailment_recovery", False)
            else "follow_battery_plan")

    def archive_completed(self, cutoff):
        """Spill finished delivery books while retaining the next midnight action."""
        if self.horizon_history_mode == "daily_parquet":
            completed = [day for day, daily in self.replay.daily.items()
                         if pd.Timestamp(daily["grid"].ends[-1]) <= pd.Timestamp(cutoff)]
            self.history_archives = archive_completed_history(self.replay.destination, self.state,
                                                               self.history_archives, completed)

    def forecast(self, cutoff, starts, context):
        """Always request eligible forecasts, including under an upper PV oracle."""
        return self.replay._forecast(cutoff, starts, context, causal=True)

    def planning_commitments(self, day, grid, cutoff):
        """Supplement binding positions with the eligible IDA2 forecast of IDA3 orders."""
        submitted = np.array([self.replay._position(key) for key in grid.interval_ids])
        mode = self.settings.provisional_ida3_mode
        forecasts = provisional_ida3_orders(self.replay, day, grid.interval_ids, cutoff, mode)
        provisional = np.array([forecasts[key][0] if key in forecasts else 0.0 for key in grid.interval_ids])
        evidence = {"mode": mode, "provisional_ida3_active": bool(forecasts),
                    "provisional_orders_are_binding": False}
        if forecasts:
            evidence.update(source_auction="IDA2", source_cutoff_utc=max(v[1] for v in forecasts.values()),
                            provisional_ida3_total_mwh=float(provisional.sum()))
        return submitted, provisional, evidence

    def _issue_tracker(self, product, cutoff, pv, provenance, commands, target, diagnostic=None):
        """Freeze forecast-based charge, discharge and PV utilization before delivery."""
        replay = self.replay
        i = replay.index[product]
        _, result = execute_interval(state=replay.state, start=replay.grid.starts[i], end=replay.grid.ends[i],
            pv_ac_mw=pv, requested_charge_mw=commands[0], requested_discharge_mw=commands[1],
            requested_curtailment_mw=commands[2], plant=replay.plant, degradation_settings=replay.aging,
            dispatch_policy="track_committed_grid", grid_target_mw=target)
        fraction = result["pv_injection_mw"] / pv if pv else 1.0
        action = MpcAction(product, cutoff.isoformat(), result["charge_mw"], result["discharge_mw"], fraction)
        self._pending(action, {**provenance, "pv_ac_forecast_mw": pv}, None, diagnostic)

    def issue(self, index, cutoff):
        """Solve with the selected current-PV information and issue only its first action."""
        replay = self.replay
        product = replay.grid.interval_ids[index]
        day = replay.day_for_product[product]
        daily = replay.daily[day]
        local = index - replay.day_offsets[day]
        grid = DeliveryGrid(daily["grid"].interval_ids[local:], daily["grid"].starts[local:], daily["grid"].ends[local:])
        if self.reference == "rt1":
            grid = DeliveryGrid(grid.interval_ids[:1], grid.starts[:1], grid.ends[:1])
        deterministic, provenance = self.forecast(cutoff, pd.DatetimeIndex(grid.starts), "realtime_mpc")
        if replay.aging.mode == "naumann_lfp":
            provenance["battery_health_observed_at_cutoff"] = asdict(replay.state.battery_health)
        commands, detail, _, target = replay._commands(product)
        # The optional information-matched tracker uses forecast feedback once, at issuance.
        if replay.dispatch_policy == CAUSAL_TRACKER:
            self._issue_tracker(product, cutoff, float(deterministic[0]), provenance, commands, target)
            return
        values, ids = deterministic[None, :], ("deterministic",)
        if replay.dispatch_policy.startswith("ensemble_mpc"):
            from .continuous_inputs import ensemble_at_cutoff

            weather, members, info = ensemble_at_cutoff(daily,
                replay.prepared["provenance"]["pv_ensemble"][day], cutoff, grid.starts)
            weather_ids = tuple(f"weather_{member}" for member in members)
            values = np.vstack((values, weather)) if self.settings.ensemble_include_deterministic_member else weather
            ids = ids + weather_ids if self.settings.ensemble_include_deterministic_member else weather_ids
            if self.reference == "ensemble_mean":
                values, ids = weather.mean(axis=0, keepdims=True), ("weather_mean",)
            provenance.update(ensemble_vintage_utc=info["forecast_vintage_utc"],
                              ensemble_available_at_utc=info["available_at_utc"])
        weights = self.settings.scenario_weights if replay.dispatch_policy.startswith("ensemble_mpc") else None
        if weights is not None and set(weights) != set(ids):
            raise ValueError("MPC scenario_weights must identify every represented scenario exactly")
        probabilities = np.full(len(ids), 1 / len(ids)) if weights is None else np.array([weights[key] for key in ids])
        commitments, provisional_ida3, commitment_evidence = self.planning_commitments(day, grid, cutoff)
        planning_positions = commitments + provisional_ida3
        provenance["planning_commitments"] = commitment_evidence
        prices = (settlement_forecasts(replay, daily, cutoff, pd.DatetimeIndex(grid.starts), len(ids))
            if replay.dispatch_policy in RESEARCH_MPC_POLICIES else None)
        law, prices, _, scenario_evidence = transform_mpc_scenarios(replay.config, grid, cutoff,
            replay.plant, values, ids, probabilities, planning_positions, prices,
            artifact_cache=self.scenario_artifact_cache)
        values, ids, probabilities = law.pv_ac_mw, law.scenario_ids, law.weights
        if self.settings.recourse_mode == "first_action_only" and ids[0] != "deterministic":
            raise ValueError("First-action-only MPC requires the deterministic member for its shadow projection")
        provenance["scenario_design"] = scenario_evidence
        forecast_values = values.copy()
        current_pv = None
        if self.settings.current_pv_information == "realized_interval_average":
            # User-selected retrospective information: no later actual PV is copied.
            current_pv = float(replay.prepared["full_realized_pv"][index])
            values = values.copy()
            values[:, 0] = current_pv
        # Only this marked pathway retrieves future settlement prices for the optimizer.
        oracle = None
        if replay.dispatch_policy.endswith("price_oracle"):
            end = index + len(grid.interval_ids)
            negative = replay.prepared.get("imbalance_negative_prices_eur_per_mwh")
            oracle = OraclePrices(replay.prepared["imbalance_prices_eur_per_mwh"][index:end],
                None if negative is None else negative[index:end],
                {"noncausal": True, "source": "actual_NORD_settlement",
                 "settlement": {**replay.prepared["provenance"].get("settlement", {}),
                     "status": "explicitly_disclosed_noncausal_mpc_oracle",
                     "supplied_to_optimizer": True}})
        target_soc, minimum_soc = relative_terminal_soc(replay.config.get("state", {}), replay.aging.mode)
        target_mwh = replay.prepared["terminal_energy_mwh"] if day == replay.days[-1] else None
        if target_soc is not None:
            target_mwh = None
        if day != replay.days[-1]:
            target_soc = None
        minimum_mwh = replay.prepared["terminal_minimum_energy_mwh"] if minimum_soc is None else None
        if self.reference == "rt1" and grid.ends[-1] != daily["grid"].ends[-1]:
            # The myopic law never moves a midnight constraint onto the current quarter.
            target_mwh = minimum_mwh = target_soc = minimum_soc = None
        inputs = MpcInput(cutoff, grid, self.control_plant, replay.state,
            commitments, values, ids, probabilities,
            replay.aging, policy=replay.dispatch_policy, settings=self.settings,
            import_fee_eur_per_mwh=replay.trading["grid_import_fee_eur_per_mwh"],
            hard_terminal_target_mwh=target_mwh,
            hard_terminal_minimum_mwh=minimum_mwh,
            hard_terminal_target_soc_percent=target_soc,
            hard_terminal_minimum_soc_percent=minimum_soc,
            forecast_provenance=provenance, oracle=oracle, current_realized_pv_mw=current_pv,
            price_forecast=prices,
            terminal_value=conditional_terminal_value(replay, daily, cutoff, grid.ends[-1]),
            provisional_ida3_mwh=provisional_ida3)
        result = solve_mpc(inputs, SolverSettings(**replay.config["solver"]))
        validation_mode = replay.config.get("continuous_optimization", {}).get("validation_diagnostics", "full")
        validation_record = mpc_validation_record(result.diagnostics, validation_mode, has_plan=result.plan is not None)
        diagnostic = {**validation_record, "delivery_day": day, "interval_id": product,
                      "current_pv_observation_source": ("initial_frozen_forecast_fallback"
                          if current_pv is not None and product in daily.get("pv_provenance", {}).get("realized_power_fallback_interval_ids", [])
                          else "effective_realized_interval_average" if current_pv is not None else "forecast"),
                      "solve_id": f"{replay.dispatch_policy}:{cutoff.isoformat()}"}
        self.state.solves.append(diagnostic)
        if replay.progress and (local % 16 == 0 or result.plan is None):
            replay.progress(f"MPC {replay.dispatch_policy}: {cutoff.isoformat()}; "
                f"{len(grid.interval_ids)} intervals, {len(ids)} scenarios; {result.status}; "
                f"Gurobi {diagnostic.get('runtime_seconds', 0):.3f}s")
        if result.plan is None and replay.config.get("benchmark_policy"):
            reason = diagnostic.get("failure_reason", result.status)
            self._issue_tracker(product, cutoff, float(deterministic[0]),
                {**provenance, "mpc_fallback": True, "fallback_reason": reason}, commands, target, diagnostic)
            self.state.latest_plan = {}
            return
        if result.plan is None:
            replay.pending[product] = {"commands": commands, "detail": {**detail,
                "mpc_fallback": True, "mpc_failure_reason": diagnostic.get("failure_reason", result.status),
                "current_realized_pv_mw": current_pv,
                **provenance}, "policy": "track_committed_grid", "target": target}
            self.state.outstanding_action = dict(replay.pending[product])
            self.state.issued_actions.append({"interval_id": product, "issued_at": cutoff.isoformat(),
                "dispatch_policy": "track_committed_grid", "grid_target_mw": target,
                "charge_mw": commands[0], "discharge_mw": commands[1],
                "pv_utilization_fraction": None, "fallback_reason": diagnostic.get("failure_reason", result.status),
                "solve_id": diagnostic["solve_id"], **provenance})
            return
        plan = result.plan
        current_plan = {}
        # The first action is common. Adaptive rows after it are a labelled
        # representative shadow path; every conditional command is saved below.
        for t, action in enumerate(plan.actions):
            row = {**asdict(action), "solve_id": diagnostic["solve_id"], "delivery_day": day,
                "interval_start_utc": str(grid.starts[t]), "interval_end_utc": str(grid.ends[t]),
                "energy_start_mwh": float(plan.energy_mwh[t]), "energy_end_mwh": float(plan.energy_mwh[t + 1]),
                "submitted_commitment_mwh": float(commitments[t]),
                "provisional_ida3_mwh": float(provisional_ida3[t]),
                "planning_position_mwh": float(planning_positions[t]),
                "expected_absolute_imbalance_mwh": float(plan.expected_absolute_imbalance_by_interval_mwh[t]),
                "expected_shortfall_mwh": float(plan.expected_shortfall_by_interval_mwh[t]),
                "future_plan_role": ("representative_shadow_path" if plan.scenario_actions is not None
                    else "common_open_loop_controls"),
                "representative_scenario_id": ids[plan.representative_path_index], **provenance}
            row.update(forecast_health_record(plan.aging_arrays, t, plan.representative_path_index,
                replay.plant.battery, replay.aging, energy_start=plan.energy_mwh[t],
                energy_end=plan.energy_mwh[t + 1]))
            current_plan[action.interval_id] = row
            self.state.plans.append(row)
            for s, scenario in enumerate(ids):
                self.state.scenarios.append({"solve_id": diagnostic["solve_id"], "interval_id": action.interval_id,
                    "delivery_day": day,
                    "scenario_id": scenario, "weight": float(probabilities[s]), "pv_ac_mw": float(values[s, t]),
                    "weather_forecast_pv_ac_mw": float(forecast_values[s, t]),
                    "pv_input_role": "realized_current_interval" if t == 0 and current_pv is not None else "forecast",
                    "grid_mw": float(plan.grid_mw[s, t]), "imbalance_mwh": float(plan.imbalance_mwh[s, t]),
                    "submitted_commitment_mwh": float(commitments[t]),
                    "provisional_ida3_mwh": float(provisional_ida3[t]),
                    "planning_position_mwh": float(planning_positions[t]),
                    **({"charge_mw": float(plan.scenario_actions[s, t, 0]),
                        "discharge_mw": float(plan.scenario_actions[s, t, 1]),
                        "pv_utilization_fraction": float(plan.scenario_actions[s, t, 2]),
                        "energy_start_mwh": float(plan.scenario_energy_mwh[s, t]),
                        "energy_end_mwh": float(plan.scenario_energy_mwh[s, t + 1]),
                        "control_node": plan.control_nodes[s][t]}
                       if plan.scenario_actions is not None else {}),
                    **({"forecast_positive_price_eur_per_mwh": float(prices.positive_eur_per_mwh[s, t]),
                        "forecast_negative_price_eur_per_mwh": float((prices.positive_eur_per_mwh
                            if prices.negative_eur_per_mwh is None else prices.negative_eur_per_mwh)[s, t])}
                       if prices is not None else {}),
                    **forecast_health_record(plan.aging_arrays, t, s, replay.plant.battery,
                        replay.aging,
                        energy_start=(plan.scenario_energy_mwh[s, t] if plan.scenario_energy_mwh is not None
                                      else plan.energy_mwh[t]),
                        energy_end=(plan.scenario_energy_mwh[s, t + 1] if plan.scenario_energy_mwh is not None
                                    else plan.energy_mwh[t + 1]))})
        self.state.latest_plan = current_plan
        self._pending(plan.actions[0], {**provenance, "pv_ac_forecast_mw": float(deterministic[0])}, current_plan[product], diagnostic)

    def _pending(self, action, provenance, planned, diagnostic):
        """Freeze the physical action independently of subsequent auction events."""
        replay = self.replay
        health_forecast = ({} if planned is None else {key: value for key, value in planned.items()
            if key.startswith("forecast_") or key.startswith("nominal_soc_") or key == "battery_health_role"})
        detail = {"auction": "realtime_mpc", "optimizer_cutoff_utc": action.issued_at, **provenance,
                  **health_forecast,
                  "pv_utilization_fraction": action.pv_utilization_fraction,
                  "mpc_solve_id": None if diagnostic is None else diagnostic["solve_id"],
                  "current_realized_pv_mw": None if diagnostic is None else diagnostic.get("current_realized_pv_mw"),
                  "soc_end_mwh": None if planned is None else planned["energy_end_mwh"],
                  "expected_absolute_imbalance_mwh": None if planned is None else planned["expected_absolute_imbalance_mwh"],
                  "expected_shortfall_mwh": None if planned is None else planned["expected_shortfall_mwh"]}
        replay.pending[action.interval_id] = {"commands": [action.charge_mw, action.discharge_mw, 0.0],
            "detail": detail, "policy": self.mpc_execution_policy, "target": replay._position(action.interval_id)
                / replay.grid.delta_hours[replay.index[action.interval_id]]}
        self.state.outstanding_action = asdict(action)
        self.state.issued_actions.append({**asdict(action), "dispatch_policy": self.mpc_execution_policy,
            "grid_target_mw": replay.pending[action.interval_id]["target"],
            "solve_id": detail["mpc_solve_id"], **provenance, **health_forecast})

    def projection_commands(self, product, pv):
        """Replay a locked action or the last MPC plan, never solve hypothetical MPCs."""
        replay = self.replay
        if product in replay.pending:
            pending = replay.pending[product]
            commands = list(pending["commands"])
            detail = pending["detail"]
            fraction = detail.get("pv_utilization_fraction")
            if fraction is not None:
                commands[2] = (1 - fraction) * pv
            return commands, detail, pending["policy"], pending["target"]
        row = self.state.latest_plan.get(product)
        target = replay._position(product) / replay.grid.delta_hours[replay.index[product]]
        if row is not None:
            return (row["charge_mw"], row["discharge_mw"], (1 - row["pv_utilization_fraction"]) * pv), {
                "auction": "realtime_mpc", "mpc_solve_id": row["solve_id"],
                "future_plan_role": row.get("future_plan_role", "common_open_loop_controls"),
                "representative_scenario_id": row.get("representative_scenario_id")}, self.mpc_execution_policy, target
        # Coverage gaps are explicit forecast-only tracking rollouts, not invented commands.
        commands, detail, _, _ = replay._commands(product)
        return commands, {**detail, "projection_fallback": "MPC plan does not cover interval"}, "track_committed_grid", target

    def projection_pv(self, product, deterministic_forecast):
        """Use a previously disclosed current PV scalar; never read future actuals."""
        pending = self.replay.pending.get(product, {})
        known = pending.get("detail", {}).get("current_realized_pv_mw")
        if known is not None:
            return float(known), "disclosed_current_interval_realized_pv"
        return deterministic_forecast, "eligible_deterministic_forecast"
