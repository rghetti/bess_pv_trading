"""Generate and account for XBID corrections from the future deterministic MPC plan."""

from __future__ import annotations

from dataclasses import replace
from itertools import groupby
import json

import numpy as np
import pandas as pd

from ..data import config_path
from ..domain import AcceptedTrade, DeliveryGrid, SolverSettings
from ..optimization.market_regime import configured_auction_product_groups
from ..optimization.mpc import MpcInput, MpcSettings, solve_mpc
from ..transaction_fees import account_trade_fees
from .realtime_control import provisional_ida3_orders
from .replay import execute_interval
from .synthetic import write_json
from .xbid_market import LOT_MWH, XbidMarket, quantize_mwh


REQUEST_COLUMNS = (
    "cutoff_utc", "interval_id", "delivery_start_utc", "binding_position_mwh",
    "provisional_ida3_mwh", "planning_position_mwh",
    "provisional_ida3_source_cutoff_utc", "provisional_ida3_source_auction",
    "planned_grid_mwh", "planned_curtailment_mwh", "poi_headroom_mwh", "binding_limited_desired_mwh",
    "recoverable_curtailment_mwh", "residual_mwh", "desired_mwh", "requested_mwh", "available_mwh", "filled_mwh",
)
TRACKER_REQUEST_COLUMNS = (
    "adviser_policy", "optimized_signed_lots", "available_buy_lots", "available_sell_lots",
    "forecast_pv_mw", "planned_charge_mw", "planned_discharge_mw", "planned_energy_start_mwh",
    "planned_energy_end_mwh", "planned_imbalance_after_trade_mwh",
)
PROVISIONAL_COLUMNS = (
    "cutoff_utc", "interval_id", "delivery_start_utc", "provisional_ida3_mwh",
    "provisional_ida3_source_cutoff_utc", "provisional_ida3_source_auction",
)
FILL_COLUMNS = (
    "cutoff_utc", "interval_id", "delivery_start_utc", "row_id", "signed_mwh",
    "price_eur_per_mwh", "cashflow_eur", "trade_id", "transaction_fee_eur",
)


class XbidControl:
    """Keep market decisions independent of the actual greedy control for the current quarter."""

    def __init__(self, replay):
        settings = replay.config["xbid"]
        self.adviser_policy = settings.get("adviser_policy", "dispatch_residual")
        if self.adviser_policy not in {"dispatch_residual", "tracker_lot_milp", "forecast_only", "forecast_soc",
                                       "rolling_intrinsic_dp", "forecast_reservation"}:
            raise ValueError(f"Unknown XBID adviser policy {self.adviser_policy!r}")
        allowed = {"track_committed_grid", "causal_track_committed_grid", "deterministic_mpc"}
        if replay.dispatch_policy not in allowed or replay.perfect:
            raise ValueError("XBID requires a supported forecast-only controller")
        if self.adviser_policy in {"tracker_lot_milp", "rolling_intrinsic_dp", "forecast_reservation"} and replay.dispatch_policy != "track_committed_grid":
            raise ValueError("This XBID adviser models greedy grid tracking")
        if replay.aging.mode != "constant_throughput":
            raise ValueError("The XBID deterministic adviser requires throughput wear")
        self.mpc_settings = MpcSettings.from_config(replay.config)
        if self.mpc_settings.current_pv_information != "forecast":
            raise ValueError("XBID requires forecast-only PV information")
        self.planning_horizon_policy = settings.get("planning_horizon_policy", "legacy_remainder_of_day")
        if self.planning_horizon_policy not in {"trading_window", "legacy_remainder_of_day"}:
            raise ValueError("Unknown XBID planning horizon policy")
        self.terminal_soc_policy = settings.get("terminal_soc_policy", "legacy_horizon_end")
        if self.terminal_soc_policy not in {"midnight_in_trading_window", "legacy_horizon_end"}:
            raise ValueError("Unknown XBID terminal SOC policy")
        if self.terminal_soc_policy == "midnight_in_trading_window" and self.mpc_settings.terminal_inventory_mode != "soft_target":
            raise ValueError("Midnight XBID SOC valuation requires a configured soft target")
        self.remainder_of_delivery_day = settings.get("remainder_of_delivery_day", False)
        self.horizon = pd.Timedelta(minutes=settings["horizon_minutes"])
        if self.horizon <= pd.Timedelta(0):
            raise ValueError("XBID horizon_minutes must be positive")
        prepared_market = replay.prepared.get("xbid_market")
        if prepared_market is None:
            prepared_market = XbidMarket.from_database(config_path(replay.config, settings["database"]),
                replay.days[0], replay.days[-1], settings["seed"])
        if "seed" in settings:
            self.pool = prepared_market.fork(seed=settings["seed"], liquidity_fraction=settings.get("liquidity_fraction", 1.0))
        else:
            self.pool = prepared_market.fork()
        priority, decay = settings.get("execution_priority", "random"), settings.get("depth_decay", "none")
        if priority not in {"random", "best_price"} or decay not in {"none", "linear_60min"}:
            raise ValueError("Unknown XBID execution priority or lifetime decay")
        if self.adviser_policy in {"forecast_reservation", "rolling_intrinsic_dp"} and priority != "best_price":
            raise ValueError("Price-aware XBID orders require deterministic best-price execution")
        if priority != "random" or decay != "none":
            self.pool.configure_execution(price_priority=priority == "best_price", linear_depth_decay=decay == "linear_60min")
        if self.adviser_policy == "forecast_reservation":
            from .xbid_reservation import ReservationForecasts
            self.reservation_forecasts = ReservationForecasts(replay.prepared["energy_price_provider"], replay.daily)
        self.replay = replay
        self.advisory_plant = replace(replay.plant,
            battery=replace(replay.plant.battery, daily_cycle_limit_efc=None))
        self.positions = {}
        self.decisions = []
        self.requests = []
        self.fills = []
        self.provisional_rows = []

    def checkpoint(self):
        return {"pool": self.pool.checkpoint(), "decisions": self.decisions,
                "requests": self.requests, "fills": self.fills, "provisional": self.provisional_rows}

    def restore(self, saved):
        """Rebuild binding XBID volumes from immutable executions on restart."""
        self.pool.restore(saved["pool"])
        self.decisions = saved["decisions"]
        self.requests = saved["requests"]
        self.fills = saved["fills"]
        self.provisional_rows = saved["provisional"]
        self.positions = {}
        for fill in self.fills:
            product = fill["interval_id"]
            self.positions[product] = self.positions.get(product, 0.0) + fill["signed_mwh"]

    def correct(self, index, cutoff):
        """Project the locked current action, then price-take against available future liquidity."""
        replay = self.replay
        full = replay.grid
        first = index + 1
        # Include starts at the exact trading-window endpoint and only scored delivery products.
        delivery_starts = replay.starts[:len(full.interval_ids)]
        intrinsic = self.adviser_policy == "rolling_intrinsic_dp"
        remainder = self.remainder_of_delivery_day
        local_day = cutoff.tz_convert("Europe/Rome").normalize()
        midnight = (local_day + pd.DateOffset(days=1)).tz_convert("UTC")
        if remainder:
            extension = pd.Timedelta(minutes=replay.config["xbid"].get("cross_midnight_minutes", 0))
            window_end = max(midnight, cutoff + extension)
            crosses_midnight = extension > pd.Timedelta(0) and cutoff + extension >= midnight
            stop = delivery_starts.searchsorted(window_end, side="right" if crosses_midnight else "left")
        elif intrinsic:
            # MI-XBID can already offer the following local delivery day.
            following_midnight = cutoff.tz_convert("Europe/Rome").normalize() + pd.DateOffset(days=2)
            stop = delivery_starts.searchsorted(following_midnight, side="left")
        else:
            stop = delivery_starts.searchsorted(cutoff + self.horizon, side="right")
        open_starts = self.pool.open_products(cutoff, delivery_starts[first:stop])
        midnight_in_window = remainder or (cutoff < midnight <= cutoff + self.horizon)
        if intrinsic:
            midnight_in_window = bool(len(open_starts) and midnight <= open_starts[-1] + pd.Timedelta(minutes=15))
        decision = {"cutoff_utc": cutoff.isoformat(), "current_interval_id": full.interval_ids[index],
                    "current_energy_mwh": replay.state.energy_mwh, "open_products": len(open_starts),
                    "commercial_window": ("remainder_of_delivery_day" if remainder else
                                          "all_open_delivery_products" if intrinsic else "fixed_lead"),
                    "planning_horizon_policy": self.planning_horizon_policy,
                    "terminal_soc_policy": self.terminal_soc_policy, "next_midnight_utc": midnight.isoformat(),
                    "midnight_in_trading_window": midnight_in_window, "soft_target_applied": False,
                    "soft_target_boundary_index": None, "soft_target_boundary_utc": None,
                    "soft_target_energy_mwh": None, "soft_target_forecast_energy_mwh": None,
                    "soft_target_cost_eur": None, "horizon_intervals": 0,
                    "provisional_ida3_products": 0, "provisional_ida3_signed_mwh": 0.0,
                    "provisional_ida3_gross_mwh": 0.0, "provisional_ida3_source_cutoffs_utc": "",
                    "tradable_provisional_ida3_products": 0, "tradable_provisional_ida3_gross_mwh": 0.0,
                    "tradable_provisional_ida3_signed_mwh": 0.0}
        self.decisions.append(decision)
        tracker = self.adviser_policy == "tracker_lot_milp"
        if tracker:
            decision.update(adviser_policy=self.adviser_policy, has_plan=False,
                            horizon_start_utc=None, horizon_end_utc=None)
        if not len(open_starts):
            decision["status"] = "no_open_products"
            return

        # Each modeled product includes its entire delivery interval. Closed and
        # illiquid quarters still carry battery energy.
        horizon_stop = stop
        if intrinsic:
            horizon_stop = delivery_starts.get_loc(open_starts[-1]) + 1
            decision["planning_horizon_policy"] = "all_open_delivery_products"
        elif self.planning_horizon_policy == "legacy_remainder_of_day":
            day = replay.day_for_product[full.interval_ids[index]]
            day_stop = replay.day_offsets[day] + len(replay.daily[day]["grid"].interval_ids)
            horizon_stop = max(day_stop, delivery_starts.get_loc(open_starts[-1]) + 1)
        horizon = DeliveryGrid(full.interval_ids[first:horizon_stop],
                               full.starts[first:horizon_stop], full.ends[first:horizon_stop])
        pv, provenance = replay._forecast(cutoff, delivery_starts[index:horizon_stop], "xbid_advisory", causal=True)
        locked = replay.pending[full.interval_ids[index]]
        charge, discharge, curtailment = locked["commands"]
        utilization = locked.get("detail", {}).get("pv_utilization_fraction")
        if utilization is not None:
            curtailment = (1 - utilization) * float(pv[0])
        projected, _ = execute_interval(state=replay.state, start=full.starts[index], end=full.ends[index],
            pv_ac_mw=float(pv[0]), requested_charge_mw=charge, requested_discharge_mw=discharge,
            requested_curtailment_mw=curtailment, plant=replay.plant, degradation_settings=replay.aging,
            dispatch_policy=locked["policy"], grid_target_mw=locked["target"],
            numerical_tolerance=replay.numerical_tolerances.physical_absolute)

        # Only the last observed state and this forecast were known at cutoff. The solver clock
        # is the start of its first modeled (future) quarter under the MPC state/grid contract.
        commitments = np.array([replay._position(key) for key in horizon.interval_ids])
        forecasts = {}
        for delivery_day, products in groupby(horizon.interval_ids, key=replay.day_for_product.__getitem__):
            forecasts.update(provisional_ida3_orders(replay, delivery_day, products, cutoff,
                                                     self.mpc_settings.provisional_ida3_mode))
        provisional = np.zeros(len(commitments))
        open_set = set(open_starts)
        tradable = []
        for t, (key, start) in enumerate(zip(horizon.interval_ids, horizon.starts)):
            if key not in forecasts:
                continue
            quantity, source = forecasts[key]
            provisional[t] = quantity
            if start in open_set:
                tradable.append(quantity)
            self.provisional_rows.append(dict(cutoff_utc=cutoff.isoformat(), interval_id=key,
                delivery_start_utc=start.isoformat(), provisional_ida3_mwh=quantity,
                provisional_ida3_source_cutoff_utc=source, provisional_ida3_source_auction="IDA2"))
        decision.update(provisional_ida3_products=len(forecasts),
            provisional_ida3_signed_mwh=float(provisional.sum()), provisional_ida3_gross_mwh=float(abs(provisional).sum()),
            provisional_ida3_source_cutoffs_utc=",".join(sorted({source for _, source in forecasts.values()})),
            tradable_provisional_ida3_products=len(tradable), tradable_provisional_ida3_signed_mwh=sum(tradable),
            tradable_provisional_ida3_gross_mwh=sum(map(abs, tradable)))
        # The locked current quarter ends at boundary zero. A target there charges a
        # constant projected deviation; it cannot steer a future battery action.
        if self.adviser_policy in {"forecast_only", "forecast_soc"}:
            decision.update(adviser_policy=self.adviser_policy, status="rule", has_plan=False,
                horizon_intervals=len(horizon.starts), **provenance)
            self._correct_forecast(cutoff, horizon, projected, pv[1:], open_set, commitments, provisional, forecasts)
            return
        mpc_settings = self.mpc_settings
        target_index = None
        if self.terminal_soc_policy == "midnight_in_trading_window":
            boundaries = pd.DatetimeIndex((horizon.starts[0], *horizon.ends))
            if midnight_in_window and midnight in boundaries:
                target_index = int(boundaries.get_loc(midnight))
            else:
                mpc_settings = replace(mpc_settings, terminal_inventory_mode="none")
        inputs = MpcInput(horizon.starts[0], horizon, self.advisory_plant, projected, commitments,
            pv[None, 1:], ("deterministic",), np.ones(1), replay.aging, settings=mpc_settings,
            import_fee_eur_per_mwh=replay.trading["grid_import_fee_eur_per_mwh"], forecast_provenance=provenance,
            provisional_ida3_mwh=provisional, information_cutoff=cutoff, soft_target_boundary_index=target_index)
        decision["horizon_intervals"] = len(horizon.starts)
        if mpc_settings.terminal_inventory_mode == "soft_target":
            target_index = inputs.inventory_cost_index
            target_boundary = horizon.starts[0] if target_index == 0 else horizon.ends[target_index - 1]
            decision.update(soft_target_applied=True, soft_target_boundary_index=target_index,
                soft_target_boundary_utc=pd.Timestamp(target_boundary).isoformat(),
                soft_target_energy_mwh=self.advisory_plant.battery.capacity_mwh * mpc_settings.terminal_soc_target_percent / 100)
        if self.adviser_policy == "forecast_reservation":
            self._correct_reservation(cutoff, inputs, open_set, commitments, provisional, forecasts, decision)
            return
        solver = SolverSettings(**replay.config["solver"])
        if intrinsic:
            from ..optimization.xbid_intrinsic import solve_rolling_intrinsic

            buy_ladders, sell_ladders = [], []
            for t, start in enumerate(horizon.starts):
                lower, upper = self._order_bounds(horizon.interval_ids[t], horizon.delta_hours[t], commitments[t])
                for side, cap, ladders in (("buy", -lower, buy_ladders), ("sell", upper, sell_ladders)):
                    max_lots = self._lot_capacity(cap)
                    ladders.append(self.pool.price_ladder(cutoff, start, side, max_lots=max_lots)
                                   if start in open_set and max_lots else ())
            buy_lots = [sum(n for _, n in ladder) for ladder in buy_ladders]
            sell_lots = [sum(n for _, n in ladder) for ladder in sell_ladders]
            month = replay.fees.month(cutoff)
            prior_fee_volume = replay.fees.starting_volume(replay.market.transaction_fee_state, month)
            marginal_fee = replay.fees.increment(month, prior_fee_volume, LOT_MWH) / LOT_MWH
            result = solve_rolling_intrinsic(inputs, buy_ladders, sell_ladders, fee_eur_per_mwh=marginal_fee)
            decision.update(adviser_policy=self.adviser_policy, intrinsic_marginal_fee_eur_per_mwh=marginal_fee,
                            products_with_requestable_depth=sum(bool(b or s) for b, s in zip(buy_lots, sell_lots)))
            decision.update({f"intrinsic_{key}": value for key, value in result.diagnostics.items()})
        elif tracker:
            from ..optimization.xbid_tracker import solve_xbid_tracker

            # Both capacities are as seen at the cutoff and expressed from the farm's
            # perspective. Closed quarters remain in the physical horizon with zero lots.
            buy_lots = np.zeros(len(commitments), dtype=int)
            sell_lots = np.zeros(len(commitments), dtype=int)
            for start in open_starts:
                t = delivery_starts.get_loc(start) - first
                buy_lots[t] = self.pool.available_lots(cutoff, start, "buy")
                sell_lots[t] = self.pool.available_lots(cutoff, start, "sell")
            if getattr(replay, "step_policy", False):
                for start in open_starts:
                    t = delivery_starts.get_loc(start) - first
                    lower, upper = self._order_bounds(horizon.interval_ids[t], horizon.delta_hours[t], commitments[t])
                    buy_lots[t] = min(buy_lots[t], self._lot_capacity(-lower))
                    sell_lots[t] = min(sell_lots[t], self._lot_capacity(upper))
            result = solve_xbid_tracker(inputs, buy_lots, sell_lots, solver)
            diagnostic = result.diagnostics
            for key in ("primary_certified", "curtailment_certified", "volume_certified", "selected_stage",
                        "mip_gap", "primary_cap_tolerance_eur", "curtailment_cap_tolerance_mwh",
                        "zero_trade_primary_cost_eur", "runtime_seconds"):
                decision["tracker_" + key] = diagnostic.get(key)
            decision["tracker_stages_json"] = json.dumps(diagnostic.get("stages", []))
            decision["tracker_validation_residuals_json"] = json.dumps(diagnostic.get("validation_residuals", {}))
        else:
            result = solve_mpc(inputs, solver)
        decision.update(status=result.status, has_plan=result.plan is not None,
            runtime_seconds=result.diagnostics.get("runtime_seconds"),
            horizon_start_utc=pd.Timestamp(horizon.starts[0]).isoformat(),
            horizon_end_utc=pd.Timestamp(horizon.ends[-1]).isoformat(),
            projected_energy_mwh=projected.energy_mwh, current_forecast_pv_mw=float(pv[0]),
            current_binding_position_mwh=locked["target"] * full.delta_hours[index],
            current_requested_charge_mw=charge, current_requested_discharge_mw=discharge,
            current_requested_curtailment_mw=curtailment, **provenance)
        if result.plan is None:
            decision["failure_reason"] = result.diagnostics.get("failure_reason", result.status)
            return
        plan = result.plan
        if tracker:
            terminal_cost = plan.terminal_cost_eur
            decision.update(tracker_primary_cost_eur=plan.primary_cost_eur, tracker_wear_cost_eur=plan.wear_cost_eur,
                tracker_terminal_cost_eur=terminal_cost, tracker_curtailment_mwh=plan.total_curtailment_mwh,
                tracker_gross_trade_mwh=plan.gross_trade_mwh,
                tracker_absolute_imbalance_mwh=float(np.abs(plan.imbalance_mwh).sum()),
                tracker_first_absolute_imbalance_mwh=float(abs(plan.imbalance_mwh[0])),
                tracker_import_cost_eur=float(np.sum(np.maximum(-plan.grid_mw, 0) * horizon.delta_hours)
                                              * inputs.import_fee_eur_per_mwh))
            if diagnostic.get("failure_reason"):
                decision["failure_reason"] = diagnostic["failure_reason"]
        elif intrinsic:
            terminal_cost = plan.terminal_cost_eur
        else:
            terminal_cost = plan.components["terminal_cost_eur"] if decision["soft_target_applied"] else 0.0
        decision["soft_target_cost_eur"] = terminal_cost if decision["soft_target_applied"] else 0.0
        if decision["soft_target_applied"]:
            decision["soft_target_forecast_energy_mwh"] = float(plan.energy_mwh[target_index])
        for start in open_starts:
            t = delivery_starts.get_loc(start) - first
            duration = horizon.delta_hours[t]
            if tracker or intrinsic:
                # All open quarters enter the DP and are counted at the cutoff. There is no
                # order to log for a product without requestable depth in either direction.
                if intrinsic and not buy_lots[t] and not sell_lots[t]:
                    continue
                lots = int(plan.signed_lots[t])
                requested = lots * LOT_MWH
                grid_mwh = float(plan.grid_mw[t]) * duration
                curtailment_mwh = float(plan.curtailment_mw[t]) * duration
                side_capacity = sell_lots[t] if lots > 0 else buy_lots[t]
                available = side_capacity * LOT_MWH if lots else 0.0
                evidence = dict(adviser_policy=self.adviser_policy, optimized_signed_lots=lots,
                    available_buy_lots=int(buy_lots[t]), available_sell_lots=int(sell_lots[t]),
                    forecast_pv_mw=float(pv[t + 1]), planned_charge_mw=float(plan.charge_mw[t]),
                    planned_discharge_mw=float(plan.discharge_mw[t]), planned_energy_start_mwh=float(plan.energy_mwh[t]),
                    planned_energy_end_mwh=float(plan.energy_mwh[t + 1]),
                    planned_imbalance_after_trade_mwh=float(plan.imbalance_mwh[t]))
            else:
                grid_mwh = float(plan.grid_mw[0, t]) * duration
                curtailment_mwh = max(0.0, (1 - plan.actions[t].pv_utilization_fraction) * pv[t + 1] * duration)
                headroom = max(0.0, replay.plant.poi_export_mw * duration - grid_mwh)
                recoverable = min(curtailment_mwh, headroom)
                desired = grid_mwh - inputs.planning_position_mwh[t] + recoverable
                # If a provisional auction changes, the immediately binding position
                # plus this fill must still respect the physical connection.
                limited = np.clip(desired, *self._order_bounds(horizon.interval_ids[t], duration, commitments[t]))
                requested = quantize_mwh(limited)
                side = "sell" if requested > 0 else "buy"
                available = self.pool.available_mwh(cutoff, start, side) if requested else 0.0
                evidence = dict(recoverable_curtailment_mwh=recoverable, binding_limited_desired_mwh=limited,
                                desired_mwh=desired)
            product = horizon.interval_ids[t]
            matched = self.pool.match(cutoff, start, requested) if requested else []
            for fill in matched:
                self._book(cutoff, start, product, fill)
            self.requests.append(dict(cutoff_utc=cutoff.isoformat(), interval_id=product,
                delivery_start_utc=start.isoformat(), binding_position_mwh=float(commitments[t]),
                provisional_ida3_mwh=float(provisional[t]), planning_position_mwh=float(inputs.planning_position_mwh[t]),
                provisional_ida3_source_cutoff_utc=forecasts[product][1] if product in forecasts else None,
                provisional_ida3_source_auction="IDA2" if product in forecasts else None,
                planned_grid_mwh=grid_mwh, planned_curtailment_mwh=curtailment_mwh,
                poi_headroom_mwh=max(0.0, replay.plant.poi_export_mw * duration - grid_mwh),
                residual_mwh=grid_mwh - inputs.planning_position_mwh[t], requested_mwh=requested,
                available_mwh=available, filled_mwh=sum(fill["signed_mwh"] for fill in matched), **evidence))

    @staticmethod
    def _lot_capacity(volume):
        return max(0, int(np.floor(volume / LOT_MWH + 1e-9)))

    def _order_bounds(self, product, duration, binding):
        """Reserve both extreme awards of every submitted but unpublished auction curve."""
        replay = self.replay
        lower = -replay.plant.poi_import_mw * duration - binding
        upper = replay.plant.poi_export_mw * duration - binding
        if getattr(replay, "step_policy", False):
            day = replay.day_for_product[product]
            for auction, steps in replay.offers.get(day, {}).items():
                if auction in replay.known[day]:
                    continue
                for step in steps:
                    if step["product_id"] == product:
                        if step["side"] == "buy":
                            lower += step["quantity_mwh"]
                        else:
                            upper -= step["quantity_mwh"]
        return min(0., lower), max(0., upper)

    def _correct_reservation(self, cutoff, inputs, open_set, committed, provisional, forecasts, decision):
        from .xbid_reservation import correction_plan
        from ..optimization.xbid_intrinsic import tracker_step

        grid = inputs.grid
        rows = self.reservation_forecasts.at(cutoff, grid.starts)
        quantiles = np.array([record[2] for record in rows])
        positions = inputs.planning_position_mwh
        energy = inputs.state.energy_mwh
        decision.update(adviser_policy=self.adviser_policy, status="forecast_reservation", has_plan=True,
                        projected_energy_mwh=energy, horizon_start_utc=grid.starts[0].isoformat(),
                        horizon_end_utc=grid.ends[-1].isoformat(), soft_target_applied=False,
                        soft_target_boundary_index=None, soft_target_boundary_utc=None, soft_target_energy_mwh=None,
                        closing_inventory_mark_eur_per_internal_mwh=quantiles[-1, 1]*inputs.plant.battery.eta_discharge)
        for t, (product, start, duration) in enumerate(zip(grid.interval_ids, grid.starts, grid.delta_hours)):
            position = positions[t]
            filled = 0.
            if start in open_set:
                desired, limited, lots, eligible, average_limit, last_price, gain = correction_plan(
                    inputs, t, energy, quantiles, self._order_bounds(product, duration, committed[t]),
                    self.pool, self.replay.fees, self.replay.market.transaction_fee_state)
                order = lots * LOT_MWH
                matches = self.pool.match(cutoff, start, order, reservation_price=last_price) if lots else []
                for fill in matches:
                    self._book(cutoff, start, product, fill)
                filled = sum(fill["signed_mwh"] for fill in matches)
                issue, auction, (q20, q50, q80) = rows[t]
                pv = float(inputs.pv_ac_mw[0, t])
                self.requests.append(dict(cutoff_utc=cutoff.isoformat(), interval_id=product,
                    delivery_start_utc=start.isoformat(), adviser_policy=self.adviser_policy,
                    binding_position_mwh=committed[t], provisional_ida3_mwh=provisional[t], planning_position_mwh=position,
                    provisional_ida3_source_cutoff_utc=forecasts[product][1] if product in forecasts else None,
                    provisional_ida3_source_auction="IDA2" if product in forecasts else None,
                    forecast_pv_mw=pv, projected_start_mwh=energy, residual_mwh=desired, desired_mwh=desired,
                    binding_limited_desired_mwh=limited, requested_mwh=order, available_mwh=eligible*LOT_MWH,
                    filled_mwh=filled, reservation_average_eur_per_mwh=average_limit, worst_fill_limit_eur_per_mwh=last_price,
                    estimated_gain_eur=gain, chronos_gate=auction, chronos_issue_utc=issue.isoformat(),
                    chronos_q20_eur_per_mwh=q20, chronos_q50_eur_per_mwh=q50, chronos_q80_eur_per_mwh=q80))
            energy, _, _ = tracker_step(inputs, t, energy, position + filled)

    def _correct_forecast(self, cutoff, grid, projected, pv, open_set, committed, provisional, forecasts):
        """Trade forecast errors, optionally restoring storage toward its SOC reference.

        Roll forward with the binding position after actual proxy fills. Illiquid
        and already-closed quarters also consume projected inventory.
        """
        replay = self.replay
        battery = self.advisory_plant.battery
        reference = battery.capacity_mwh * self.mpc_settings.terminal_soc_target_percent / 100
        for t, (product, start, end, duration) in enumerate(zip(grid.interval_ids, grid.starts, grid.ends, grid.delta_hours)):
            position = committed[t] + provisional[t]
            target = float(pv[t]) * duration
            adjustment = 0.0
            if self.adviser_policy == "forecast_soc":
                energy = projected.energy_mwh * (1 - battery.self_discharge_per_hour) ** duration
                excess = energy - np.clip(reference, battery.energy_min_mwh, battery.maximum_energy)
                adjustment = excess * battery.eta_discharge if excess >= 0 else excess / battery.eta_charge
                adjustment = float(np.clip(adjustment, -battery.max_power_mw * duration, battery.max_power_mw * duration))
                target += adjustment
            lo, hi = -replay.plant.poi_import_mw * duration, replay.plant.poi_export_mw * duration
            target = float(np.clip(target, lo, hi))
            if start in open_set:
                desired = target - position
                limited = float(np.clip(desired, *self._order_bounds(product, duration, committed[t])))
                order = quantize_mwh(limited)
                side = "sell" if order > 0 else "buy"
                available = self.pool.available_mwh(cutoff, start, side) if order else 0.0
                matches = self.pool.match(cutoff, start, order) if order else []
                for fill in matches:
                    self._book(cutoff, start, product, fill)
                filled = sum(fill["signed_mwh"] for fill in matches)
                self.requests.append(dict(cutoff_utc=cutoff.isoformat(), delivery_start_utc=start.isoformat(),
                    interval_id=product, adviser_policy=self.adviser_policy, forecast_pv_mw=pv[t],
                    projected_start_mwh=projected.energy_mwh, reference_soc_mwh=reference,
                    soc_adjustment_mwh=adjustment, binding_position_mwh=committed[t], provisional_ida3_mwh=provisional[t],
                    planning_position_mwh=position, planned_grid_mwh=target, planned_curtailment_mwh=0.,
                    provisional_ida3_source_cutoff_utc=forecasts[product][1] if product in forecasts else None,
                    provisional_ida3_source_auction="IDA2" if product in forecasts else None,
                    poi_headroom_mwh=hi-target, binding_limited_desired_mwh=limited, recoverable_curtailment_mwh=0.,
                    residual_mwh=desired, desired_mwh=desired, requested_mwh=order, available_mwh=available, filled_mwh=filled))
                position += filled
            projected, _ = execute_interval(state=projected, start=start, end=end, pv_ac_mw=float(pv[t]),
                requested_charge_mw=0., requested_discharge_mw=0., requested_curtailment_mw=0.,
                plant=self.advisory_plant, degradation_settings=replay.aging,
                dispatch_policy="track_committed_grid", grid_target_mw=position / duration)

    def limit_retained_auction_orders(self, inputs, auction, quantities):
        """Preserve a fallback plan within the POI room left after intervening XBID fills."""
        if not self.positions:
            return {}
        duration = inputs.grid.delta_hours
        products = inputs.grid.interval_ids
        groups = configured_auction_product_groups(inputs.grid, auction,
            inputs.native_interval_minutes_by_auction.get(auction), inputs.market_timezone)
        grouped = {t for group in groups for t in group}
        groups = (*groups, *((t,) for t in range(len(products)) if t not in grouped))
        adjusted = {}
        for group in groups:
            # Preserve the native order shape by reducing every represented quarter together.
            factor = 1.0
            for t in group:
                key = products[t]
                quantity = quantities.get(key, 0.0)
                if not quantity or not self.positions.get(key, 0.0):
                    continue
                binding = self.replay._position(key)
                room = (inputs.plant.poi_export_mw * duration[t] - binding if quantity > 0 else
                        inputs.plant.poi_import_mw * duration[t] + binding)
                if abs(quantity) > room + inputs.position_validation_tolerance_mwh:
                    factor = min(factor, max(room, 0.0) / abs(quantity))
            if factor < 1.0:
                for t in group:
                    key = products[t]
                    if key in quantities:
                        adjusted[key] = quantities[key] * factor
        return adjusted

    def _book(self, cutoff, start, product, fill):
        """An immediate fill fixes the signed position, price and fee at the same event."""
        replay = self.replay
        quantity = float(fill["signed_mwh"])
        # Ascending fill IDs preserve execution order at the same cutoff in the fee reconstruction.
        trade_id = f"XBID:{cutoff.isoformat()}:{len(self.fills):09d}"
        fee_state, rows, _ = account_trade_fees(replay.fees, replay.market.transaction_fee_state,
            [dict(auction="XBID", trade_id=trade_id, submission_time=cutoff, interval_id=product,
                  quantity_mwh=quantity)])
        fee = rows[0]["transaction_fee_eur"]
        trade = AcceptedTrade("XBID", cutoff.to_pydatetime(), cutoff.to_pydatetime(), product,
                              quantity, float(fill["price_eur_per_mwh"]), trade_id, transaction_fee_eur=fee)
        replay.market = replace(replay.market, transaction_fee_state=fee_state).accept(trade)
        replay.fee_records[trade_id] = rows[0]
        self.positions[product] = self.positions.get(product, 0.0) + quantity
        self.fills.append(dict(cutoff_utc=cutoff.isoformat(), interval_id=product,
            delivery_start_utc=start.isoformat(), **fill, trade_id=trade_id, transaction_fee_eur=fee))

    def save(self, destination):
        columns = REQUEST_COLUMNS + TRACKER_REQUEST_COLUMNS if self.adviser_policy in {"rolling_intrinsic_dp", "tracker_lot_milp"} else REQUEST_COLUMNS
        if self.adviser_policy == "forecast_reservation":
            columns += ("adviser_policy", "forecast_pv_mw", "projected_start_mwh", "reservation_average_eur_per_mwh",
                        "worst_fill_limit_eur_per_mwh", "estimated_gain_eur", "chronos_gate", "chronos_issue_utc",
                        "chronos_q20_eur_per_mwh", "chronos_q50_eur_per_mwh", "chronos_q80_eur_per_mwh")
        if self.adviser_policy in {"forecast_only", "forecast_soc"}:
            columns += ("adviser_policy", "forecast_pv_mw", "projected_start_mwh", "reference_soc_mwh", "soc_adjustment_mwh")
        pd.DataFrame(self.requests, columns=columns).to_csv(destination / "csv/xbid_requests.csv", index=False)
        pd.DataFrame(self.provisional_rows, columns=PROVISIONAL_COLUMNS).to_csv(
            destination / "csv/xbid_provisional_ida3.csv", index=False)
        # Preserve additional counterparty-row evidence returned by the pool.
        fills = pd.DataFrame(self.fills) if self.fills else pd.DataFrame(columns=FILL_COLUMNS)
        fills.to_csv(destination / "csv/xbid_fills.csv", index=False)
        pd.DataFrame(self.decisions).to_csv(destination / "csv/xbid_decisions.csv", index=False)
        write_json(destination / "json/xbid_market.json", self.pool.provenance)
