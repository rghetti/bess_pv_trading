"""Generate and account for XBID corrections from the future deterministic MPC plan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ..data import config_path
from ..domain import AcceptedTrade, DeliveryGrid, SolverSettings
from ..optimization.mpc import MpcInput, MpcSettings, solve_mpc
from ..transaction_fees import account_trade_fees
from .replay import execute_interval
from .synthetic import write_json
from .xbid_market import XbidMarket, quantize_mwh


REQUEST_COLUMNS = (
    "cutoff_utc", "interval_id", "delivery_start_utc", "binding_position_mwh",
    "planned_grid_mwh", "planned_curtailment_mwh", "poi_headroom_mwh",
    "recoverable_curtailment_mwh", "residual_mwh", "desired_mwh", "requested_mwh", "available_mwh", "filled_mwh",
)
FILL_COLUMNS = (
    "cutoff_utc", "interval_id", "delivery_start_utc", "row_id", "signed_mwh",
    "price_eur_per_mwh", "cashflow_eur", "trade_id", "transaction_fee_eur",
)


class XbidControl:
    """Keep market decisions independent of the actual greedy control for the current quarter."""

    def __init__(self, replay):
        settings = replay.config["xbid"]
        if replay.dispatch_policy != "track_committed_grid" or replay.perfect:
            raise ValueError("XBID corrections require causal forecasts and greedy committed-grid execution")
        if replay.aging.mode != "constant_throughput":
            raise ValueError("The XBID deterministic adviser requires throughput wear")
        self.mpc_settings = MpcSettings.from_config(replay.config)
        if self.mpc_settings.current_pv_information != "forecast":
            raise ValueError("XBID requires forecast-only PV information")
        self.horizon = pd.Timedelta(minutes=settings["horizon_minutes"])
        if self.horizon <= pd.Timedelta(0):
            raise ValueError("XBID horizon_minutes must be positive")
        prepared_market = replay.prepared.get("xbid_market")
        if prepared_market is None:
            self.pool = XbidMarket.from_database(config_path(replay.config, settings["database"]),
                replay.days[0], replay.days[-1], settings["seed"])
        else:
            self.pool = prepared_market.fork()
        self.replay = replay
        self.advisory_plant = replace(replay.plant,
            battery=replace(replay.plant.battery, daily_cycle_limit_efc=None))
        self.positions = {}
        self.decisions = []
        self.requests = []
        self.fills = []

    def checkpoint(self):
        return {"pool": self.pool.checkpoint(), "decisions": self.decisions,
                "requests": self.requests, "fills": self.fills}

    def restore(self, saved):
        """Rebuild binding XBID volumes from immutable executions on restart."""
        self.pool.restore(saved["pool"])
        self.decisions = saved["decisions"]
        self.requests = saved["requests"]
        self.fills = saved["fills"]
        self.positions = {}
        for fill in self.fills:
            product = fill["interval_id"]
            self.positions[product] = self.positions.get(product, 0.0) + fill["signed_mwh"]

    def correct(self, index, cutoff):
        """Project the locked current action, then price-take against available future liquidity."""
        replay = self.replay
        full = replay.grid
        first = index + 1
        # Slice by UTC instants. Include the exact two-hour endpoint and only scored delivery products.
        delivery_starts = replay.starts[:len(full.interval_ids)]
        stop = delivery_starts.searchsorted(cutoff + self.horizon, side="right")
        open_starts = self.pool.open_products(cutoff, delivery_starts[first:stop])
        decision = {"cutoff_utc": cutoff.isoformat(), "current_interval_id": full.interval_ids[index],
                    "current_energy_mwh": replay.state.energy_mwh, "open_products": len(open_starts)}
        self.decisions.append(decision)
        if not len(open_starts):
            decision["status"] = "no_open_products"
            return

        # Keep the existing end-of-day MPC horizon, extending through any open next-day product.
        day = replay.day_for_product[full.interval_ids[index]]
        day_stop = replay.day_offsets[day] + len(replay.daily[day]["grid"].interval_ids)
        horizon_stop = max(day_stop, delivery_starts.get_loc(open_starts[-1]) + 1)
        horizon = DeliveryGrid(full.interval_ids[first:horizon_stop],
                               full.starts[first:horizon_stop], full.ends[first:horizon_stop])
        pv, provenance = replay._forecast(cutoff, delivery_starts[index:horizon_stop], "xbid_advisory", causal=True)
        locked = replay.pending[full.interval_ids[index]]
        charge, discharge, curtailment = locked["commands"]
        projected, _ = execute_interval(state=replay.state, start=full.starts[index], end=full.ends[index],
            pv_ac_mw=float(pv[0]), requested_charge_mw=charge, requested_discharge_mw=discharge,
            requested_curtailment_mw=curtailment, plant=replay.plant, degradation_settings=replay.aging,
            dispatch_policy=locked["policy"], grid_target_mw=locked["target"],
            numerical_tolerance=replay.numerical_tolerances.physical_absolute)

        # Only the last observed state and this forecast were known at cutoff. The solver clock
        # is the start of its first modeled (future) quarter under the MPC state/grid contract.
        commitments = np.array([replay._position(key) for key in horizon.interval_ids])
        inputs = MpcInput(horizon.starts[0], horizon, self.advisory_plant, projected, commitments,
            pv[None, 1:], ("deterministic",), np.ones(1), replay.aging, settings=self.mpc_settings,
            import_fee_eur_per_mwh=replay.trading["grid_import_fee_eur_per_mwh"], forecast_provenance=provenance)
        result = solve_mpc(inputs, SolverSettings(**replay.config["solver"]))
        decision.update(status=result.status, has_plan=result.plan is not None,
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
        for start in open_starts:
            t = delivery_starts.get_loc(start) - first
            duration = horizon.delta_hours[t]
            grid_mwh = float(plan.grid_mw[0, t]) * duration
            curtailment_mwh = max(0.0, (1 - plan.actions[t].pv_utilization_fraction) * pv[t + 1] * duration)
            headroom = max(0.0, replay.plant.poi_export_mw * duration - grid_mwh)
            recoverable = min(curtailment_mwh, headroom)
            residual = grid_mwh - commitments[t]
            desired = residual + recoverable
            requested = quantize_mwh(desired)
            product = horizon.interval_ids[t]
            side = "sell" if requested > 0 else "buy"
            available = self.pool.available_mwh(cutoff, start, side) if requested else 0.0
            matched = self.pool.match(cutoff, start, requested) if requested else []
            for fill in matched:
                self._book(cutoff, start, product, fill)
            self.requests.append(dict(cutoff_utc=cutoff.isoformat(), interval_id=product,
                delivery_start_utc=start.isoformat(), binding_position_mwh=float(commitments[t]),
                planned_grid_mwh=grid_mwh, planned_curtailment_mwh=curtailment_mwh, poi_headroom_mwh=headroom,
                recoverable_curtailment_mwh=recoverable, residual_mwh=residual, desired_mwh=desired, requested_mwh=requested,
                available_mwh=available, filled_mwh=sum(fill["signed_mwh"] for fill in matched)))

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
        pd.DataFrame(self.requests, columns=REQUEST_COLUMNS).to_csv(destination / "csv/xbid_requests.csv", index=False)
        # Preserve additional counterparty-row evidence returned by the pool.
        fills = pd.DataFrame(self.fills) if self.fills else pd.DataFrame(columns=FILL_COLUMNS)
        fills.to_csv(destination / "csv/xbid_fills.csv", index=False)
        pd.DataFrame(self.decisions).to_csv(destination / "csv/xbid_decisions.csv", index=False)
        write_json(destination / "json/xbid_market.json", self.pool.provenance)
