"""Continuous auction books with retained feedback or explicitly configured MPC."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from ..config import validate_continuous_optimization
from ..data import config_path, night_window_mask
from ..domain import (AcceptedTrade, DeliveryGrid, InformationNode, InformationTree, MarketState,
                      OptimizationInput, PhysicalState, ScenarioBundle, SolverSettings)
from ..numerical_tolerances import continuous_tolerances
from ..optimization import build_model, solve_model, validate_solution
from ..optimization.degradation import degradation_settings_from_config
from ..reporting.optimization_timing import optimization_timing_report, solve_timing
from ..reporting.artifacts import prepare_experiment_output
from ..scenarios import shared_dispatch_pv_tree, synthetic_price_tree
from ..transaction_fees import TransactionFeeState, account_trade_fees, transaction_fees_from_config
from .continuous_inputs import prepare_continuous_inputs
from .events import Event, EventEngine, EventKind
from .replay import execute_interval
from .battery_health import (
    BatteryEndOfLifeReached, at_battery_end_of_life, health_summary,
    forecast_health_record, initialize_physical_health, relative_terminal_soc, restore_battery_health,
)
from .synthetic import json_default, write_json
from .validation_diagnostics import auction_validation_record
from ..optimization.mpc import MPC_POLICIES, CAUSAL_TRACKER, MpcControllerState
from .realtime_control import RealtimeControl


CONTINUOUS_POLICY_VERSION = "continuous-retained-plan-v4-exact-pv-envelope"

# These sections were previously inherited by every run but are not used by
# continuous replay. Retaining their old values must not prevent resuming a
# checkpoint after study-specific settings were moved into their own configs.
_OBSOLETE_SHARED_SECTIONS = frozenset({
    "api", "gme_workbook_import", "manual_market_import", "terna_workbook_import", "report",
    "participation_study", "reoptimization_baseline", "pv_cleaned_hpo", "pv_data_quality_review",
    "pv_ensemble_study", "pv_episode_curation", "pv_error_diagnostics", "pv_ghi_power_disconnect",
    "pv_hourly_bias_study", "pv_mayer_neural", "pv_mayer_postprocessing", "pv_monthly_retraining",
    "pv_near_flat_review", "pv_neural_tuning", "pv_online_bias", "pv_online_crps_study",
    "pv_online_ridge_study", "pv_outage_export", "pv_physical_pilot_comparison",
    "pv_probabilistic_study", "pv_realized_irradiance_search", "pv_realized_refinement",
    "pv_retrained_error_diagnostics", "pv_review_predictions", "pv_satellite_benchmark",
    "pv_satellite_ghi_reference", "pv_timing_ablation", "pv_validation_audit",
})


@dataclass(frozen=True)
class ContinuousAuction:
    """Auction names repeat across days; each event belongs to a delivery book."""
    delivery_day: str
    event: object


def _terminal_soc_for_delivery(config, degradation_mode, delivery_day):
    """Resolve a local delivery day's end target, falling back to the default."""
    target, minimum = relative_terminal_soc(config["state"], degradation_mode)
    month = str(pd.Timestamp(delivery_day).month).zfill(2)
    return config["continuous_optimization"].get("terminal_soc_percent_by_month", {}).get(month, target), minimum


def _atomic_json(path, value):
    """Replace a complete checkpoint atomically on the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, default=json_default, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _configuration_fingerprint(config):
    """Resume changes no physical, financial or input-selection assumptions."""
    comparable = deepcopy(config)
    comparable.get("continuous_optimization", {}).pop("resume", None)
    return hashlib.sha256(json.dumps(comparable, sort_keys=True, default=json_default).encode()).hexdigest()


def _relocated_configuration_fingerprint(config, previous_config, previous_fingerprint):
    """Accept verified location changes and removal of unused inherited study settings."""
    if _configuration_fingerprint(previous_config) != previous_fingerprint:
        raise ValueError("Saved continuous configuration does not match its original fingerprint")
    comparable = deepcopy(config)
    for key in ("output_root", "run_id"):
        comparable["continuous_optimization"][key] = previous_config["continuous_optimization"].get(key)
    historical = deepcopy(previous_config)
    for key in _OBSOLETE_SHARED_SECTIONS - comparable.keys():
        historical.pop(key, None)
    previous_outputs = historical.get("experiment_outputs", {})
    current_outputs = comparable.get("experiment_outputs", {})
    # Stopping optional LP exports does not change decisions or realized state.
    if previous_outputs.get("save_model_files") is True and current_outputs.get("save_model_files") is False:
        previous_outputs["save_model_files"] = False
    if (previous_outputs.get("root") == "outputs/full_experiments/gme_oracle"
            and current_outputs.get("root") == "outputs/full_experiments"):
        previous_outputs["root"] = current_outputs["root"]
    if "pv_only_baseline" not in current_outputs:
        previous_outputs.pop("pv_only_baseline", None)
    current_ensemble = comparable["continuous_optimization"].get("pv_ensemble", {})
    previous_ensemble = historical["continuous_optimization"].get("pv_ensemble", {})
    if not current_ensemble.get("enabled") and not previous_ensemble.get("enabled"):
        for key in ("zarr", "member_count"):
            previous_ensemble[key] = current_ensemble.get(key)
    if _configuration_fingerprint(comparable) != _configuration_fingerprint(historical):
        raise ValueError("Cannot resume continuous study with changed non-location configuration")
    return previous_fingerprint


def _physical_state(value):
    """Restore immutable physical state, including optional Xu segment history."""
    values = dict(value)
    values["timestamp"] = pd.Timestamp(values["timestamp"]).to_pydatetime()
    # Restore Xu degradation segment energies to the immutable tuple required by PhysicalState.
    if values.get("cycle_segment_energy_mwh") is not None:
        values["cycle_segment_energy_mwh"] = tuple(values["cycle_segment_energy_mwh"])
    if values.get("battery_health") is not None:
        values["battery_health"] = restore_battery_health(values["battery_health"])
    return PhysicalState(**values)


def _accepted_trade(value):
    """Restore contractual clocks without changing quantity or price."""
    values = {key: value[key] for key in AcceptedTrade.__dataclass_fields__}
    # Convert the saved submission and publication clocks back to datetimes.
    for key in ("submission_time", "publication_time"):
        values[key] = pd.Timestamp(values[key]).to_pydatetime()
    return AcceptedTrade(**values)


class ContinuousReplay:
    """One actual state and ledger, with date-scoped plans and shadow projections."""

    def __init__(self, config, prepared, strategy, destination, resume=False, progress=None,
                 config_fingerprint=None):
        # Enforce the input contract: Unsupported continuous strategy `strategy`.
        if strategy not in {"integrated", "current_auction_only", "perfect_pv"}:
            raise ValueError(f"Unsupported continuous strategy {strategy}")
        self.config, self.prepared, self.strategy = config, prepared, strategy
        self.progress = progress
        self.destination = Path(destination)
        self.resume = bool(resume)
        self.checkpoint_enabled = config["continuous_optimization"].get("checkpoint_enabled", True)
        if not isinstance(self.checkpoint_enabled, bool):
            raise ValueError("continuous_optimization.checkpoint_enabled must be a boolean")
        if self.resume and not self.checkpoint_enabled:
            raise ValueError("Cannot resume a continuous replay when checkpointing is disabled")
        self.reference_auction = config.get("benchmark_policy", {}).get("auction", "integrated")
        self.current_only = strategy == "current_auction_only" or self.reference_auction in {"rsm1", "forecast_nomination"}
        self.perfect = strategy == "perfect_pv"
        self.perfect_reoptimizes = config["continuous_optimization"].get(
            "perfect_pv_reoptimize_at_each_auction", False)
        self.grid, self.plant = prepared["full_grid"], prepared["plant"]
        self.days, self.daily = tuple(prepared["days"]), prepared["days_data"]
        self.context_days = tuple(prepared.get("context_days", ()))
        self.book_days = self.days + self.context_days
        grids = [self.daily[day]["grid"] for day in self.book_days]
        self.planning_grid = DeliveryGrid(tuple(product for grid in grids for product in grid.interval_ids),
            tuple(start for grid in grids for start in grid.starts), tuple(end for grid in grids for end in grid.ends))
        self.starts = pd.DatetimeIndex(self.planning_grid.starts)
        self.index = {product: index for index, product in enumerate(self.planning_grid.interval_ids)}
        self.day_for_product = {product: day for day in self.book_days for product in self.daily[day]["grid"].interval_ids}
        self.day_offsets = {day: self.index[self.daily[day]["grid"].interval_ids[0]] for day in self.book_days}
        self.fees = transaction_fees_from_config(config)
        self.aging = degradation_settings_from_config(config)
        self.trading = config["trading"]
        self.numerical_tolerances = continuous_tolerances(config)
        self.dispatch_policy = config["execution"].get("dispatch_policy", "track_committed_grid")
        self.curve_benchmark = config.get("auction_steps", {}).get("enabled", False)
        self.step_policy = self.curve_benchmark and config["auction_steps"]["policy"] != "point"
        self.reuse_ida_quantity_dispatch = (
            self.step_policy and config["auction_steps"].get("reuse_ida_quantity_dispatch", False)
        )
        self.offers = {}
        self.realtime = RealtimeControl(self) if self.dispatch_policy in MPC_POLICIES | {CAUSAL_TRACKER} else None
        self.xbid = None
        if config.get("xbid", {}).get("enabled", False):
            from .xbid_control import XbidControl
            self.xbid = XbidControl(self)
        self.config_fingerprint = config_fingerprint or _configuration_fingerprint(config)
        self.identity = {"policy_version": CONTINUOUS_POLICY_VERSION + ("-mpc-v2-provisional-ida3" if self.realtime else ""), "strategy": strategy,
            "config_fingerprint": self.config_fingerprint, "input_fingerprint": prepared["input_fingerprint"]}
        if self.xbid is not None:
            self.identity["policy_version"] += "-xbid-advisory-v3"
            if self.xbid.adviser_policy == "tracker_lot_milp":
                self.identity["xbid_adviser_policy"] = self.xbid.adviser_policy
            self.identity["xbid_planning_horizon_policy"] = self.xbid.planning_horizon_policy
            self.identity["xbid_terminal_soc_policy"] = self.xbid.terminal_soc_policy
            self.identity["xbid_fingerprint"] = self.xbid.pool.fingerprint
        # Existing modes retain their checkpoint identity; health adds new state
        # and therefore cannot resume a legacy replay under its old policy.
        if self.aging.mode in {"naumann_lfp", "linear_soh"}:
            self.identity["policy_version"] += ("-naumann-lfp-v1" if self.aging.mode == "naumann_lfp" else "-linear-soh-v1")
        # Enforce the input contract: Continuous strategy output exists: `self.destination`.
        if self.destination.exists() and not resume:
            raise FileExistsError(f"Continuous strategy output exists: {self.destination}")
        self.destination.mkdir(parents=True, exist_ok=resume)
        # Prepare separate destinations for checkpoints, tables and solver models.
        for kind in ("json", "csv", "models"):
            (self.destination / kind).mkdir(exist_ok=True)
        metadata = self.destination / "json/replay_identity.json"
        # Enforce the input contract: Cannot resume continuous replay with different configuration, inputs or policy.
        if metadata.exists() and json.loads(metadata.read_text()) != self.identity:
            raise ValueError("Cannot resume continuous replay with different configuration, inputs or policy")
        # A nonempty resume directory must contain metadata identifying its original run.
        if resume and any(self.destination.iterdir()) and not metadata.exists():
            # Empty type folders are created above, so require identity only if
            # actual artifacts from an earlier invocation are present.
            if any(path.is_file() for path in self.destination.rglob("*")):
                raise ValueError("Continuous output has no validated resume identity")
        _atomic_json(metadata, self.identity)
        self.state = PhysicalState(self.grid.starts[0], prepared["initial_energy_mwh"],
            origin="known_delivery_start_assumption",
            cycle_segment_energy_mwh=config["state"].get("cycle_segment_energy_mwh"))
        if self.aging.mode in {"naumann_lfp", "linear_soh"}:
            self.state = replace(self.state, battery_health=restore_battery_health(
                config["state"].get("battery_health")))
            self.state = initialize_physical_health(self.state, self.plant.battery, self.aging)
        self.market = MarketState(transaction_fee_state=self.fees.initial_state)
        self.submitted = {day: {} for day in self.book_days}
        self.known = {day: [] for day in self.book_days}
        self.fee_records, self.control_plan, self.pending, self.records = {}, {}, {}, {}
        self.plan_snapshots = {day: {} for day in self.book_days}
        self.solves, self.projections, self.event_trace, self.publications = [], [], [], []
        self.forecast_inputs, self.initial_expectations, self.initial_revenues = [], {}, {}
        self.cursor = None
        checkpoint = self.destination / "json/checkpoint.json"
        # Restore the saved replay state only when resuming from a checkpoint.
        if resume and checkpoint.is_file():
            self._restore(json.loads(checkpoint.read_text()))
        attempt_path = self.destination / "json/optimization_attempts.json"
        self.attempts = json.loads(attempt_path.read_text()) if resume and attempt_path.exists() else []
        active_attempts = {row.get("attempt_id") for row in self.solves}
        # Reconcile recorded attempts with the solve results retained in the checkpoint.
        for row in self.attempts:
            # When `row.get('attempt_id') not in active_attempts`, set `row['rolled_back_for_resume']` using `True`.
            if row.get("attempt_id") not in active_attempts:
                row["rolled_back_for_resume"] = True
        self.events = self._events()

    def _events(self):
        """Interleave current-day IDA3, next-day trading and physical execution."""
        events = []
        # Interleave current-day IDA3, next-day trading and physical execution for each `day` in `self.days`.
        for day in self.book_days:
            # Interleave current-day IDA3, next-day trading and physical execution for each `auction` in `self.daily[day]['schedule']`.
            for auction in self.daily[day]["schedule"]:
                # Context auctions are real events only while the scored replay
                # is active; their products remain outside the scored ledger.
                if day in self.context_days and auction.results_at > pd.Timestamp(self.grid.ends[-1]):
                    continue
                instance = ContinuousAuction(day, auction)
                events.append(Event(auction.submission_at, EventKind.AUCTION_SUBMISSION, len(events), instance))
                events.append(Event(auction.results_at, EventKind.AUCTION_RESULTS, len(events), instance))
        # Interleave current-day IDA3, next-day trading and physical execution for each `(index, (start, end))` in `enumerate(zip(self.grid.starts, self.grid.ends))`.
        for index, (start, end) in enumerate(zip(self.grid.starts, self.grid.ends)):
            events.append(Event(pd.Timestamp(start), EventKind.PHYSICAL_CONTROL, len(events), index))
            events.append(Event(pd.Timestamp(end), EventKind.OBSERVATION_AVAILABLE, len(events), index))
            events.append(Event(pd.Timestamp(end), EventKind.SETTLEMENT, len(events), index))
        return sorted(events)

    @staticmethod
    def _event_key(event):
        return [event.at.isoformat(), int(event.kind), event.sequence]

    def _restore(self, checkpoint):
        """Restore actual and outstanding state together; projections stay virtual."""
        # Enforce the input contract: Continuous checkpoint configuration/input fingerprint mismatch.
        if checkpoint["identity"] != self.identity:
            raise ValueError("Continuous checkpoint configuration/input fingerprint mismatch")
        self.state = _physical_state(checkpoint["state"])
        fees = TransactionFeeState(**checkpoint["transaction_fee_state"])
        self.market = MarketState(tuple(_accepted_trade(row) for row in checkpoint["accepted_trades"]), fees)
        # Process each `name` in this collection.
        for name in ("submitted", "known", "fee_records", "control_plan", "pending", "records",
                     "plan_snapshots", "solves", "projections", "event_trace", "publications",
                     "forecast_inputs", "initial_expectations", "initial_revenues"):
            setattr(self, name, checkpoint[name])
        self.offers = checkpoint.get("auction_offers", {})
        if self.xbid is not None:
            self.xbid.restore(checkpoint["xbid"])
        self.cursor = checkpoint["event_cursor"]
        if self.realtime is not None:
            self.realtime.state = MpcControllerState(**checkpoint["mpc_state"])
            from ..reporting.mpc_history import verify_history_archives
            self.realtime.history_archives = verify_history_archives(self.destination,
                checkpoint.get("mpc_history_archives", []))
            if self.realtime.history_archives and self.realtime.horizon_history_mode != "daily_parquet":
                raise ValueError("Archived MPC checkpoint requires daily_parquet history mode")

    def save_checkpoint(self, event):
        """Archive daily MPC history and optionally save the resumable midnight state."""
        if self.realtime is not None:
            self.realtime.archive_completed(event.at)
        # A checkpoint-free study still writes its ordinary final analysis outputs.
        if not self.checkpoint_enabled:
            return
        checkpoint = {"identity": self.identity, "state": asdict(self.state),
            "accepted_trades": [asdict(trade) for trade in self.market.accepted_trades],
            "transaction_fee_state": asdict(self.market.transaction_fee_state),
            "event_cursor": self._event_key(event)}
        checkpoint.update({name: getattr(self, name) for name in (
            "submitted", "known", "fee_records", "control_plan", "pending", "records", "plan_snapshots",
            "solves", "projections", "event_trace", "publications", "forecast_inputs",
            "initial_expectations", "initial_revenues")})
        if self.realtime is not None:
            checkpoint["mpc_state"] = asdict(self.realtime.state)
            if self.realtime.horizon_history_mode == "daily_parquet":
                checkpoint["mpc_history_archives"] = self.realtime.history_archives
        if self.xbid is not None:
            checkpoint["xbid"] = self.xbid.checkpoint()
        if self.step_policy:
            checkpoint["auction_offers"] = self.offers
        _atomic_json(self.destination / "json/checkpoint.json", checkpoint)

    def _position(self, product):
        """Unpriced submitted quantities are already binding commitments."""
        day = self.day_for_product[product]
        auction_mwh = sum(offer.get(product, 0.0) for offer in self.submitted[day].values())
        return auction_mwh + self.xbid.positions.get(product, 0.0) if self.xbid is not None else auction_mwh

    def _commands(self, product):
        """Return the retained physical policy and immutable grid target."""
        index = self.index[product]
        row = self.control_plan.get(product)
        # When `row is None`, set `day` using `self.day_for_product[product]`.
        if row is None:
            day = self.day_for_product[product]
            local = index - self.day_offsets[day]
            row = {"auction": "pre_participation", "pv_ac_forecast_mw": float(
                self.prepared["full_realized_pv"][index] if self.perfect else self.daily[day]["initial_forecast"][local])}
            commands = (0.0, 0.0, 0.0)
        else:
            commands = tuple(float(row[name]) for name in ("charge_mw", "discharge_mw", "curtailment_mw"))
        policy = "track_committed_grid" if row["auction"] == "pre_participation" else self.dispatch_policy
        return commands, row, policy, self._position(product) / self.grid.delta_hours[index]

    def _forecast(self, cutoff, starts, auction, *, causal=False):
        """Operational trajectories never inspect future measured production."""
        # When `self.perfect`, set `indices` using `self.starts.get_indexer(starts)`.
        if self.perfect and not causal:
            indices = self.starts.get_indexer(starts)
            return np.asarray(self.prepared["full_realized_pv"])[indices].copy(), {
                "pv_forecast_policy": "perfect_pv_reference",
                "pv_forecast_vintage_utc": None, "pv_forecast_available_at_utc": None}
        freeze_gate = (self.config.get("benchmark_policy", {}).get("freeze_auction_pv", False)
                       and auction in {"DA", "IDA1", "IDA2", "IDA3"})
        if freeze_gate or self.config.get("research_information", {}).get("pv_updates", "latest") == "frozen_initial":
            from .research_inputs import frozen_initial_pv
            return frozen_initial_pv(self, cutoff, starts)
        bundle = self.prepared["forecast_provider"](cutoff, starts)
        # Enforce the input contract: Continuous forecast is unavailable at the submission cutoff.
        if bundle.available_at > cutoff or bundle.forecast_vintage > cutoff:
            raise ValueError("Continuous forecast is unavailable at the submission cutoff")
        # Enforce the input contract: Continuous forecasting requires this farm and one deterministic member.
        if bundle.farm_id != self.plant.farm_id or len(bundle.members) != 1:
            raise ValueError("Continuous forecasting requires this farm and one deterministic member")
        # Enforce the input contract: Continuous forecast does not cover the requested projection/planning grid.
        if not pd.DatetimeIndex(bundle.values.index).equals(starts):
            raise ValueError("Continuous forecast does not cover the requested projection/planning grid")
        values = bundle.values["pv_ac_mw"].to_numpy(dtype=float)
        # Enforce the input contract: Continuous PV forecast must be finite nonnegative AC power.
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Continuous PV forecast must be finite nonnegative AC power")
        model_settings = self.config["pv"].get("forecast_replacement", {})
        forecast_night = self.config.get("policy", {}).get("forecast_pv_night")
        model = model_settings.get("models_by_farm", {}).get(str(self.plant.farm_id),
            model_settings.get("models_by_farm", {}).get(self.plant.farm_id))
        model_provenance = {"pv_forecast_model": "pvlib", "pv_forecast_model_status": "baseline"}
        models = model_settings.get("models_by_farm", {})
        if (model_settings.get("enabled") and model is None
                and (str(self.plant.farm_id) in models or self.plant.farm_id in models)):
            model_provenance["pv_forecast_model_status"] = "configured_pvlib"
        # When `model_settings.get('enabled') and model is not None`, set `artifact` using `config_path(self.config, model['artifact_path'])`.
        if model_settings.get("enabled") and model is not None:
            artifact = config_path(self.config, model["artifact_path"])
            available_at = pd.Timestamp(model["available_at_utc"])
            # Enforce the input contract: PV replacement artifact availability must be timezone-aware.
            if available_at.tzinfo is None:
                raise ValueError("PV replacement artifact availability must be timezone-aware")
            retrospective = available_at.tz_convert("UTC") > pd.Timestamp(cutoff).tz_convert("UTC")
            # When `not artifact.is_file()`, set `model_provenance['pv_forecast_model_status']` using `'fallback_artifact_missing'`.
            if not artifact.is_file():
                model_provenance["pv_forecast_model_status"] = "fallback_artifact_missing"
            # Update `model_provenance['pv_forecast_model_status']` when this condition is met.
            elif retrospective and not model_settings.get("allow_retrospective_artifacts", False):
                model_provenance["pv_forecast_model_status"] = "fallback_artifact_not_yet_available"
            else:
                from ..forecasting.data.pv_neural_data import feature_frame, transform_features
                model_frame = bundle.values.copy(deep=True)
                model_frame["interval_start_utc"] = starts
                local = starts.tz_convert(self.prepared["calendar"].timezone)
                model_frame["delivery_day"] = local.strftime("%Y-%m-%d")
                # Weather bundles use this only for sequence routing. MPC has
                # no auction identity; use a supported label for the packer.
                model_frame["auction"] = str(auction) if auction in {"DA", "IDA1", "IDA2", "IDA3"} else "DA"
                model_frame["forecast_cycle_utc"] = pd.Timestamp(bundle.forecast_vintage)
                model_frame["forecast_available_at_utc"] = pd.Timestamp(bundle.available_at)
                model_frame["decision_cutoff_utc"] = pd.Timestamp(cutoff)
                # Update `midpoint` when this condition is met.
                if "lead_hours" not in model_frame:
                    midpoint=starts+pd.Timedelta(minutes=float(self.config['source']['historical_interval_minutes'])/2)
                    model_frame["lead_hours"] = ((midpoint-pd.Timestamp(bundle.forecast_vintage)).total_seconds()/3600)
                model_frame["daylight"] = (~model_frame.get("nighttime_zero", pd.Series(
                    model_frame["solar_zenith_deg"].to_numpy() >= 90, index=model_frame.index)).astype(bool))
                model_frame["measured_ac_mw"] = np.nan
                model_frame["eligible"] = False
                model_frame["split"] = "prediction"
                # Apply predict bundle when `model['kind'] == 'weather_bundle'`.
                if model["kind"] == "weather_bundle":
                    from ..forecasting.inference.pv_forecast_bundle import predict_bundle
                    options = {"night_policy": forecast_night} if forecast_night is not None else {}
                    replacement = predict_bundle(model_frame,artifact.parent,farm_id=self.plant.farm_id, **options)
                elif model["kind"] == "reviewed_hpo":
                    if bundle.provenance.get("reviewed_hpo_model") == model["name"]:
                        replacement = values.copy()
                    else:
                        from ..forecasting.inference.pv_reviewed_hpo import predict_reviewed_hpo

                        replacement = predict_reviewed_hpo(model_frame, artifact.parent,
                            farm_id=self.plant.farm_id, night_policy=forecast_night)
                # Operational trajectories never inspect future measured production when `model['kind'] == 'neural'`.
                elif model["kind"] == "neural":
                    from ..forecasting.inference.pv_neural_predict import predict_neural_frame
                    replacement = predict_neural_frame(model_frame, artifact, farm_id=self.plant.farm_id)
                # When `model['kind'] == 'linear'`, set `details` using `json.loads(artifact.read_text())`.
                elif model["kind"] == "linear":
                    details = json.loads(artifact.read_text())
                    selected = details["selected"][model["family"]]
                    preprocessor_path = config_path(self.config, model["preprocessors_path"])
                    preprocessors = json.loads(preprocessor_path.read_text())
                    features = feature_frame(model_frame, selected["features"],
                        self.config["pv_neural"]["delivery_timezone"])
                    x = transform_features(features, preprocessors[selected["features"]])
                    rating = float(model["ac_capacity_mw"])
                    # Enforce the input contract: Linear PV replacement requires a positive configured AC rating.
                    if rating <= 0:
                        raise ValueError("Linear PV replacement requires a positive configured AC rating")
                    replacement = np.clip(x @ np.asarray(selected["coefficients"]) +
                        float(selected["intercept"]), 0, 1) * rating
                else:
                    raise ValueError(f"Unknown PV forecast replacement kind: {model['kind']}")
                replacement = np.asarray(replacement, dtype=float)
                # Enforce the input contract: PV replacement must return finite nonnegative AC power on the requested grid.
                if replacement.shape != values.shape or not np.isfinite(replacement).all() or (replacement < 0).any():
                    raise ValueError("PV replacement must return finite nonnegative AC power on the requested grid")
                # When `'nighttime_zero' in model_frame`, set `replacement[model_frame['nighttime_zero'].to_numpy(dtype=bool)]` using `0.0`.
                if forecast_night is None and "nighttime_zero" in model_frame:
                    replacement[model_frame["nighttime_zero"].to_numpy(dtype=bool)] = 0.0
                bundle.values.loc[:, "pv_ac_mw"] = replacement
                values = replacement
                model_provenance = {"pv_forecast_model": model["name"],
                    "pv_forecast_model_status": "retrospective_artifact" if retrospective else "artifact",
                    "pv_forecast_model_kind": model["kind"], "pv_forecast_model_artifact": str(artifact),
                    "pv_forecast_model_available_at_utc": available_at.isoformat(),
                    "pv_forecast_model_retrospective": bool(retrospective)}
                if model["kind"] == "reviewed_hpo":
                    metadata = json.loads(artifact.read_text())
                    hours = metadata.get("input_contract", {}).get("issue_horizon_hours")
                    model_provenance["pv_forecast_model_training_weather_cycle"] = (
                        "four_cycles_00_06_12_18_utc" if hours is not None else "preceding_day_00_utc")
                    if hours is not None:
                        if bundle.provenance.get("model_issue_context_hours") != hours:
                            raise ValueError("Reviewed model requires its complete issue context")
                        model_provenance["model_issue_context_hours"] = hours
                        model_provenance["model_issue_context_weather_sha256"] = bundle.provenance.get(
                            "model_issue_context_weather_sha256")
        if forecast_night is not None:
            values = values.copy()
            values[night_window_mask(starts, forecast_night)] = 0.0
            model_provenance["pv_forecast_night_policy"] = (
                "disabled" if not forecast_night.get("enabled", True) else
                "configured_monthly" if "monthly_windows" in forecast_night else "configured_fixed")
        return values, {"pv_forecast_policy": "latest_available_forecast_at_each_reoptimization",
            "pv_forecast_vintage_utc": bundle.forecast_vintage.isoformat(),
            "pv_forecast_available_at_utc": bundle.available_at.isoformat(), **model_provenance}

    def _planning_inputs(self, instance, cutoff, *, forecast_cutoff=None):
        """Project retained operation, then construct only the target day's MILP."""
        day, event = instance.delivery_day, instance.event
        daily, offset = self.daily[day], self.day_offsets[day]
        day_grid = daily["grid"]
        first = max(min(event.eligible_intervals), int(pd.DatetimeIndex(day_grid.starts).searchsorted(cutoff)))
        first_global, stop_global = offset + first, offset + len(day_grid.interval_ids)
        update_first = int(self.starts.searchsorted(self.state.timestamp))
        # Enforce the input contract: Actual state lies beyond the auction information cutoff.
        if self.state.timestamp > cutoff and not (day == self.days[0] and cutoff < pd.Timestamp(self.grid.starts[0])):
            raise ValueError("Actual state lies beyond the auction information cutoff")
        update_starts = self.starts[update_first:stop_global]
        forecast_cutoff = cutoff if forecast_cutoff is None else forecast_cutoff
        forecast, provenance = self._forecast(forecast_cutoff, update_starts, event.auction,
                                              causal=self.realtime is not None)
        ensemble_settings = self.config["continuous_optimization"].get("pv_ensemble", {})
        pv_policy = ensemble_settings.get("planning_policy", "envelope")
        deterministic_forecast = forecast.copy()
        deterministic_provenance = dict(provenance)
        mean_vintages = {}
        if not self.perfect and ensemble_settings.get("enabled", False) and pv_policy == "ensemble_mean":
            from .continuous_inputs import ensemble_at_cutoff
            forecast = forecast.copy()
            products = self.planning_grid.interval_ids[update_first:stop_global]
            # All requested starts for one delivery day share one available issue at this cutoff.
            for source_day in dict.fromkeys(self.day_for_product[p] for p in products):
                indices = [i for i, p in enumerate(products) if self.day_for_product[p] == source_day]
                values, _, info = ensemble_at_cutoff(self.daily[source_day],
                    self.prepared["provenance"]["pv_ensemble"][source_day], cutoff, update_starts[indices])
                forecast[indices] = values.mean(axis=0)
                mean_vintages[source_day] = dict(pv_forecast_policy="available_weather_ensemble_mean",
                    pv_forecast_vintage_utc=info["forecast_vintage_utc"],
                    pv_forecast_available_at_utc=info["available_at_utc"])
            provenance = {**provenance, **mean_vintages[day]}
        by_product = dict(zip(self.planning_grid.interval_ids[update_first:stop_global], map(float, forecast)))
        # MPC boundary projection always uses deterministic PV, even for ensemble auctions.
        projection_pv = dict(zip(self.planning_grid.interval_ids[update_first:stop_global], map(float, deterministic_forecast)))
        # Projection intervals may belong to another day's frozen ensemble.
        for product, start, value in zip(self.planning_grid.interval_ids[update_first:stop_global], update_starts, forecast):
            if (self.config.get("benchmark_policy") and pv_policy == "ensemble_stochastic"
                    and self.index[product] >= first_global):
                # Record the deterministic diagnostic and the actual ensemble mean below.
                continue
            row_provenance = dict(provenance)
            row_provenance.update(mean_vintages.get(self.day_for_product[product], {}))
            self.forecast_inputs.append({"delivery_day": day, "auction": event.auction,
                "cutoff_utc": cutoff.isoformat(), "interval_start_utc": str(start),
                "pv_ac_forecast_mw": value,
                "forecast_role": "locked_projection" if self.index[product] < first_global else "target_delivery",
                **row_provenance})
        boundary, projection = self.state, []
        # Project retained operation, then construct only the target day's MILP for each `index` in `range(update_first, first_global)`.
        for index in range(update_first, first_global):
            product = self.grid.interval_ids[index]
            projected_pv = projection_pv[product] if self.realtime else by_product[product]
            projection_pv_source = "eligible_deterministic_forecast"
            # When `product in self.pending`, set `pending` using `self.pending[product]`.
            if self.realtime is not None:
                projected_pv, projection_pv_source = self.realtime.projection_pv(product, projected_pv)
                commands, row, policy, target = self.realtime.projection_commands(product, projected_pv)
            elif product in self.pending:
                pending = self.pending[product]
                commands, row, policy, target = tuple(pending["commands"]), pending["detail"], pending["policy"], pending["target"]
            else:
                commands, row, policy, target = self._commands(product)
            boundary, record = execute_interval(state=boundary, start=self.grid.starts[index],
                end=self.grid.ends[index], pv_ac_mw=projected_pv,
                requested_charge_mw=commands[0], requested_discharge_mw=commands[1],
                requested_curtailment_mw=commands[2], plant=self.plant,
                degradation_settings=self.aging, dispatch_policy=policy, grid_target_mw=target,
                numerical_tolerance=self.numerical_tolerances.physical_absolute)
            projection.append({"interval_id": product, "start": str(self.grid.starts[index]),
                "end": str(self.grid.ends[index]), "plan_source_auction": row.get("auction"),
                "plan_source_delivery_day": self.day_for_product[product],
                **({"mpc_solve_id": row.get("mpc_solve_id"), "projection_fallback": row.get("projection_fallback"),
                    "future_plan_role": row.get("future_plan_role"),
                    "representative_scenario_id": row.get("representative_scenario_id")}
                   if self.realtime else {}), **record})
            if self.realtime is not None:
                projection[-1]["projection_pv_information_source"] = projection_pv_source
        # When `projection`, set `boundary` using `replace(boundary, origin='forecast_projected_continuous_boundary')`.
        if projection:
            boundary = replace(boundary, origin="projected_soc_mpc_deterministic" if self.realtime
                               else "forecast_projected_continuous_boundary")
        grid = DeliveryGrid(day_grid.interval_ids[first:], day_grid.starts[first:], day_grid.ends[first:])
        schedule = tuple(daily["schedule"])
        from .research_inputs import auction_price_predictions
        prices, price_provenance = auction_price_predictions(self, day, forecast_cutoff)
        provenance.update(price_provenance)
        # When `self.current_only`, set `selected` using `tuple((item for item in schedule if item.auction == event.auction))`.
        if self.current_only:
            selected = tuple(item for item in schedule if item.auction == event.auction)
            base, spreads, known = prices[event.auction][first:], {}, {}
        else:
            selected = schedule
            names = [item.auction for item in schedule]
            base = prices[names[0]][first:]
            spreads = {current: (prices[current] - prices[previous])[first:]
                for previous, current in zip(names, names[1:])}
            known = {auction: prices[auction][first:] for auction in self.known[day]}
        pv = np.asarray([by_product[product] for product in grid.interval_ids])
        stochastic = not self.perfect and ensemble_settings.get("enabled", False) and pv_policy == "ensemble_stochastic"
        matched_loss = self.config.get("benchmark_policy", {}).get("matched_auction_loss", False)
        residual_planning = stochastic or matched_loss
        bundle, tree = synthetic_price_tree(grid, pv, selected, base_prices=base,
            stage_spreads=spreads, known_prices=known, residual_scale=0.0,
            branch_values=(0.0,), branch_probabilities=(1.0,), decision_cutoff=cutoff,
            imbalance_price=0.0 if residual_planning else float(self.trading.get("imbalance_price_eur_per_mwh", 0.0)),
            seed=int(self.config["solver"].get("seed", 0)))
        if not self.perfect and ensemble_settings.get("enabled", False):
            from .continuous_inputs import ensemble_at_cutoff

            ensemble, members, ensemble_info = ensemble_at_cutoff(daily,
                self.prepared["provenance"]["pv_ensemble"][day], cutoff, grid.starts)
            include_det = ensemble_settings.get("include_deterministic_member", True)
            if pv_policy not in ("ensemble_mean", "deterministic"):
                values = np.vstack([pv, ensemble]) if include_det else ensemble
                member_ids = (("deterministic",) if include_det else ()) + tuple(f"weather_{member}" for member in members)
                bundle, tree = shared_dispatch_pv_tree(bundle, tree, grid, values, member_ids)
            if not include_det and pv_policy not in ("ensemble_mean", "deterministic"):
                # Execution snapshots use the first weather member in this sensitivity.
                provenance = {**provenance, "pv_forecast_policy": ("latest_available_ensemble_first_member_in_snapshot"
                        if ensemble_settings.get("cycle_updates") == "latest_available" else "frozen_first_weather_member"),
                    "pv_forecast_vintage_utc": ensemble_info["forecast_vintage_utc"],
                    "pv_forecast_available_at_utc": ensemble_info["available_at_utc"]}
            provenance.update(pv_scenario_count=len(bundle.scenario_ids),
                ensemble_vintage_utc=ensemble_info["forecast_vintage_utc"],
                ensemble_available_at_utc=ensemble_info["available_at_utc"],
                scenario_probability=(1.0 / len(bundle.scenario_ids)
                    if pv_policy not in ("ensemble_mean", "deterministic") else None),
                pv_planning_policy=pv_policy)
            deterministic_target = deterministic_forecast[first_global - update_first:]
            self.forecast_inputs.extend({"delivery_day": day, "auction": event.auction,
                "cutoff_utc": cutoff.isoformat(), "interval_start_utc": str(start),
                "pv_ac_forecast_mw": float(value), "forecast_role": "deterministic_diagnostic",
                "scenario_id": "deterministic", **{**provenance, **deterministic_provenance},
                "scenario_probability": provenance["scenario_probability"] if include_det else None}
                for start, value in zip(grid.starts, deterministic_target))
            # The benchmark pins every issued member curve once per farm. Reference
            # that immutable cache in checkpoints instead of duplicating it at every gate.
            if self.config.get("benchmark_policy"):
                provenance.update(ensemble_values_sha256=ensemble_info["values_sha256"],
                                  ensemble_member_ids=list(members))
                if stochastic:
                    self.forecast_inputs.extend({"delivery_day": day, "auction": event.auction,
                        "cutoff_utc": cutoff.isoformat(), "interval_start_utc": str(start),
                        "pv_ac_forecast_mw": float(mean), "forecast_role": "ensemble_mean_diagnostic",
                        **provenance} for start, mean in zip(grid.starts, ensemble.mean(axis=0)))
            else:
                for member_index, member in enumerate(members):
                    self.forecast_inputs.extend({"delivery_day": day, "auction": event.auction,
                        "cutoff_utc": cutoff.isoformat(), "interval_start_utc": str(start),
                        "pv_ac_forecast_mw": float(value), "forecast_role": "target_delivery",
                        "scenario_id": f"weather_{member}", **provenance}
                        for start, value in zip(grid.starts, ensemble[member_index]))
        masks = {auction: tuple(first + index in next(item.eligible_intervals for item in schedule
            if item.auction == auction) for index in range(len(grid.interval_ids))) for auction in tree.bid_nodes}
        target_products = set(day_grid.interval_ids)
        market = MarketState(tuple(trade for trade in self.market.accepted_trades if trade.interval_id in target_products),
            self.market.transaction_fee_state)
        pending_positions = tuple(sum(offer.get(product, 0.0) for auction, offer in self.submitted[day].items()
            if auction not in self.known[day]) for product in grid.interval_ids)
        # Keep the legacy final-day scope unless a study explicitly requests
        # the same hard target for every auction delivery book.
        terminal_scope = self.config["continuous_optimization"].get("terminal_soc_scope", "final_replay_day")
        configured_target_soc, configured_minimum_soc = _terminal_soc_for_delivery(
            self.config, self.aging.mode, day)
        terminal_soc = (configured_target_soc
            if terminal_scope == "each_delivery_day" or day == self.days[-1] else None)
        terminal = (self.prepared["terminal_energy_mwh"]
                    if terminal_scope == "each_delivery_day" or day == self.days[-1] else None)
        terminal_minimum = self.prepared["terminal_minimum_energy_mwh"]
        if terminal_soc is not None:
            terminal = None
        if configured_minimum_soc is not None:
            terminal_minimum = None
        indexed_minimum = {}
        indexed_target = {}
        indexed_minimum_soc = {}
        indexed_target_soc = {}
        if self.config["continuous_optimization"].get("ida3_next_day_horizon", False):
            configured_target = self.prepared["terminal_energy_mwh"]
            configured_minimum = self.prepared["terminal_minimum_energy_mwh"]
            if ((configured_target is not None or configured_target_soc is not None)
                    and (configured_minimum is not None or configured_minimum_soc is not None)):
                raise ValueError("Extended IDA3 requires either a midnight SOC target or minimum")
            if configured_target_soc is not None:
                indexed_target_soc = {len(grid.interval_ids): configured_target_soc}
                terminal_soc = None
            elif configured_target is not None:
                # A projected initial state is already fixed; require equality
                # only at future midnights that the model can still influence.
                indexed_target = {len(grid.interval_ids): configured_target}
                terminal = None
            elif configured_minimum_soc is not None:
                indexed_minimum_soc = {len(grid.interval_ids): configured_minimum_soc}
                local_start = pd.Timestamp(grid.starts[0]).tz_convert(self.prepared["calendar"].timezone)
                if local_start.hour == 0 and local_start.minute == 0:
                    indexed_minimum_soc[0] = configured_minimum_soc
            elif terminal_minimum is not None:
                # Keep the existing floor policy, including its starting
                # midnight, so historical 40% studies remain reproducible.
                indexed_minimum = {len(grid.interval_ids): terminal_minimum}
                local_start = pd.Timestamp(grid.starts[0]).tz_convert(self.prepared["calendar"].timezone)
                if local_start.hour == 0 and local_start.minute == 0:
                    indexed_minimum[0] = terminal_minimum
            else:
                raise ValueError("Extended IDA3 requires a configured midnight SOC target or minimum")
            terminal_minimum = None
            configured_minimum_soc = None
        native = daily.get("native_interval_minutes_by_auction")
        # Project retained operation, then construct only the target day's MILP when `native is None`.
        if native is None:
            from ..data.gme import native_price_resolution_minutes
            native = {auction: native_price_resolution_minutes(
                self.config["gme_oracle_experiment"]["auction_datasets"][auction]["dataset"],
                pd.Timestamp(day).date()) for auction in masks}
        # Apply the same numerical allowance to carried orders and solved positions.
        feasibility_tolerance = float(self.config.get("solver", {}).get("feasibility_tolerance") or 1e-6)
        position_tolerance = max(self.numerical_tolerances.physical_absolute, 2.0 * feasibility_tolerance)
        fixed_positions = market.positions(grid) + np.asarray(pending_positions)
        maximum_position_excess = max(0.,
            float(np.max(fixed_positions - self.plant.poi_export_mw * grid.delta_hours)),
            float(np.max(-fixed_positions - self.plant.poi_import_mw * grid.delta_hours)))
        inputs = OptimizationInput(grid=grid, plant=self.plant, state=boundary, market=market,
            scenarios=bundle, tree=tree, auction_eligibility=masks,
            imbalance_penalty_eur_per_mwh=(ensemble_settings["planning_imbalance_penalty_eur_per_mwh"]
                if residual_planning else self.trading["imbalance_penalty_eur_per_mwh"]),
            terminal_target_mwh=terminal, terminal_minimum_mwh=terminal_minimum,
            terminal_target_soc_percent=terminal_soc,
            terminal_minimum_soc_percent=configured_minimum_soc,
            degradation=self.aging,
            grid_import_fee_eur_per_mwh=self.trading["grid_import_fee_eur_per_mwh"],
            optimize_imbalances=True if residual_planning else self.trading.get("optimize_imbalances", True),
            imbalance_cvar_confidence=ensemble_settings.get("cvar_confidence", 0.95) if stochastic else 0.95,
            imbalance_cvar_weight_eur_per_mwh=ensemble_settings.get("cvar_weight_eur_per_mwh", 0.0) if stochastic else 0.0,
            imbalance_limit_mwh=self.trading.get("imbalance_limit_mwh"),
            planned_delivery_balance_resolution_minutes=self.trading.get("planned_delivery_balance_resolution_minutes"),
            pending_position_mwh=pending_positions,
            position_validation_tolerance_mwh=position_tolerance,
            decision_resolution_minutes=int(self.config["gme_oracle_experiment"]["decision_resolution_minutes"]),
            market_timezone=self.prepared["calendar"].timezone,
            native_interval_minutes_by_auction={auction: native[auction] for auction in masks},
            transaction_fees=self.fees,
            auction_submission_times={item.auction: item.submission_at for item in schedule},
            minimum_energy_mwh_by_boundary=indexed_minimum,
            target_energy_mwh_by_boundary=indexed_target,
            minimum_soc_percent_by_boundary=indexed_minimum_soc,
            target_soc_percent_by_boundary=indexed_target_soc)
        diagnostic = {"delivery_day": day, "current_auction": event.auction, "cutoff": cutoff.isoformat(),
            "fixed_position_poi_max_excess_mwh": maximum_position_excess,
            "fixed_position_poi_tolerance_mwh": position_tolerance,
            "cutoff_utc": cutoff.isoformat(), "strategy": self.strategy,
            "auction_planning_mode": "current_auction_only" if self.current_only else "integrated",
            "observed_state_timestamp": str(self.state.timestamp), "observed_energy_mwh": self.state.energy_mwh,
            "observed_state_origin": self.state.origin,
            "initial_state_is_supplied_boundary": bool(self.state.timestamp > cutoff),
            "planning_start_utc": str(grid.starts[0]), "planning_end_utc": str(grid.ends[-1]),
            "physical_planning_intervals": len(grid.interval_ids), "terminal_target_mwh": terminal,
            "terminal_minimum_mwh": terminal_minimum,
            "terminal_target_soc_percent": terminal_soc,
            "terminal_minimum_soc_percent": configured_minimum_soc,
            "minimum_soc_percent_by_boundary": indexed_minimum_soc,
            "target_soc_percent_by_boundary": indexed_target_soc,
            "minimum_energy_mwh_by_boundary": indexed_minimum,
            "target_energy_mwh_by_boundary": indexed_target,
            "projected_boundary_energy_mwh": boundary.energy_mwh, "locked_prefix_projection": projection,
            "locked_prefix_intervals": len(projection), "modeled_auctions": list(masks),
            "known_auctions": list(self.known[day]), "fixed_commitment_auctions": list(self.submitted[day]),
            "pending_position_abs_mwh": sum(abs(value) for value in pending_positions), **provenance}
        self.projections.append({"delivery_day": day, "auction": event.auction,
            "cutoff_utc": cutoff.isoformat(), "planning_start_utc": str(grid.starts[0]),
            "boundary_kind": "ida3_noon" if first else "delivery_midnight",
            "predicted_initial_energy_mwh": boundary.energy_mwh,
            "actual_initial_energy_mwh": None, "prediction_error_mwh": None,
            **({"predicted_initial_battery_health": asdict(boundary.battery_health),
                "actual_initial_battery_health": None, "soh_prediction_error": None}
               if self.aging.mode in {"naumann_lfp", "linear_soh"} else {}),
            **({"projection_mode": "projected_soc_mpc_deterministic",
                "mpc_plan_cutoff_utc": next(iter(self.realtime.state.latest_plan.values()), {}).get("issued_at"),
                "projection_fallback_intervals": sum(bool(row.get("projection_fallback")) for row in projection),
                "deterministic_projection_provenance": deterministic_provenance} if self.realtime else {}), **provenance})
        if (self.config["continuous_optimization"].get("ida3_next_day_horizon", False)
                and event.auction == "IDA3"):
            inputs, diagnostic = self._extend_ida3_inputs(instance, cutoff, inputs, diagnostic)
        return inputs, diagnostic

    def _extend_ida3_inputs(self, instance, cutoff, initial, diagnostic):
        """Extend an IDA3 plan across midnight while keeping future bids provisional."""
        if self.strategy != "integrated" or self.realtime is not None:
            raise ValueError("Extended IDA3 requires integrated greedy tracking")
        if self.config["continuous_optimization"].get("pv_ensemble", {}).get("enabled", False):
            raise ValueError("Extended IDA3 currently requires deterministic PV")
        if self.config.get("energy_price_forecast", {}).get("auction_enabled", False):
            raise ValueError("Extended IDA3 currently requires the explicit auction price oracle")
        day = instance.delivery_day
        following = (pd.Timestamp(day) + pd.Timedelta(days=1)).date().isoformat()
        if following not in self.daily:
            raise ValueError(f"Extended IDA3 requires next-day context for {following}")
        future = self.daily[following]
        future_grid = future["grid"]
        grid = DeliveryGrid(initial.grid.interval_ids + future_grid.interval_ids,
            initial.grid.starts + future_grid.starts, initial.grid.ends + future_grid.ends)
        starts = pd.DatetimeIndex(grid.starts)
        pv, pv_provenance = self._forecast(cutoff, starts, "IDA3")
        current_len = len(initial.grid.interval_ids)
        total = len(grid.interval_ids)
        current_event = instance.event
        events = [("IDA3", day, current_event)]
        for event in future["schedule"]:
            events.append((f"{following}:{event.auction}", following, event))
        masks, prices, resolutions, submission_times = {}, {}, {}, {}
        for key, delivery_day, event in events:
            source = self.daily[delivery_day]
            mask = np.zeros(total, dtype=bool)
            eligible_ids = {source["grid"].interval_ids[index] for index in event.eligible_intervals}
            for index, product in enumerate(grid.interval_ids):
                mask[index] = product in eligible_ids
            curve = np.zeros(total, dtype=float)
            source_prices = np.asarray(source["prices"][event.auction], dtype=float)
            source_indices = {product: index for index, product in enumerate(source["grid"].interval_ids)}
            for index in np.flatnonzero(mask):
                value = source_prices[source_indices[grid.interval_ids[index]]]
                if not np.isfinite(value):
                    raise ValueError(f"Missing eligible price for {delivery_day}/{event.auction}")
                curve[index] = value
            masks[key] = tuple(bool(value) for value in mask)
            prices[key] = curve[None, :]
            resolutions[key] = source["native_interval_minutes_by_auction"][event.auction]
            submission_times[key] = event.submission_at
        node = InformationNode("root", None, cutoff.to_pydatetime())
        tree = InformationTree((node,), ("root",), {key: ("root",) for key in masks},
                               (tuple("root" for _ in grid.interval_ids),))
        scenarios = ScenarioBundle(("oracle",), np.ones(1), pv[None, :], prices,
            np.zeros((1, total)), origin="perfect-price / deterministic-PV",
            provenance={"auction_eligible_product_indices": {key: list(np.flatnonzero(mask))
                        for key, mask in masks.items()}, "price_information": "actual_future_clearing_price_oracle"})
        floor = self.prepared["terminal_minimum_energy_mwh"]
        target = self.prepared["terminal_energy_mwh"]
        target_soc, floor_soc = relative_terminal_soc(self.config["state"], self.aging.mode)
        if target_soc is not None:
            target = None
        if floor_soc is not None:
            floor = None
        if (floor is None and floor_soc is None) == (target is None and target_soc is None):
            raise ValueError("Extended IDA3 requires exactly one midnight SOC target or minimum")
        # The optional look-ahead policy leaves the first midnight free while
        # retaining the configured target or floor at the final midnight.
        enforce_intermediate = self.config["continuous_optimization"].get("ida3_enforce_intermediate_soc", True)
        boundaries = (current_len, total) if enforce_intermediate else (total,)
        floor_boundaries = {} if floor is None else {index: floor for index in boundaries}
        target_boundaries = {} if target is None else {index: target for index in boundaries}
        floor_soc_boundaries = {} if floor_soc is None else {index: floor_soc for index in boundaries}
        target_soc_boundaries = {} if target_soc is None else {index: target_soc for index in boundaries}
        pending = np.concatenate((np.asarray(initial.pending_position_mwh, dtype=float),
                                  np.zeros(len(future_grid.interval_ids))))
        inputs = replace(initial, grid=grid, scenarios=scenarios, tree=tree, auction_eligibility=masks,
            terminal_target_mwh=None, terminal_minimum_mwh=None,
            terminal_target_soc_percent=None, terminal_minimum_soc_percent=None,
            minimum_energy_mwh_by_boundary=floor_boundaries,
            target_energy_mwh_by_boundary=target_boundaries,
            minimum_soc_percent_by_boundary=floor_soc_boundaries,
            target_soc_percent_by_boundary=target_soc_boundaries,
            pending_position_mwh=pending, native_interval_minutes_by_auction=resolutions,
            auction_submission_times=submission_times)
        diagnostic.update(planning_end_utc=str(grid.ends[-1]), physical_planning_intervals=total,
            modeled_auctions=list(masks), minimum_energy_mwh_by_boundary=floor_boundaries,
            target_energy_mwh_by_boundary=target_boundaries,
            minimum_soc_percent_by_boundary=floor_soc_boundaries,
            target_soc_percent_by_boundary=target_soc_boundaries,
            modeled_midnight_boundary_indices=[current_len, total],
            ida3_enforce_intermediate_soc=enforce_intermediate,
            target_delivery_days=[day, following], extended_ida3=True,
            auction_price_information="actual_future_clearing_price_oracle", **pv_provenance)
        for start, value in zip(future_grid.starts, pv[current_len:]):
            self.forecast_inputs.append({"delivery_day": following, "auction": "IDA3",
                "cutoff_utc": cutoff.isoformat(), "interval_start_utc": str(start),
                "pv_ac_forecast_mw": float(value), "forecast_role": "next_day_provisional",
                **pv_provenance})
        return inputs, diagnostic

    def _save_attempts(self, *, force=False):
        """Persist solver diagnostics incrementally for resume, or once at completion."""
        # Without restart checkpoints there is no need to rewrite all prior
        # diagnostics after each auction. Explicit final and failure writes
        # retain the same files for later analysis.
        if not self.checkpoint_enabled and not force:
            return
        _atomic_json(self.destination / "json/optimization_attempts.json", self.attempts)
        records = [solve_timing(row, category="perfect_pv_reference" if self.perfect else "replay",
            strategy=self.strategy, delivery_day=row["delivery_day"], auction=row["current_auction"],
            cutoff_utc=row["cutoff"], status=row["status"],
            rolled_back_for_resume=row.get("rolled_back_for_resume", False)) for row in self.attempts]
        _atomic_json(self.destination / "json/optimization_timing.json", optimization_timing_report(records))

    def _build_model(self, inputs):
        """Build the planning model using the standard exact-PV reduction."""
        if self.config.get("benchmark_policy", {}).get("matched_auction_loss") and self.reference_auction == "integrated":
            return build_model(inputs, continuous_imbalance=True, balance_expected_delivery=True)
        if self.reference_auction == "integrated":
            return build_model(inputs, continuous_imbalance=self.config.get("auction_steps", {}).get("continuous_imbalance", False))
        return build_model(inputs, auction_policy=self.reference_auction)

    def _submit(self, event, *, dispatch_after_award=False, retry_inputs=None):
        """Submit one immutable order and scope every change to its delivery book."""
        instance, cutoff = event.payload, event.at
        day, auction = instance.delivery_day, instance.event.auction
        # Enforce the input contract: Duplicate continuous submission `day`/`auction`.
        if not dispatch_after_award and (auction in self.submitted[day] or auction in self.offers.get(day, {})):
            raise RuntimeError(f"Duplicate continuous submission {day}/{auction}")
        frozen = self.prepared.get("frozen_commitments")
        if frozen is not None:
            source = frozen["submissions"][day][auction]
            if pd.Timestamp(source["cutoff_utc"]) != cutoff:
                raise ValueError("Frozen ledger submission time differs from the auction calendar")
            self._commit_quantities(day, auction, cutoff, source["quantities"])
            snapshot = deepcopy(frozen["plan_snapshots"][day][auction])
            self.plan_snapshots[day][auction] = snapshot
            self.control_plan.update({row["interval_id"]: row for row in snapshot})
            return {"optimization_performed": False, "order_policy": "immutable_frozen_ledger"}
        # Perfect information needs only the first solve of this delivery day.
        # Later gates submit its saved orders without replacing physical commands.
        if self.perfect and not self.perfect_reoptimizes and self.plan_snapshots[day]:
            source, snapshot = next(iter(self.plan_snapshots[day].items()))
            by_product = {row["interval_id"]: row for row in snapshot}
            products = [self.daily[day]["grid"].interval_ids[index]
                for index in instance.event.eligible_intervals]
            column = f"planned_trade_{auction}_mwh"
            # Enforce the input contract: Perfect-PV initial plan has no complete retained auction order.
            if any(product not in by_product or column not in by_product[product] for product in products):
                raise RuntimeError("Perfect-PV initial plan has no complete retained auction order")
            quantities = {product: float(by_product[product][column]) for product in products}
            self._commit_quantities(day, auction, cutoff, quantities)
            return {"optimization_performed": False,
                "order_policy": "retained_initial_perfect_pv_plan", "plan_source_auction": source,
                "plan_source_delivery_day": day,
                "plan_source_cutoff_utc": snapshot[0]["optimizer_cutoff_utc"],
                "submitted_product_count": len(quantities)}
        if self.progress and self.config["continuous_optimization"].get("ida3_next_day_horizon", False):
            self.progress(f"Starting auction optimization for {day}/{auction}")
        if retry_inputs is not None:
            inputs, diagnostic = retry_inputs
        elif dispatch_after_award:
            inputs, diagnostic = self._planning_inputs(instance, cutoff, forecast_cutoff=instance.event.submission_at)
            diagnostic["solve_role"] = "award_dispatch"
        else:
            inputs, diagnostic = self._planning_inputs(instance, cutoff)
            if self.step_policy:
                from .auction_step_policy import auction_inputs
                inputs = auction_inputs(inputs, self.config, self.daily[day], instance.event,
                    self.prepared.get("correction_profile", {}))
        planning_diagnostic = diagnostic.copy()
        built = self._build_model(inputs)
        diagnostic.update(trade_variable_count=len(built.variables["trades"]),
            trade_variable_counts_by_auction={name: sum(key[0] == name for key in built.variables["trades"])
                for name in inputs.auction_eligibility})
        settings = dict(self.config["solver"])
        if retry_inputs is not None:
            settings.update(feasibility_tolerance=1e-9, integrality_tolerance=1e-9)
            diagnostic["numerical_validation_retry"] = True
        name = f"{day}_{auction}_{cutoff.strftime('%Y%m%dT%H%M%SZ')}"
        # Export LP files only when the study explicitly requests them.
        if self.config["experiment_outputs"].get("save_model_files", False):
            settings["export_path"] = str(self.destination / "models" / f"{name}.lp")
        # When `self.config['execution'].get('save_infeasibility_diagnostics', False)`, set `settings['iis_path']` using `str(self.destination / 'models' / f'{name}_infeasible.ilp')`.
        if self.config["execution"].get("save_infeasibility_diagnostics", False):
            settings["iis_path"] = str(self.destination / "models" / f"{name}_infeasible.ilp")
        try:
            result = solve_model(built, SolverSettings(**settings))
        finally:
            built.model.dispose()
        diagnostic.update(result.diagnostics)
        diagnostic.update(status=result.status, objective_eur=result.objective_eur,
            attempt_id=len(self.attempts), fallback_applied=False,
            pv_scenario_ids=list(inputs.scenarios.scenario_ids),
            pv_scenario_probabilities=inputs.scenarios.probabilities.tolist(),
            planning_imbalance_penalty_eur_per_mwh=inputs.imbalance_penalty_eur_per_mwh)
        if self.progress and self.config["continuous_optimization"].get("ida3_next_day_horizon", False):
            self.progress(f"Auction {day}/{auction}: {result.status}; "
                          f"solver time {float(result.diagnostics.get('runtime_seconds') or 0):.2f}s")
        self.attempts.append(diagnostic)
        self._save_attempts()
        # When `not result.has_incumbent`, set `snapshots` using `self.plan_snapshots[day]`.
        if not result.has_incumbent:
            snapshots = self.plan_snapshots[day]
            # Enforce the input contract: Continuous `self.strategy` `day`/`auction`: `result.status`: `result.message`.
            if (result.status != "infeasible" or
                    self.config["execution"].get("infeasible_auction_policy", "error") != "previous_plan" or not snapshots):
                raise RuntimeError(f"Continuous {self.strategy} {day}/{auction}: {result.status}: {result.message}")
            previous = next(reversed(snapshots))
            retained = snapshots[previous]
            by_product = {row["interval_id"]: row for row in retained}
            products = [self.daily[day]["grid"].interval_ids[index] for index in instance.event.eligible_intervals]
            column = f"planned_trade_{auction}_mwh"
            # Enforce the input contract: Continuous fallback has no complete target-day prior order plan.
            if any(product not in by_product or column not in by_product[product] for product in products):
                raise RuntimeError("Continuous fallback has no complete target-day prior order plan")
            quantities = {product: 0.0 if self.current_only else float(by_product[product][column]) for product in products}
            if self.xbid is not None:
                adjustments = self.xbid.limit_retained_auction_orders(inputs, auction, quantities)
                diagnostic["xbid_poi_limited_retained_orders"] = {
                    key: {"retained_mwh": quantities[key], "submitted_mwh": value} for key, value in adjustments.items()}
                quantities.update(adjustments)
            self._commit_quantities(day, auction, cutoff, quantities)
            first = pd.Timestamp(inputs.grid.starts[0])
            snapshot = []
            # Submit one immutable order and scope every change to its delivery book for each `prior` in `retained`.
            for prior in retained:
                # Skip the current item when `pd.Timestamp(prior['interval_start_utc']) < first`.
                if pd.Timestamp(prior["interval_start_utc"]) < first:
                    continue
                row = {**prior, "auction": auction, "optimizer_cutoff_utc": cutoff.isoformat(),
                    "plan_status": "previous_plan_after_infeasible_reoptimization",
                    "plan_source_auction": previous, "plan_source_delivery_day": day,
                    "auction_trade_mwh": quantities.get(prior["interval_id"], 0.0)}
                self.control_plan[row["interval_id"]] = row
                snapshot.append(row)
            self.plan_snapshots[day][auction] = snapshot
            diagnostic.update(fallback_applied=True, fallback_policy="previous_plan",
                fallback_order_policy="zero_new_trades" if self.current_only else "previous_planned_trades",
                plan_source_auction=previous, plan_source_delivery_day=day)
            self.solves.append(diagnostic)
            self._save_attempts()
            return
        # Gurobi may return numerical residuals at its configured tolerances.
        # Keep model bounds intact, while checking continuous and binary
        # residuals against their distinct solver tolerances.
        solver_feasibility_tolerance = float(result.diagnostics.get("feasibility_tolerance") or 1e-6)
        solver_integrality_tolerance = float(result.diagnostics.get("integrality_tolerance") or 1e-5)
        tolerances = continuous_tolerances(self.config)
        validation_tolerance = max(tolerances.physical_absolute, 2.0 * solver_feasibility_tolerance)
        validation_integrality_tolerance = self.config["execution"].get(
            "validation_integrality_tolerance", solver_integrality_tolerance)
        objective_relative_tolerance = self.config["execution"].get("validation_objective_relative_tolerance", 1e-8)
        validation = validate_solution(inputs, result, tolerance=validation_tolerance,
            integrality_tolerance=validation_integrality_tolerance,
            battery_energy_balance_tolerance=self.config["execution"].get(
                "validation_battery_energy_balance_tolerance_mwh", validation_tolerance),
            objective_relative_tolerance=objective_relative_tolerance,
            component_absolute_tolerance=tolerances.money_absolute_eur,
            component_relative_tolerance=tolerances.relative,
            allow_reported_objective_warning=True)
        # Persist replay corrections even when validation stops the study.
        if "naumann_replay_command_projection" in result.diagnostics:
            diagnostic["naumann_replay_command_projection"] = result.diagnostics["naumann_replay_command_projection"]
        diagnostic["solution_validation_tolerance"] = validation_tolerance
        diagnostic["solution_validation_integrality_tolerance"] = validation_integrality_tolerance
        diagnostic["solution_validation_battery_energy_balance_tolerance_mwh"] = self.config["execution"].get(
            "validation_battery_energy_balance_tolerance_mwh", validation_tolerance)
        diagnostic["solution_validation_objective_relative_tolerance"] = objective_relative_tolerance
        diagnostic["solution_validation_component_absolute_tolerance_eur"] = tolerances.money_absolute_eur
        diagnostic["solution_validation_component_relative_tolerance"] = tolerances.relative
        # Preserve the position residual even when compact validation output is selected.
        position_errors = {name: value for name, value in validation.max_errors.items()
                           if name.startswith(("cumulative_poi_", "final_poi_"))}
        diagnostic["solution_position_poi_max_excess_mwh"] = max(position_errors.values(), default=0.)
        validation_mode = self.config["continuous_optimization"].get("validation_diagnostics", "full")
        diagnostic["validation"] = auction_validation_record(validation, validation_mode)
        # Enforce the input contract: Continuous solution validation failed: `validation.violations`.
        if not validation.valid:
            self._save_attempts()
            if self.step_policy and retry_inputs is None:
                return self._submit(event, dispatch_after_award=dispatch_after_award,
                    retry_inputs=(inputs, planning_diagnostic))
            raise RuntimeError(f"Continuous solution validation failed: {validation.violations}")
        midnight_boundaries = (set(inputs.minimum_energy_mwh_by_boundary)
            | set(inputs.target_energy_mwh_by_boundary)
            | set(inputs.minimum_soc_percent_by_boundary)
            | set(inputs.target_soc_percent_by_boundary)
            | set(diagnostic.get("modeled_midnight_boundary_indices", ())))
        if midnight_boundaries:
            diagnostic["planned_midnight_energy_mwh"] = {
                pd.Timestamp(inputs.grid.starts[0] if index == 0 else inputs.grid.ends[index - 1]).isoformat():
                    float(result.arrays["energy_mwh"][0, index])
                for index in sorted(midnight_boundaries)}
        if validation.warnings and self.progress:
            self.progress(f"Continuous {self.strategy} {day}/{auction}: {validation.warnings[0]}")
        if self.config.get("benchmark_policy", {}).get("matched_auction_loss") and self.reference_auction == "integrated":
            residual = result.arrays["grid_mw"] * inputs.grid.delta_hours - result.arrays["net_position_mwh"]
            adjustable = np.any(list(inputs.auction_eligibility.values()), axis=0)
            mean = inputs.scenarios.probabilities @ residual
            error = float(np.max(np.abs(mean[adjustable]), initial=0.))
            if error > self.numerical_tolerances.physical_absolute:
                raise ValueError("Expected PV delivery does not back the benchmark nomination")
            diagnostic["maximum_expected_nomination_error_mwh"] = error
        diagnostic["expected_auction_revenue_eur"] = float(np.dot(
            inputs.scenarios.probabilities, result.components["auction_revenue"]))
        self.solves.append(diagnostic)
        # When `day not in self.initial_expectations`, set `self.initial_expectations[day]` using `float(result.objective_eur)`.
        if day not in self.initial_expectations:
            self.initial_expectations[day] = float(result.objective_eur)
            self.initial_revenues[day] = diagnostic["expected_auction_revenue_eur"]
        retain_submission_plan = self.reuse_ida_quantity_dispatch and auction in {"IDA2", "IDA3"}
        if self.step_policy and not dispatch_after_award and (inputs.stepped_auction or not retain_submission_plan):
            if inputs.stepped_auction:
                steps = getattr(result, f"{auction.lower()}_bid_steps")
                self.offers.setdefault(day, {})[auction] = [asdict(step) for step in steps if step.quantity_mwh > 0]
            else:
                owner = inputs.tree.bid_nodes[auction][0]
                fixed = {product: float(q) for (name, node, product), q in result.trades.items()
                    if name == auction and node == owner}
                self._commit_quantities(day, auction, cutoff, fixed)
            self._save_attempts()
            return
        if dispatch_after_award:
            quantities = self.submitted[day][auction]
        else:
            owners = inputs.tree.bid_nodes[auction]
            if len(set(owners)) != 1:
                raise RuntimeError("Current continuous auction order is not shared at its cutoff")
            quantities = {product: float(q) for (name, node, product), q in result.trades.items()
                if name == auction and node == owners[0]}
            self._commit_quantities(day, auction, cutoff, quantities)
        snapshot = []
        future_snapshot = []
        # Submit one immutable order and scope every change to its delivery book for each `(index, product)` in `enumerate(inputs.grid.interval_ids)`.
        for index, product in enumerate(inputs.grid.interval_ids):
            product_day = self.day_for_product[product]
            commands = {name: max(0.0, float(result.arrays[name][0, index]))
                for name in ("charge_mw", "discharge_mw", "curtailment_mw")}
            row = {"delivery_day": product_day, "auction": auction, "interval_id": product,
                "interval_start_utc": str(inputs.grid.starts[index]), "interval_end_utc": str(inputs.grid.ends[index]),
                "optimizer_cutoff_utc": cutoff.isoformat(), "plan_status": "optimized",
                "pv_forecast_vintage_utc": diagnostic["pv_forecast_vintage_utc"],
                "pv_forecast_available_at_utc": diagnostic["pv_forecast_available_at_utc"],
                "pv_ac_forecast_mw": float(inputs.scenarios.pv_ac_mw[0, index]),
                **commands, "net_battery_dispatch_mw": commands["discharge_mw"] - commands["charge_mw"],
                "expected_grid_mw": float(result.arrays["grid_mw"][0, index]),
                "planned_net_position_mwh": float(result.arrays["net_position_mwh"][0, index]),
                "soc_start_mwh": float(result.arrays["energy_mwh"][0, index]),
                "soc_end_mwh": float(result.arrays["energy_mwh"][0, index + 1]),
                "auction_trade_mwh": quantities.get(product, 0.0), "snapshot_scenario_count": len(inputs.scenarios.scenario_ids)}
            row.update(forecast_health_record(result.arrays, index, 0, self.plant.battery,
                self.aging, energy_start=result.arrays["energy_mwh"][0, index],
                energy_end=result.arrays["energy_mwh"][0, index + 1]))
            # Submit one immutable order and scope every change to its delivery book for each `planned` in `self.daily[day]['schedule']`.
            for planned in self.daily[product_day]["schedule"]:
                model_auction = (f"{product_day}:{planned.auction}"
                                 if product_day != day else planned.auction)
                if model_auction in inputs.tree.bid_nodes:
                    node = inputs.tree.bid_nodes[model_auction][0]
                    quantity = result.trades.get((model_auction, node, product), 0.0)
                else:
                    quantity = self.submitted[product_day].get(planned.auction, {}).get(product, 0.0)
                row[f"planned_trade_{planned.auction}_mwh"] = float(quantity)
            if product_day == day:
                self.control_plan[product] = row
                snapshot.append(row)
            else:
                # Future-day bids are only a shadow plan until their own gate.
                row["plan_status"] = "provisional_previous_day_ida3"
                row["plan_source_delivery_day"] = day
                future_snapshot.append(row)
        self.plan_snapshots[day][auction] = snapshot
        if future_snapshot:
            next_day = future_snapshot[0]["delivery_day"]
            self.plan_snapshots[next_day]["previous_day_IDA3"] = future_snapshot
        self._save_attempts()

    def _commit_quantities(self, day, auction, cutoff, quantities, *, booking_time=None):
        """Charge once when the quantity binds, preserving the original submission time."""
        self.submitted[day][auction] = quantities
        state, charged, _ = account_trade_fees(self.fees, self.market.transaction_fee_state,
            [{"auction": auction, "submission_time": cutoff, "interval_id": product,
              "quantity_mwh": quantity, "trade_id": f"{day}:{auction}:{product}",
              **({"fee_booking_time": booking_time} if booking_time is not None else {})}
             for product, quantity in quantities.items()])
        self.market = replace(self.market, transaction_fee_state=state)
        self.fee_records.update({row["trade_id"]: row for row in charged})

    def _publish(self, event):
        """Book each fixed quantity at its actual clearing price exactly once."""
        day, auction = event.payload.delivery_day, event.payload.event.auction
        if self.step_policy and auction not in self.known[day]:
            if auction in self.offers.get(day, {}):
                from .da_contingent_replay import simulated_awards
                daily = self.daily[day]
                prices = {daily["grid"].interval_ids[t]: daily["prices"][auction][t]
                    for t in event.payload.event.eligible_intervals}
                quantity, _, _ = simulated_awards(self.offers[day][auction], prices,
                    self.config["auction_steps"]["marginal_fill_fraction"])
                self._commit_quantities(day, auction, event.payload.event.submission_at, quantity, booking_time=event.at)
        # Enforce the input contract: Invalid publication state for `day`/`auction`.
        if auction not in self.submitted[day] or auction in self.known[day]:
            raise RuntimeError(f"Invalid publication state for {day}/{auction}")
        previous = self.market.cashflow_eur
        grid = self.daily[day]["grid"]
        indices = {product: index for index, product in enumerate(grid.interval_ids)}
        # Book each fixed quantity at its actual clearing price exactly once for each `(product, quantity)` in `self.submitted[day][auction].items()`.
        for product, quantity in self.submitted[day][auction].items():
            trade_id = f"{day}:{auction}:{product}"
            self.market = self.market.accept(AcceptedTrade(auction,
                event.payload.event.submission_at.to_pydatetime(), event.at.to_pydatetime(),
                product, quantity, float(self.daily[day]["prices"][auction][indices[product]]), trade_id,
                transaction_fee_eur=self.fee_records[trade_id]["transaction_fee_eur"]))
        self.known[day].append(auction)
        self.publications.append({"delivery_day": day, "auction": auction,
            "published_at": event.at.isoformat(), "booked_cashflow_eur": self.market.cashflow_eur - previous,
            "booked_trades": len(self.submitted[day][auction])})
        # The committed position feeds the grid tracker immediately. Keep the
        # DA refresh and refresh any later auction that actually submitted steps.
        if self.step_policy and (not self.reuse_ida_quantity_dispatch or auction == "DA"
                                or (auction in {"IDA2", "IDA3"} and auction in self.offers.get(day, {}))):
            self._submit(event, dispatch_after_award=True)

    def _update_projection_actuals(self):
        """Resolve predictions only when their physical boundary is reached."""
        # Resolve predictions only when their physical boundary is reached for each `prediction` in `self.projections`.
        for prediction in self.projections:
            # Update `prediction['actual_initial_energy_mwh']` when this condition is met.
            if prediction["actual_initial_energy_mwh"] is None and pd.Timestamp(prediction["planning_start_utc"]) == self.state.timestamp:
                prediction["actual_initial_energy_mwh"] = self.state.energy_mwh
                prediction["prediction_error_mwh"] = self.state.energy_mwh - prediction["predicted_initial_energy_mwh"]
                if self.aging.mode in {"naumann_lfp", "linear_soh"}:
                    actual_health = asdict(self.state.battery_health)
                    prediction["actual_initial_battery_health"] = actual_health
                    prediction["soh_prediction_error"] = (
                        actual_health["committed_soh"]
                        - prediction["predicted_initial_battery_health"]["committed_soh"])

    def _control(self, event):
        """Issue baseline retained commands or the first validated physical MPC action."""
        self._update_projection_actuals()
        if self.realtime is not None:
            self.realtime.issue(event.payload, event.at)
            if self.xbid is not None:
                self.xbid.correct(event.payload, event.at)
            return
        product = self.grid.interval_ids[event.payload]
        commands, detail, policy, target = self._commands(product)
        # Update `(projected, _)` when this condition is met.
        if detail["auction"] == "pre_participation":
            projected, _ = execute_interval(state=self.state, start=self.grid.starts[event.payload],
                end=self.grid.ends[event.payload], pv_ac_mw=float(detail["pv_ac_forecast_mw"]),
                requested_charge_mw=commands[0], requested_discharge_mw=commands[1], requested_curtailment_mw=commands[2],
                plant=self.plant, degradation_settings=self.aging, dispatch_policy=policy, grid_target_mw=target,
                numerical_tolerance=self.numerical_tolerances.physical_absolute)
            detail = {**detail, "soc_end_mwh": projected.energy_mwh}
        self.pending[product] = {"commands": commands, "detail": dict(detail), "policy": policy, "target": target}
        if self.xbid is not None:
            self.xbid.correct(event.payload, event.at)

    def _observe(self, event):
        """Advance actual physical state with realized interval-average production."""
        index = event.payload
        product = self.grid.interval_ids[index]
        pending = self.pending[product]
        charge, discharge, curtail = pending["commands"]
        # An issued fraction is an actuator policy, not knowledge given to the optimizer.
        fraction = pending["detail"].get("pv_utilization_fraction")
        if fraction is not None:
            curtail = (1 - fraction) * float(self.prepared["full_realized_pv"][index])
        self.state, record = execute_interval(state=self.state,
            start=self.grid.starts[index], end=self.grid.ends[index],
            pv_ac_mw=float(self.prepared["full_realized_pv"][index]),
            requested_charge_mw=charge, requested_discharge_mw=discharge, requested_curtailment_mw=curtail,
            plant=self.plant, degradation_settings=self.aging, dispatch_policy=pending["policy"],
            grid_target_mw=pending["target"], numerical_tolerance=self.numerical_tolerances.physical_absolute)
        detail = pending["detail"]
        self.records[product] = {"interval_id": product, "start": str(self.grid.starts[index]),
            "end": str(self.grid.ends[index]), "delivery_day": self.day_for_product[product],
            **record, "active_plan_auction": detail["auction"],
            "active_plan_delivery_day": detail.get("delivery_day", self.day_for_product[product]),
            "plan_cutoff_utc": detail.get("optimizer_cutoff_utc"),
            "pv_ac_forecast_mw": detail.get("pv_ac_forecast_mw"),
            "pv_forecast_vintage_utc": detail.get("pv_forecast_vintage_utc"),
            "pv_forecast_available_at_utc": detail.get("pv_forecast_available_at_utc"),
            "planned_energy_end_mwh": detail.get("soc_end_mwh"),
            **({"planned_available_capacity_end_mwh": detail.get("forecast_available_capacity_end_mwh"),
                "planned_health_lower_end": detail.get("forecast_health_lower_end")}
               if self.aging.mode in {"naumann_lfp", "linear_soh"} else {}),
            **({"controller": self.dispatch_policy, "mpc_solve_id": detail.get("mpc_solve_id"),
                "pv_utilization_fraction": fraction, "mpc_fallback": detail.get("mpc_fallback", False),
                "mpc_failure_reason": detail.get("mpc_failure_reason"),
                "expected_absolute_imbalance_mwh": detail.get("expected_absolute_imbalance_mwh"),
                "expected_shortfall_mwh": detail.get("expected_shortfall_mwh")} if self.realtime else {})}
        if self.realtime is not None:
            self.realtime.state.outstanding_action = None
        self._update_projection_actuals()

    def _settle(self, event):
        """Preserve each quarter-hour's realized settlement and operating costs."""
        index = event.payload
        product = self.grid.interval_ids[index]
        record = self.records[product]
        position = self._position(product)
        imbalance = record["grid_mw"] * self.grid.delta_hours[index] - position
        curve = self.prepared["imbalance_prices_eur_per_mwh"]
        # Enforce the input contract: Continuous profit comparisons require settlement.enabled: true and actual settlement prices.
        if curve is None:
            raise ValueError("Continuous profit comparisons require settlement.enabled: true and actual settlement prices")
        record.update(net_position_mwh=position, imbalance_mwh=imbalance,
            imbalance_price_eur_mwh=float(curve[index]), imbalance_cashflow_eur=imbalance * float(curve[index]),
            imbalance_penalty_eur=(abs(imbalance) * self.trading["imbalance_penalty_eur_per_mwh"]
                if self.trading.get("optimize_imbalances", True) and not (self.curve_benchmark or
                self.config["continuous_optimization"].get("pv_ensemble", {}).get("enabled", False)) else 0.0),
            illustrative_imbalance_penalty_eur=(abs(imbalance) * self.trading["imbalance_penalty_eur_per_mwh"]
                if self.trading.get("optimize_imbalances", True) and (self.curve_benchmark or
                self.config["continuous_optimization"].get("pv_ensemble", {}).get("enabled", False)) else 0.0),
            import_fee_eur=max(0.0, -record["grid_mw"]) * self.grid.delta_hours[index] * self.trading["grid_import_fee_eur_per_mwh"])
        if self.realtime is not None:
            # Planning deterrence and terminal values are never real cash charges.
            record["imbalance_penalty_eur"] = 0.0
            record["illustrative_imbalance_penalty_eur"] = 0.0
        negative = self.prepared.get("imbalance_negative_prices_eur_per_mwh")
        if negative is not None:
            record["imbalance_negative_price_eur_mwh"] = float(negative[index])
            record["imbalance_cashflow_eur"] = max(imbalance, 0) * float(curve[index]) + min(imbalance, 0) * float(negative[index])
        self.pending.pop(product)

    def _handle(self, event):
        """Preserve event priorities; checkpoint after a complete midnight handoff."""
        handlers = {EventKind.AUCTION_SUBMISSION: self._submit, EventKind.AUCTION_RESULTS: self._publish,
            EventKind.PHYSICAL_CONTROL: self._control, EventKind.OBSERVATION_AVAILABLE: self._observe,
            EventKind.SETTLEMENT: self._settle}
        # A midnight observation may reach EOL before same-time new controls or
        # submissions. Finish the old settlement without creating a new action.
        stopped_action = (at_battery_end_of_life(getattr(self, "state", None), getattr(self, "aging", None))
            and event.kind in {EventKind.AUCTION_SUBMISSION, EventKind.PHYSICAL_CONTROL})
        detail = ({"battery_health_action": "skipped_at_end_of_life"}
            if stopped_action else handlers[event.kind](event))
        # Update `detail` when this condition is met.
        if event.kind == EventKind.AUCTION_SUBMISSION:
            detail = {"auction": event.payload.event.auction,
                "optimization_performed": not stopped_action, **(detail or {})}
        self.event_trace.append({"at": event.at.isoformat(), "kind": event.kind.name, "sequence": event.sequence,
            "delivery_day": event.payload.delivery_day if isinstance(event.payload, ContinuousAuction)
                else self.day_for_product[self.grid.interval_ids[event.payload]], **(detail or {})})
        # Apply this branch only when its condition is met.
        if event.kind == EventKind.SETTLEMENT and event.at.tz_convert(self.prepared["calendar"].timezone).time().isoformat() == "00:00:00":
            self.save_checkpoint(event)
            # When `self.progress`, set `day` using `self.day_for_product[self.grid.interval_ids[event.payload]]`.
            if self.progress:
                day = self.day_for_product[self.grid.interval_ids[event.payload]]
                capacity = self.plant.battery.capacity_mwh
                if self.aging.mode in {"naumann_lfp", "linear_soh"}:
                    capacity *= self.state.battery_health.committed_soh
                soc = f"{100 * self.state.energy_mwh / capacity:.2f}%" if capacity else "not applicable"
                self.progress(f"Continuous {self.strategy}: completed {day}; "
                    f"SOC {soc}" + (f" of available capacity; SOH {100 * self.state.battery_health.committed_soh:.3f}%"
                        if self.aging.mode in {"naumann_lfp", "linear_soh"} else "") + "; "
                    f"{len(self.solves)} auction solves")
            if at_battery_end_of_life(getattr(self, "state", None), getattr(self, "aging", None)):
                raise BatteryEndOfLifeReached(self.state)

    def _final_dispatch_and_ledger(self):
        """Reconcile the global ledger and allocate increments to delivery products."""
        # Enforce the input contract: Continuous replay did not execute the complete delivery window.
        if len(self.records) != len(self.grid.interval_ids):
            raise RuntimeError("Continuous replay did not execute the complete delivery window")
        checked_state, checked, fee_summary = account_trade_fees(self.fees, self.fees.initial_state,
            [{**asdict(trade), **({"fee_booking_time": trade.publication_time}
                if trade.auction in self.offers.get(self.day_for_product[trade.interval_id], {}) else {})}
             for trade in self.market.accepted_trades])
        reference = {row["trade_id"]: row for row in checked}
        # Enforce the input contract: Continuous fees do not reconcile to the immutable executed ledger.
        tolerances = continuous_tolerances(self.config)
        if not tolerances.close(checked_state.cumulative_fees_eur,
                                self.market.transaction_fee_state.cumulative_fees_eur, monetary=True):
            raise RuntimeError("Continuous fees do not reconcile to the immutable executed ledger")
        # Reconcile the global ledger and allocate increments to delivery products for each `(month, volume)` in `self.market.transaction_fee_state.monthly_volume_mwh.items()`.
        for month, volume in self.market.transaction_fee_state.monthly_volume_mwh.items():
            # Enforce the input contract: Continuous monthly operator volume does not reconcile.
            if not tolerances.close(volume, checked_state.monthly_volume_mwh.get(month, 0.0)):
                raise RuntimeError("Continuous monthly operator volume does not reconcile")
        ledger = [{**asdict(trade), **reference[trade.trade_id], "cashflow_eur": trade.cashflow_eur,
            "delivery_day": self.day_for_product[trade.interval_id]} for trade in self.market.accepted_trades]
        context_ledger = [row for row in ledger if row["delivery_day"] in self.context_days]
        if context_ledger:
            # Keep submitted context transactions auditable without counting
            # their future delivery cash flows in the scored period.
            pd.DataFrame(context_ledger).to_csv(self.destination / "csv/context_accepted_trades.csv", index=False)
            ledger = [row for row in ledger if row["delivery_day"] in self.days]
        revenue, fees = {}, {}
        xbid_cash, xbid_fees = {}, {}
        # Reconcile the global ledger and allocate increments to delivery products for each `row` in `ledger`.
        for row in ledger:
            product = row["interval_id"]
            if row["auction"] == "XBID":
                xbid_cash[product] = xbid_cash.get(product, 0.0) + row["cashflow_eur"]
                xbid_fees[product] = xbid_fees.get(product, 0.0) + row["transaction_fee_eur"]
            else:
                revenue[product] = revenue.get(product, 0.0) + row["cashflow_eur"]
            fees[product] = fees.get(product, 0.0) + row["transaction_fee_eur"]
        dispatch = pd.DataFrame([self.records[product] for product in self.grid.interval_ids])
        dispatch["auction_revenue_eur"] = dispatch.interval_id.map(revenue).fillna(0.0)
        dispatch["transaction_fee_eur"] = dispatch.interval_id.map(fees).fillna(0.0)
        if self.xbid is not None:
            dispatch["xbid_cashflow_eur"] = dispatch.interval_id.map(xbid_cash).fillna(0.0)
            dispatch["xbid_fee_eur"] = dispatch.interval_id.map(xbid_fees).fillna(0.0)
            dispatch["xbid_position_mwh"] = dispatch.interval_id.map(self.xbid.positions).fillna(0.0)
            dispatch["auction_position_mwh"] = dispatch.net_position_mwh - dispatch.xbid_position_mwh
        return dispatch, ledger, fee_summary

    def run(self):
        """Run or resume one continuous trajectory and finalize its typed outputs."""
        started = perf_counter()
        # EOL checkpoints remain reviewable and cannot silently start another
        # delivery day with outstanding contractual commitments.
        if at_battery_end_of_life(getattr(self, "state", None), getattr(self, "aging", None)):
            raise BatteryEndOfLifeReached(self.state)
        events = self.events
        # When `self.cursor is not None`, set `key` using `tuple(self.cursor)`.
        if self.cursor is not None:
            key = tuple(self.cursor)
            # Enforce the input contract: Continuous checkpoint cursor is not in this replay's event calendar.
            if not any(tuple(self._event_key(event)) == key for event in events):
                raise ValueError("Continuous checkpoint cursor is not in this replay's event calendar")
            events = [event for event in events if tuple(self._event_key(event)) > key]
        engine = EventEngine(events)
        try:
            engine.run({kind: self._handle for kind in (EventKind.AUCTION_SUBMISSION, EventKind.AUCTION_RESULTS,
                EventKind.PHYSICAL_CONTROL, EventKind.OBSERVATION_AVAILABLE, EventKind.SETTLEMENT)})
        except BaseException as error:
            if isinstance(error, BatteryEndOfLifeReached):
                write_json(self.destination / "json/battery_end_of_life.json", {
                    "status": error.status, "stopped_at": self.state.timestamp,
                    "final_state": asdict(self.state),
                    "accepted_trades": [asdict(trade) for trade in self.market.accepted_trades],
                    "submitted_quantities": self.submitted,
                    "unpriced_commitments": {day: {auction: quantities
                        for auction, quantities in submitted.items() if auction not in self.known[day]}
                        for day, submitted in self.submitted.items()},
                    "completed_intervals": len(self.records),
                    "requested_intervals": len(self.grid.interval_ids),
                    "cashflow_booked_eur": self.market.cashflow_eur,
                    "commitments_policy": "accepted quantities retained; no automatic replacement or new orders"})
                completed = [self.records[product] for product in self.grid.interval_ids
                             if product in self.records]
                pd.DataFrame(completed).to_csv(
                    self.destination / "csv/realized_dispatch_until_end_of_life.csv", index=False)
                write_json(self.destination / "json/event_trace.json", self.event_trace)
            # Preserve completed solve diagnostics for ordinary errors and
            # interrupts, even when restart checkpoints were disabled.
            if not self.checkpoint_enabled:
                try:
                    self._save_attempts(force=True)
                except Exception as flush_error:
                    error.add_note(f"Could not save solver diagnostics: {flush_error}")
            raise
        # Save completed solver diagnostics before any output reconciliation
        # so they are also available if a later reporting step fails.
        self._save_attempts(force=True)
        dispatch, ledger, fees = self._final_dispatch_and_ledger()
        if self.xbid is not None:
            self.xbid.save(self.destination)
        plans = [row for day in self.days for snapshot in self.plan_snapshots[day].values() for row in snapshot]
        context_plans = [row for day in self.context_days
                         for snapshot in self.plan_snapshots[day].values() for row in snapshot]
        if context_plans:
            # Preserve future plans without including their delivery products in
            # January dispatch, settlement or expected-plan scoring.
            pd.DataFrame(context_plans).to_csv(self.destination / "csv/context_dispatch_plans.csv", index=False)
        write_json(self.destination / "json/event_trace.json", self.event_trace)
        write_json(self.destination / "json/price_publications.json", self.publications)
        if self.step_policy:
            write_json(self.destination / "json/auction_offers.json", self.offers)
        saved_config = self.destination / "json/study_config.json"
        if not self.resume or not saved_config.exists():
            write_json(saved_config, self.config)
        pd.DataFrame(self.forecast_inputs).to_csv(self.destination / "csv/pv_forecast_inputs.csv", index=False)
        final_target_soc, final_minimum_soc = _terminal_soc_for_delivery(
            self.config, self.aging.mode, self.days[-1])
        final_capacity = (self.plant.battery.capacity_mwh * self.state.battery_health.committed_soh
            if self.aging.mode in {"naumann_lfp", "linear_soh"} else self.plant.battery.capacity_mwh)
        final_target = (self.prepared["terminal_energy_mwh"] if final_target_soc is None
            else final_capacity * final_target_soc / 100)
        final_minimum = (self.prepared["terminal_minimum_energy_mwh"] if final_minimum_soc is None
            else final_capacity * final_minimum_soc / 100)
        from ..reporting.continuous_outputs import save_continuous_strategy_outputs
        summary = save_continuous_strategy_outputs(self.config, self.destination, self.strategy,
            dispatch, pd.DataFrame(plans), ledger, self.solves, self.projections,
            summary_extra={"initial_expected_profit_by_day": self.initial_expectations,
                "initial_expected_auction_revenue_by_day": self.initial_revenues,
                "optimization_attempts": self.attempts, "transaction_fees": fees,
                "auction_planning_mode": "current_auction_only" if self.current_only else "integrated",
                "perfect_pv_reoptimize_at_each_auction": self.perfect_reoptimizes if self.perfect else None,
                "retained_auction_submission_count": sum(row.get("optimization_performed") is False
                    for row in self.event_trace),
                "policy_version": self.identity["policy_version"], "input_fingerprint": self.prepared["input_fingerprint"],
                "numerical_tolerances": asdict(self.numerical_tolerances),
                "final_state": asdict(self.state), "final_fee_state": asdict(self.market.transaction_fee_state),
                **health_summary(self.state, self.plant.battery, self.aging),
                "terminal_target_mwh": final_target,
                "terminal_target_soc_percent": final_target_soc,
                "auction_terminal_soc_scope": self.config["continuous_optimization"].get(
                    "terminal_soc_scope", "final_replay_day"),
                "terminal_minimum_mwh": final_minimum,
                "terminal_minimum_soc_percent": final_minimum_soc,
                "terminal_error_mwh": (None if final_target is None else
                    self.state.energy_mwh - final_target),
                "replay_wall_seconds_this_invocation": perf_counter() - started,
                "comparison_scope": ("Continuous physical MPC execution, deterministic open-loop boundary projection; configured terminal inventory treatment"
                    if self.realtime else "Continuous greedy tracking; IDA3 extends through the following day" if
                    self.config["continuous_optimization"].get("ida3_next_day_horizon", False) else
                    "Continuous physical execution, retained-plan boundary projection, one delivery-day planning horizon; configured auction terminal SOC scope")})
        if self.realtime is not None or self.prepared.get("frozen_commitments") is not None:
            from ..reporting.realtime_mpc import save_mpc_outputs
            extra = save_mpc_outputs(self.config, self.destination, dispatch,
                None if self.realtime is None else self.realtime.state, self.projections,
                history_archives=None if self.realtime is None else self.realtime.history_archives)
            summary.update(extra)
            write_json(self.destination / "json/kpis.json", summary)
        from ..reporting.continuous_decomposition import save_continuous_decomposition
        save_continuous_decomposition(self.config, dispatch, ledger, self.daily, self.destination)
        from ..reporting.continuous_ensemble import save_ensemble_diagnostics
        save_ensemble_diagnostics(self.destination, self.forecast_inputs, self.prepared,
                                  plots=self.config.get("experiment_outputs", {}).get("plots", True))
        write_json(self.destination / "json/manifest.json", {"status": "complete", **self.identity,
            "output_dir": str(self.destination), "days": list(self.days), "summary": summary})
        return summary


def replay_continuous_strategy(config, prepared, strategy, destination, resume=False, progress=None,
                               config_fingerprint=None):
    """Reuse one replay implementation for causal policies and perfect PV."""
    return ContinuousReplay(config, prepared, strategy, destination, resume=resume, progress=progress,
                            config_fingerprint=config_fingerprint).run()


def run_continuous_experiment(config, *, progress=None):
    """Preflight local inputs once and run independent continuous trajectories."""
    validate_continuous_optimization(config, require_dates=True)
    if config.get("continuous_participation_study", {}).get("enabled", False):
        from .continuous_participation import run_continuous_participation
        return run_continuous_participation(config, progress=progress)
    settings = config["continuous_optimization"]
    # Preflight local inputs once and run independent continuous trajectories when `progress`.
    if progress:
        progress(f"Continuous optimization: {settings['start_date']} through {settings['end_date']} delivery; offline preflight")
    prepared = prepare_continuous_inputs(config, progress=progress)
    steps = config.get("auction_steps", {})
    if steps.get("enabled") and steps.get("policy") != "point":
        from .auction_step_policy import fit_corrections, prepare_curves
        prepared["provenance"]["auction_price_calibration"] = prepare_curves(config, prepared)
        if steps.get("continuation"):
            prepared["correction_profile"] = fit_corrections(config)
        from .continuous_inputs import _fingerprint
        prepared["input_fingerprint"] = _fingerprint({
            "base": prepared["input_fingerprint"], "calibration": prepared["provenance"]["auction_price_calibration"],
            "corrections": prepared.get("correction_profile", {}),
            "curves": {str(day): {name: (law.steps_eur_per_mwh, law.probabilities, law.prices_eur_per_mwh)
                                  for name, law in daily["step_laws"].items()}
                       for day, daily in prepared["days_data"].items()}})
    # Enforce the input contract: Continuous comparisons require actual settlement; set settlement.enabled: true.
    if prepared["imbalance_prices_eur_per_mwh"] is None:
        raise ValueError("Continuous comparisons require actual settlement; set settlement.enabled: true")
    root = config_path(config, settings["output_root"]) / f"farm_{config['plant']['farm_id']}"
    run_id = str(settings.get("run_id") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    destination = root / run_id
    resume = bool(settings.get("resume", False))
    # Validate the run scope before touching its lock; clearing happens only
    # after obtaining that lock, so an active study cannot be overwritten.
    prepare_experiment_output(root, destination, overwrite=False, resume=True)
    import fcntl
    with (destination / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is already running continuous study {run_id}") from None
        prepare_experiment_output(root, destination,
            overwrite=config.get("experiment_outputs", {}).get("overwrite_existing", True),
            resume=resume, preserve=("run.lock",))
        identity = {"policy_version": CONTINUOUS_POLICY_VERSION,
            "config_fingerprint": _configuration_fingerprint(config), "input_fingerprint": prepared["input_fingerprint"]}
        if config.get("degradation", {}).get("model") in {"naumann_lfp", "linear_soh"}:
            identity["policy_version"] += ("-naumann-lfp-v1" if config["degradation"]["model"] == "naumann_lfp" else "-linear-soh-v1")
        manifest_path = destination / "json/manifest.json"
        # When `manifest_path.exists()`, set `previous` using `json.loads(manifest_path.read_text())`.
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text())
            if resume and previous.get("config_fingerprint") != identity["config_fingerprint"]:
                saved_config_path = destination / "json/study_config.json"
                if not saved_config_path.is_file():
                    raise ValueError("Cannot verify relocated continuous study without its original configuration")
                identity["config_fingerprint"] = _relocated_configuration_fingerprint(
                    config, json.loads(saved_config_path.read_text()), previous.get("config_fingerprint"))
            # Enforce the input contract: Cannot resume continuous study with different configuration, inputs or policy.
            if any(previous.get(key) != value for key, value in identity.items()):
                raise ValueError("Cannot resume continuous study with different configuration, inputs or policy")
        if not resume or not (destination / "json/study_config.json").exists():
            write_json(destination / "json/study_config.json", config)
        write_json(destination / "json/input_provenance.json", prepared["provenance"])
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
        manifest = {"status": "running", **identity, "run_id": run_id, "output_dir": str(destination),
            "delivery_days": list(prepared["days"]), "code_revision": revision,
            "completed_strategies": [], "initial_soc_percent": (config["state"]["initial_soc_percent"]
                if config["battery"]["capacity_mwh"] else None),
            "final_planned_soc_percent": (config["state"]["terminal_soc_percent"]
                if config["battery"]["capacity_mwh"] else None),
            "terminal_soc_min_percent": (config["state"].get("terminal_soc_min_percent")
                if config["battery"]["capacity_mwh"] else None),
            "terminal_target_policy": "study_end_only_with_daily_minimum_floor",
            "delivery_timezone": prepared["calendar"].timezone}
        _atomic_json(manifest_path, manifest)
        strategies = list(settings["planning_modes"])
        # Preflight local inputs once and run independent continuous trajectories when `settings.get('perfect_pv_reference', True)`.
        if settings.get("perfect_pv_reference", True):
            strategies.append("perfect_pv")
        summaries = {}
        try:
            # Preflight local inputs once and run independent continuous trajectories for each `strategy` in `strategies`.
            for strategy in strategies:
                # Preflight local inputs once and run independent continuous trajectories when `progress`.
                if progress:
                    progress(f"Continuous trajectory {strategy}: {len(prepared['days'])} delivery days")
                summaries[strategy] = replay_continuous_strategy(config, prepared, strategy,
                    destination / "strategies" / strategy, resume=resume, progress=progress,
                    config_fingerprint=identity["config_fingerprint"])
                manifest["completed_strategies"].append(strategy)
                _atomic_json(manifest_path, manifest)
            if settings.get("matched_pv_only", False):
                from .continuous_pv_only import pv_only_inputs, save_pv_only_comparison
                pv_config, pv_prepared = pv_only_inputs(config, prepared)
                pv_summaries = {}
                for strategy in strategies:
                    fingerprint = hashlib.sha256(f"{identity['config_fingerprint']}:{strategy}:pv_only".encode()).hexdigest()
                    pv_summaries[strategy] = replay_continuous_strategy(pv_config, pv_prepared, strategy,
                        destination / "pv_only" / strategy, resume=resume, progress=progress,
                        config_fingerprint=fingerprint)
                save_pv_only_comparison(destination, summaries, pv_summaries)
            from ..reporting.continuous_outputs import save_continuous_comparison
            comparison = save_continuous_comparison(config, destination, summaries)
            manifest.update(status="complete", comparison=comparison,
                strategy_summaries={key: {"output_dir": value["output_dir"], "total_gain_eur": value["total_gain_eur"]}
                    for key, value in summaries.items()})
            _atomic_json(manifest_path, manifest)
        except BaseException as error:
            status = (error.status if isinstance(error, BatteryEndOfLifeReached)
                else "interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
            manifest.update(status=status,
                error=str(error) or type(error).__name__)
            _atomic_json(manifest_path, manifest)
            raise
    return {"status": "complete", "run_id": run_id, "output_dir": str(destination),
        "delivery_days": len(prepared["days"]), "strategies": manifest["strategy_summaries"]}
