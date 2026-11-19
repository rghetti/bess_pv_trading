"""Saved accounting, diagnostics and plots for uninterrupted auction operation."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import date, datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .optimization_timing import optimization_timing_report, solve_timing, timing_statistics
from .plots import plot_boundary_series, plot_interval_series, plot_pv_series, pv_power_allocation
from .continuous_summary import write_continuous_markdown
from ..numerical_tolerances import continuous_tolerances


REALTIME_MAX_DAILY_PLOT_DAYS = 3


def realtime_daily_plot_limit(config):
    """Cap detailed realtime figures without truncating daily data or aggregate plots."""
    from ..optimization.mpc import MPC_POLICIES, CAUSAL_TRACKER

    is_realtime = ("realtime_mpc_comparison" in config or
        config.get("execution", {}).get("dispatch_policy") in MPC_POLICIES | {CAUSAL_TRACKER})
    if not is_realtime:
        return None
    requested = config.get("realtime_mpc_comparison", {}).get("representative_days", REALTIME_MAX_DAILY_PLOT_DAYS)
    return min(REALTIME_MAX_DAILY_PLOT_DAYS, int(requested))


def _json_value(value):
    """Serialize diagnostics without non-standard JSON NaN or leaked object reprs."""
    if is_dataclass(value):
        return _json_value(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(item) for item in value]
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path, document):
    """Keep this reporting module independent of the auction replay engine."""
    path.write_text(json.dumps(_json_value(document), indent=2, allow_nan=False) + "\n")


def _financial_dispatch(config, dispatch):
    """Validate a continuous execution ledger and calculate settled interval profit."""
    frame = pd.DataFrame(dispatch).copy()
    required = {"interval_id", "start", "end", "delivery_day", "energy_start_mwh",
        "energy_end_mwh", "pv_ac_mw", "charge_mw", "discharge_mw", "curtailment_mw",
        "grid_mw", "net_position_mwh", "imbalance_mwh", "imbalance_cashflow_eur",
        "degradation_eur", "import_fee_eur", "transaction_fee_eur", "auction_revenue_eur"}
    if frame.empty or not required.issubset(frame):
        raise ValueError(f"Continuous reporting requires execution rows and columns: {sorted(required - set(frame))}")
    frame["start"] = pd.to_datetime(frame.start, utc=True)
    frame["end"] = pd.to_datetime(frame.end, utc=True)
    frame = frame.sort_values("start").reset_index(drop=True)
    if frame.interval_id.duplicated().any() or (frame.end <= frame.start).any():
        raise ValueError("Continuous execution intervals must be unique with positive durations")
    if len(frame) > 1 and not np.array_equal(frame.end.iloc[:-1].to_numpy(), frame.start.iloc[1:].to_numpy()):
        raise ValueError("Continuous execution intervals must have no gaps or overlaps")
    timezone = config.get("market", {}).get("timezone", "Europe/Rome")
    frame["delivery_day"] = frame.delivery_day.astype(str)
    if not frame.start.dt.tz_convert(timezone).dt.strftime("%Y-%m-%d").eq(frame.delivery_day).all():
        raise ValueError("Continuous delivery dates must follow the configured local market timezone")
    required.update({"xbid_cashflow_eur", "xbid_fee_eur"} & set(frame))
    numeric = sorted(required - {"interval_id", "start", "end", "delivery_day"})
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[numeric].to_numpy(float)).all():
        raise ValueError("Continuous realized accounting requires finite execution and settlement values")
    tolerances = continuous_tolerances(config)
    if len(frame) > 1 and not tolerances.close(frame.energy_end_mwh.iloc[:-1],
            frame.energy_start_mwh.iloc[1:]).all():
        raise ValueError("Continuous battery state must carry across every interval and midnight")
    frame["duration_hours"] = (frame.end - frame.start).dt.total_seconds() / 3600
    if "imbalance_penalty_eur" not in frame:
        frame["imbalance_penalty_eur"] = 0.0
    if "illustrative_imbalance_penalty_eur" not in frame:
        frame["illustrative_imbalance_penalty_eur"] = 0.0
    if not np.isfinite(frame.imbalance_penalty_eur).all():
        raise ValueError("Continuous imbalance penalties must be finite")
    trading_cash = frame.auction_revenue_eur + frame.get("xbid_cashflow_eur", 0.0)
    frame["net_profit_eur"] = (trading_cash + frame.imbalance_cashflow_eur
        - frame.degradation_eur - frame.import_fee_eur - frame.transaction_fee_eur
        - frame.imbalance_penalty_eur)
    frame["cumulative_net_profit_eur"] = frame.net_profit_eur.cumsum()
    if "battery_soh_end" in frame:
        frame["noncash_degradation_cost_eur"] = frame.degradation_eur
        frame["realized_market_cashflow_eur"] = (trading_cash
            + frame.imbalance_cashflow_eur - frame.import_fee_eur - frame.transaction_fee_eur)
    return frame


def _save_battery_health(config, destination, frame):
    """Persist the actual daily capacity handoff and its separate wear valuation."""
    if "battery_soh_end" not in frame:
        return {}
    health_columns = [name for name in frame if name.startswith(("naumann_", "linear_"))
        or name.startswith("battery_soh_") or name.startswith("available_capacity_mwh_")]
    aging_mode = config.get("degradation", {}).get("model")
    parameters = "linear_soh" if aging_mode == "linear_soh" else "naumann"
    active_day_column = "linear_active_day_end" if aging_mode == "linear_soh" else "naumann_active_day_end"
    health_timezone = (config.get("degradation", {}).get(parameters) or {}).get("timezone",
        config.get("market", {}).get("timezone", "Europe/Rome"))
    component_columns = ("calendar_capacity_loss_fraction", "cycle_capacity_loss_fraction",
                         "calendar_degradation_eur", "cycle_degradation_eur")
    # A daily row records the last physical boundary, while financial wear sums
    # only that day's executed increments rather than repeated forecast costs.
    rows = []
    for day, selected in frame.groupby("delivery_day", sort=True):
        last = selected.iloc[-1]
        observed_through = pd.Timestamp(selected.end.iloc[-1])
        committed_at = pd.Timestamp(str(last[active_day_column]), tz=health_timezone).tz_convert("UTC")
        day_start = pd.Timestamp(day, tz=health_timezone).tz_convert("UTC")
        day_end = (pd.Timestamp(day) + pd.DateOffset(days=1)).tz_localize(health_timezone).tz_convert("UTC")
        row = {"delivery_day": day, "committed_at_utc": committed_at,
            "observed_through_utc": observed_through,
            "completed_calendar_day": (pd.Timestamp(selected.start.iloc[0]) == day_start
                                       and observed_through == day_end),
            **{name: selected.iloc[-1][name] for name in health_columns},
            "initial_soh": float(selected.battery_soh_start.iloc[0]),
            "final_soh": float(selected.battery_soh_end.iloc[-1]),
            "noncash_degradation_cost_eur": float(selected.degradation_eur.sum()),
            "realized_market_cashflow_eur": float(selected.realized_market_cashflow_eur.sum())}
        # Sum incremental loss and valuation, never cumulative health snapshots.
        row.update({name: float(selected[name].sum()) for name in component_columns if name in selected})
        rows.append(row)
    daily = pd.DataFrame(rows)
    daily.to_csv(destination / "csv/battery_health_daily.csv", index=False)
    summary = {"initial_soh": float(frame.battery_soh_start.iloc[0]),
        "final_soh": float(frame.battery_soh_end.iloc[-1]),
        "initial_available_capacity_mwh": float(frame.available_capacity_mwh_start.iloc[0]),
        "final_available_capacity_mwh": float(frame.available_capacity_mwh_end.iloc[-1]),
        "noncash_degradation_cost_eur": float(frame.degradation_eur.sum()),
        "realized_market_cashflow_eur": float(frame.realized_market_cashflow_eur.sum()),
        "soc_reporting_basis": "committed_available_capacity"}
    summary.update({name: float(frame[name].sum()) for name in component_columns if name in frame})
    _write_json(destination / "json/battery_health.json", summary)
    if config.get("experiment_outputs", {}).get("plots", True):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        timezone = config.get("market", {}).get("timezone", "Europe/Rome")
        starts = frame.start.dt.tz_convert(timezone)
        ends = frame.end.dt.tz_convert(timezone)
        folder = destination / "plots"
        folder.mkdir(exist_ok=True)
        figure, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 7), layout="constrained")
        plot_boundary_series(axes[0], starts, ends, 100 * frame.battery_soh_start,
            100 * frame.battery_soh_end, label="Committed physical SOH", drawstyle="steps-post")
        plot_boundary_series(axes[1], starts, ends, frame.available_capacity_mwh_start,
            frame.available_capacity_mwh_end, label="Available energy capacity", drawstyle="steps-post")
        axes[0].set_ylabel("SOH (%)")
        axes[1].set_ylabel("Capacity (MWh)")
        axes[1].set_xlabel(f"Delivery time ({timezone})")
        for axis in axes:
            axis.grid(alpha=0.2)
            axis.legend()
        figure.savefig(folder / "battery_health.png", dpi=140)
        plt.close(figure)
    return summary


def _daily_kpis(config, strategy, frame, solves, initial_expected):
    """Attribute market cash and physical costs to delivery dates, without resets."""
    capacity = float(config["battery"]["capacity_mwh"])
    minimum_soc = config.get("state", {}).get("terminal_soc_min_percent")
    rows = []
    for day, daily in frame.groupby("delivery_day", sort=True):
        duration = daily.duration_hours.to_numpy(float)
        solved = [row for row in solves if str(row.get("delivery_day")) == day]
        initial, final = float(daily.energy_start_mwh.iloc[0]), float(daily.energy_end_mwh.iloc[-1])
        profit = float(daily.net_profit_eur.sum())
        row = {"strategy": strategy, "delivery_day": day, "study_date": day,
            "interval_count": len(daily), "delivery_hours": float(duration.sum()),
            "initial_energy_mwh": initial, "final_energy_mwh": final,
            "initial_soc_percent": initial / capacity * 100 if capacity else None,
            "final_soc_percent": final / capacity * 100 if capacity else None,
            "terminal_soc_min_percent": minimum_soc if capacity else None,
            "terminal_soc_minimum_shortfall_percent": (None if minimum_soc is None or not capacity else
                max(0.0, float(minimum_soc) - final / capacity * 100)),
            "inventory_change_mwh": final - initial,
            "net_profit_eur": profit, "total_gain_eur": profit,
            "auction_solves": len(solved),
            "fallback_count": sum(bool(item.get("fallback_applied")) for item in solved),
            "validation_warning_count": sum(len(item.get("validation", {}).get("warnings", ())) for item in solved),
            "initial_expected_profit_eur": initial_expected.get(day),
            "realized_minus_expected_profit_eur": (None if initial_expected.get(day) is None
                else profit - float(initial_expected[day]))}
        row.update({column: float(daily[column].sum()) for column in (
            "auction_revenue_eur", "imbalance_cashflow_eur", "degradation_eur",
            "import_fee_eur", "transaction_fee_eur", "imbalance_penalty_eur",
            "illustrative_imbalance_penalty_eur")})
        # Expose executed component losses alongside the model-independent wear total.
        for column in ("xbid_cashflow_eur", "xbid_fee_eur", "calendar_capacity_loss_fraction", "cycle_capacity_loss_fraction",
                       "calendar_degradation_eur", "cycle_degradation_eur"):
            if column in daily:
                row[column] = float(daily[column].sum())
        if "daily_cycle_ac_throughput_mwh" in daily:
            # The execution column is cumulative within the day, so use its last value.
            ac_throughput = float(daily.daily_cycle_ac_throughput_mwh.iloc[-1])
            daily_capacity = float(daily.daily_cycle_capacity_mwh.iloc[-1])
            row["daily_cycle_efc"] = ac_throughput / (2 * daily_capacity)
            row["daily_cycle_capacity_mwh"] = daily_capacity
            row["daily_cycle_limit_efc"] = float(daily.daily_cycle_limit_efc.iloc[-1])
            row["daily_cycle_protection_adjustment_mwh"] = float(
                (daily.daily_cycle_protection_adjustment_mw * duration).sum())
        # Aging-aware SOC uses that boundary's committed available capacity;
        # retain the nominal percentages explicitly for comparison with legacy runs.
        if "available_capacity_mwh_start" in daily:
            initial_capacity = float(daily.available_capacity_mwh_start.iloc[0])
            final_capacity = float(daily.available_capacity_mwh_end.iloc[-1])
            state_settings = config.get("state", {})
            floor_basis = state_settings.get("terminal_soc_basis",
                state_settings.get("initial_soc_basis", "available_capacity"))
            if "terminal_minimum_mwh" in state_settings:
                required_floor = state_settings["terminal_minimum_mwh"]
                floor_basis = "absolute_mwh"
            else:
                floor_capacity = final_capacity if floor_basis == "available_capacity" else capacity
                required_floor = None if minimum_soc is None else floor_capacity * float(minimum_soc) / 100
            row.update(initial_nominal_soc_percent=row["initial_soc_percent"],
                final_nominal_soc_percent=row["final_soc_percent"],
                initial_soc_percent=100 * initial / initial_capacity,
                final_soc_percent=100 * final / final_capacity,
                initial_available_capacity_mwh=initial_capacity,
                final_available_capacity_mwh=final_capacity,
                initial_soh=float(daily.battery_soh_start.iloc[0]),
                final_soh=float(daily.battery_soh_end.iloc[-1]),
                terminal_soc_min_percent=minimum_soc if floor_basis != "absolute_mwh" else None,
                terminal_minimum_required_energy_mwh=required_floor,
                terminal_soc_min_basis=floor_basis,
                terminal_soc_minimum_shortfall_percent=(None if required_floor is None else
                    100 * max(0.0, float(required_floor) - final) / final_capacity),
                terminal_soc_minimum_shortfall_basis="committed_available_capacity",
                soc_reporting_basis="committed_available_capacity")
        row.update({f"{name}_mwh": float(np.dot(daily[f"{name}_mw"], duration))
            for name in ("charge", "discharge", "curtailment")})
        row["throughput_mwh"] = row["charge_mwh"] + row["discharge_mwh"]
        row["degradation_cost_eur"] = row["degradation_eur"]
        row["pv_realized_energy_mwh"] = float(np.dot(daily.pv_ac_mw, duration))
        row["curtailment_percent"] = (row["curtailment_mwh"] / row["pv_realized_energy_mwh"] * 100
            if row["pv_realized_energy_mwh"] else 0.0)
        row["grid_export_mwh"] = float(np.dot(daily.grid_mw.clip(lower=0), duration))
        row["grid_import_mwh"] = float(np.dot(-daily.grid_mw.clip(upper=0), duration))
        row["net_position_mwh"] = float(daily.net_position_mwh.sum())
        row["signed_imbalance_mwh"] = float(daily.imbalance_mwh.sum())
        row["absolute_imbalance_mwh"] = float(daily.imbalance_mwh.abs().sum())
        row["positive_imbalance_mwh"] = float(daily.imbalance_mwh.clip(lower=0).sum())
        row["negative_imbalance_mwh"] = float(-daily.imbalance_mwh.clip(upper=0).sum())
        if "pv_ac_forecast_mw" in daily and np.isfinite(daily.pv_ac_forecast_mw).all():
            error = daily.pv_ac_mw - daily.pv_ac_forecast_mw
            row.update(pv_forecast_energy_mwh=float(np.dot(daily.pv_ac_forecast_mw, duration)),
                pv_forecast_mae_mw=float(error.abs().mean()),
                pv_forecast_rmse_mw=float(np.sqrt(np.mean(error ** 2))))
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_strategy(config, destination, strategy, frame, plans, *, daily_plots=True):
    """Plot uninterrupted delivery and each daily PV/dispatch view through final midnight."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    timezone = config.get("market", {}).get("timezone", "Europe/Rome")
    starts, ends = frame.start.dt.tz_convert(timezone), frame.end.dt.tz_convert(timezone)
    capacity = float(config["battery"]["capacity_mwh"])
    specs = (
        ("continuous_soc.png", "Battery SOC (%)", "SOC evolution", "soc"),
        ("continuous_dispatch.png", "Power (MW AC)", "Continuous delivery", "dispatch"),
        ("cumulative_profit.png", "Cumulative profit (EUR)", "Settled operating profit", "profit"))
    for filename, ylabel, title, kind in specs:
        if kind == "soc" and capacity == 0:
            continue
        fig, axis = plt.subplots(figsize=(13, 4), layout="constrained")
        if kind == "soc":
            initial_capacity = frame.get("available_capacity_mwh_start", capacity)
            final_capacity = frame.get("available_capacity_mwh_end", capacity)
            plot_boundary_series(axis, starts, ends, frame.energy_start_mwh / initial_capacity * 100,
                frame.energy_end_mwh / final_capacity * 100, label="Realized SOC")
            for key in ("soc_min_percent", "soc_max_percent"):
                if key in config["battery"]:
                    axis.axhline(config["battery"][key], color="gray", linestyle=":", linewidth=0.7)
        elif kind == "dispatch":
            plot_interval_series(axis, starts, ends, frame.discharge_mw - frame.charge_mw,
                label="Battery (+ discharge)", linewidth=0.9)
            plot_interval_series(axis, starts, ends, frame.grid_mw, label="Realized grid", alpha=0.7)
            plot_interval_series(axis, starts, ends, frame.net_position_mwh / frame.duration_hours,
                label="Committed grid", linestyle="--", linewidth=0.7)
        else:
            plot_boundary_series(axis, starts, ends,
                frame.cumulative_net_profit_eur - frame.net_profit_eur,
                frame.cumulative_net_profit_eur, label="Realized profit")
        axis.set(title=f"{strategy}: {title}", ylabel=ylabel, xlabel=f"Delivery time ({timezone})")
        axis.set_xlim(starts.iloc[0], ends.iloc[-1])
        axis.grid(alpha=0.2)
        axis.legend()
        fig.savefig(destination / filename, dpi=140)
        plt.close(fig)
    # Participation studies have many trajectories; avoid one figure per day
    # unless the study explicitly requests those detailed views.
    if not daily_plots:
        return
    daily_destination = destination / "daily"
    daily_destination.mkdir(exist_ok=True)
    limit = realtime_daily_plot_limit(config)
    groups = list(frame.groupby("delivery_day", sort=True))
    if limit is not None:
        groups = groups[:limit]
        selected_days = {str(day) for day, _ in groups}
        # Remove obsolete generated daily figures when reporting an existing run.
        for previous in daily_destination.glob("*.png"):
            try:
                date.fromisoformat(previous.stem)
            except ValueError:
                continue
            if previous.stem not in selected_days:
                previous.unlink()
    for day, daily in groups:
        starts, ends = daily.start.dt.tz_convert(timezone), daily.end.dt.tz_convert(timezone)
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 7), layout="constrained")
        if not plans.empty and "delivery_day" in plans:
            for auction, selected in plans.loc[plans.delivery_day.astype(str).eq(day)].groupby("auction", sort=False):
                if {"interval_start_utc", "interval_end_utc", "pv_ac_forecast_mw"}.issubset(selected):
                    selected = selected.sort_values("interval_start_utc")
                    plot_pv_series(axes[0], pd.to_datetime(selected.interval_start_utc, utc=True).dt.tz_convert(timezone),
                        pd.to_datetime(selected.interval_end_utc, utc=True).dt.tz_convert(timezone),
                        selected.pv_ac_forecast_mw, linestyle="--", alpha=0.7, label=f"{auction} PV forecast")
        elif "pv_ac_forecast_mw" in daily:
            plot_pv_series(axes[0], starts, ends, daily.pv_ac_forecast_mw,
                linestyle="--", label="Active PV forecast")
        plot_pv_series(axes[0], starts, ends, daily.pv_ac_mw, color="black", label="Realized PV")
        plot_interval_series(axes[1], starts, ends, daily.discharge_mw - daily.charge_mw,
            color="C2", label="Realized battery (+ discharge)")
        if {"requested_charge_mw", "requested_discharge_mw"}.issubset(daily):
            plot_interval_series(axes[1], starts, ends, daily.requested_discharge_mw - daily.requested_charge_mw,
                linestyle="--", color="C1", label="Scheduled battery (active plan)")
        # Use the physical battery scale so floating-point roundoff around zero
        # cannot become an apparently substantial trajectory on an autoscaled axis.
        power = float(config["battery"]["max_power_mw"])
        if power > 0:
            axes[1].set_ylim(-power, power)
        for axis in axes:
            axis.set_ylabel("Power (MW AC)")
            axis.grid(alpha=0.2)
            axis.legend(ncol=2)
        axes[-1].set_xlabel(f"Delivery time ({timezone})")
        axes[-1].set_xlim(starts.iloc[0], ends.iloc[-1])
        fig.suptitle(f"{strategy}: {day}")
        fig.savefig(daily_destination / f"{day}.png", dpi=140)
        plt.close(fig)


def _projection_plot_rows(config, projections, boundary_kind):
    """Keep midnight and IDA3 noon predictions on distinct delivery boundaries."""
    frame = pd.DataFrame(projections).copy()
    required = {"planning_start_utc", "auction", "predicted_initial_energy_mwh",
        "actual_initial_energy_mwh"}
    if frame.empty or not required.issubset(frame):
        return pd.DataFrame()
    frame["boundary"] = pd.to_datetime(frame.planning_start_utc, utc=True)
    local = frame.boundary.dt.tz_convert(config.get("market", {}).get("timezone", "Europe/Rome"))
    if "boundary_kind" not in frame:
        frame["boundary_kind"] = np.where((local.dt.hour == 0) & (local.dt.minute == 0),
            "delivery_midnight", "other")
    selected = frame.loc[frame.boundary_kind.eq(boundary_kind)].copy()
    values = ["predicted_initial_energy_mwh", "actual_initial_energy_mwh"]
    if selected.empty:
        return selected
    selected[values] = selected[values].apply(pd.to_numeric, errors="coerce")
    selected = selected.loc[np.isfinite(selected[values].to_numpy(float)).all(axis=1)].copy()
    selected["prediction_error_mwh"] = (selected.actual_initial_energy_mwh
        - selected.predicted_initial_energy_mwh)
    return selected


def _plot_projection_errors(config, destination, projections, *, filename_suffix="", strategy_label=None):
    """Plot actual-minus-predicted SOC independently for midnight and noon."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    timezone = config.get("market", {}).get("timezone", "Europe/Rome")
    if float(config["battery"]["capacity_mwh"]) == 0:
        return []
    scale = 100 / float(config["battery"]["capacity_mwh"])
    generated = []
    for kind, filename, label in (
            ("delivery_midnight", "midnight_soc_prediction_errors.png", "Delivery midnight"),
            ("ida3_noon", "ida3_noon_soc_prediction_errors.png", "IDA3 noon")):
        frame = _projection_plot_rows(config, projections, kind)
        if frame.empty:
            continue
        if "strategy" not in frame:
            frame["strategy"] = ""
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(13, 8), layout="constrained")
        for (strategy, auction), selected in frame.groupby(["strategy", "auction"], sort=False):
            selected = selected.sort_values("boundary")
            times = selected.boundary.dt.tz_convert(timezone)
            name = f"{strategy}: {auction}" if strategy else str(auction)
            axes[0].plot(times, selected.predicted_initial_energy_mwh * scale,
                marker=".", linestyle="--", linewidth=0.9, label=f"{name} prediction")
            axes[1].plot(times, selected.prediction_error_mwh,
                marker=".", linewidth=0.9, label=name)
        for strategy, selected in frame.groupby("strategy", sort=False):
            actual = selected.sort_values("boundary").drop_duplicates("boundary")
            axes[0].plot(actual.boundary.dt.tz_convert(timezone), actual.actual_initial_energy_mwh * scale,
                linewidth=1.6, label=f"{strategy}: realized" if strategy else "Realized SOC")
        axes[1].axhline(0, color="black", linewidth=0.6)
        for axis in axes:
            axis.grid(alpha=0.2)
            axis.legend(ncol=3, fontsize="small")
        axes[0].set_ylabel("Boundary SOC (%)")
        axes[1].set(ylabel="Realized minus predicted energy (MWh)",
            xlabel=f"{label} boundary ({timezone})")
        prefix = f"{strategy_label}: " if strategy_label else ""
        fig.suptitle(f"{prefix}{label}: forecast-based SOC predictions and realized state")
        path = destination / f"{Path(filename).stem}{filename_suffix}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        generated.append(path)
    return generated


def save_continuous_projection_plots(config, destination, summaries):
    """Refresh only separate strategy boundary plots from saved projection data."""
    destination = Path(destination) / "plots"
    destination.mkdir(parents=True, exist_ok=True)
    summaries = ([{"strategy": key, **summary} for key, summary in summaries.items()]
        if isinstance(summaries, dict) else list(summaries))
    strategies = [summary["strategy"] for summary in summaries]
    if not strategies or len(set(strategies)) != len(strategies):
        raise ValueError("Projection plots require a nonempty unique set of solved strategies")
    generated = []
    for summary in summaries:
        strategy = summary["strategy"]
        if strategy not in {"integrated", "current_auction_only", "perfect_pv"}:
            raise ValueError(f"Unsupported continuous projection strategy {strategy}")
        path = Path(summary["output_dir"]) / "json/state_projections.json"
        projections = json.loads(path.read_text())
        generated.extend(_plot_projection_errors(config, destination, projections,
            filename_suffix=f"_{strategy}", strategy_label=strategy))
    # Keep old figures until every replacement has rendered successfully.
    for name in ("midnight_soc_prediction_errors", "ida3_noon_soc_prediction_errors"):
        previous = destination / f"{name}.png"
        if previous.is_file() and any(path.stem.startswith(f"{name}_") for path in generated):
            previous.unlink()
    return [str(path) for path in generated]


def save_continuous_strategy_outputs(config, destination, strategy, dispatch, plans,
        ledger, solves, projections, summary_extra=None):
    """Save one uninterrupted strategy and return its additive delivery-day KPIs."""
    destination = Path(destination)
    for kind in ("csv", "json"):
        (destination / kind).mkdir(parents=True, exist_ok=True)
    frame = _financial_dispatch(config, dispatch)
    plans = pd.DataFrame(plans).copy()
    if plans.empty and not len(plans.columns):
        plans = pd.DataFrame(columns=["auction", "delivery_day", "interval_id",
            "optimizer_cutoff_utc", "interval_start_utc", "interval_end_utc",
            "pv_ac_forecast_mw", "pv_forecast_vintage_utc", "pv_forecast_available_at_utc",
            "charge_mw", "discharge_mw", "curtailment_mw", "soc_start_mwh", "soc_end_mwh"])
    solves, ledger, projections = list(solves), list(ledger), list(projections)
    extra = dict(summary_extra or {})
    supplied_attempts = "optimization_attempts" in extra
    attempts = list(extra.pop("optimization_attempts", solves))
    initial_expected = extra.pop("initial_expected_profit_by_day", {})
    tolerances = continuous_tolerances(config)
    if ledger:
        # Auction and XBID receipts have separate delivery ledgers. The fee total spans both.
        cash_groups = [("auction_revenue_eur", "cashflow_eur", [r for r in ledger if r.get("auction") != "XBID"]),
                       ("transaction_fee_eur", "transaction_fee_eur", ledger)]
        if "xbid_cashflow_eur" in frame:
            fills = [row for row in ledger if row.get("auction") == "XBID"]
            cash_groups.append(("xbid_cashflow_eur", "cashflow_eur", fills))
        for interval_column, ledger_column, selected in cash_groups:
            booked = {}
            for row in selected:
                day = str(row["delivery_day"])
                booked[day] = booked.get(day, 0.0) + float(row.get(ledger_column, 0.0))
            if not tolerances.close(frame[interval_column].sum(), sum(booked.values()), monetary=True):
                raise ValueError(f"Continuous {interval_column} does not reconcile with submitted trade ledger")
            for day, executed in frame.groupby("delivery_day", sort=False):
                if not tolerances.close(executed[interval_column].sum(), booked.get(day, 0.0), monetary=True):
                    raise ValueError(f"Continuous {interval_column} does not reconcile by delivery day {day}")
    daily = _daily_kpis(config, strategy, frame, solves, initial_expected)
    category = "perfect_pv_reference" if strategy == "perfect_pv" else "replay"
    timing_rows = [solve_timing(row, category=category, strategy=strategy,
        auction=row.get("current_auction"), delivery_day=row.get("delivery_day"),
        cutoff_utc=row.get("cutoff_utc", row.get("cutoff")), status=row.get("status"),
        fallback_applied=bool(row.get("fallback_applied")),
        rolled_back_for_resume=bool(row.get("rolled_back_for_resume"))) for row in attempts]
    timing = optimization_timing_report(timing_rows)
    timing["by_delivery_day"] = {day: optimization_timing_report([
        row for row in timing_rows if str(row.get("delivery_day")) == day])
        for day in daily.delivery_day}
    timing["daily_total_runtime_seconds"] = timing_statistics(
        report["gurobi_runtime_seconds"]["total"] if report["missing_runtime_count"] == 0 else None
        for report in timing["by_delivery_day"].values())
    components = {key: float(daily[key].sum()) for key in (
        "auction_revenue_eur", "imbalance_cashflow_eur", "degradation_eur", "import_fee_eur",
        "transaction_fee_eur", "imbalance_penalty_eur", "illustrative_imbalance_penalty_eur")}
    components.update({key: float(daily[key].sum()) for key in ("xbid_cashflow_eur", "xbid_fee_eur") if key in daily})
    profits = daily.net_profit_eur.to_numpy(float)
    summary = {**extra, "strategy": strategy, "output_dir": str(destination),
        "delivery_days": len(daily), "interval_count": len(frame),
        "first_delivery_day": daily.delivery_day.iloc[0], "last_delivery_day": daily.delivery_day.iloc[-1],
        "components": components, "total_gain_eur": float(profits.sum()),
        "net_profit_eur": float(profits.sum()), "realized_operating_profit_eur": float(profits.sum()),
        "mean_daily_profit_eur": float(profits.mean()), "std_daily_profit_eur": float(profits.std(ddof=0)),
        "min_daily_profit_eur": float(profits.min()), "max_daily_profit_eur": float(profits.max()),
        "initial_energy_mwh": float(daily.initial_energy_mwh.iloc[0]),
        "final_energy_mwh": float(daily.final_energy_mwh.iloc[-1]),
        "initial_soc_percent": float(daily.initial_soc_percent.iloc[0]) if config["battery"]["capacity_mwh"] else None,
        "final_soc_percent": float(daily.final_soc_percent.iloc[-1]) if config["battery"]["capacity_mwh"] else None,
        "auction_solves": len(solves), "fallback_count": int(daily.fallback_count.sum()),
        "optimization_timing": timing, "daily_kpis": daily.to_dict("records"),
        "profit_attribution": "Delivery day; trade ledger preserves submission/publication timestamps and transaction-month fees",
        "std_ddof": 0}
    summary.update({key: float(daily[key].sum()) for key in (
        "charge_mwh", "discharge_mwh", "throughput_mwh", "curtailment_mwh",
        "absolute_imbalance_mwh", "signed_imbalance_mwh", "pv_realized_energy_mwh",
        "grid_import_mwh", "grid_export_mwh")})
    health = _save_battery_health(config, destination, frame)
    if health:
        summary["battery_health_summary"] = health
    frame.to_csv(destination / "csv/realized_dispatch.csv", index=False)
    daily.to_csv(destination / "csv/daily_kpis.csv", index=False)
    plans.to_csv(destination / "csv/expected_dispatch_plans.csv", index=False)
    pd.DataFrame(ledger, columns=None if ledger else ["trade_id", "auction", "delivery_day",
        "interval_id", "submission_time", "publication_time", "quantity_mwh",
        "price_eur_per_mwh", "cashflow_eur", "transaction_fee_eur"]).to_csv(
            destination / "csv/accepted_trades.csv", index=False)
    pd.DataFrame(projections, columns=None if projections else ["delivery_day", "auction",
        "cutoff_utc", "planning_start_utc", "predicted_initial_energy_mwh",
        "actual_initial_energy_mwh", "prediction_error_mwh"]).to_csv(
            destination / "csv/state_projections.csv", index=False)
    pv_power_allocation(frame, tolerances=tolerances).to_csv(destination / "csv/pv_power_allocation.csv", index=False)
    _write_json(destination / "json/kpis.json", summary)
    _write_json(destination / "json/optimization_timing.json", timing)
    _write_json(destination / "json/solves.json", solves)
    if supplied_attempts:
        _write_json(destination / "json/optimization_attempts.json", attempts)
    _write_json(destination / "json/state_projections.json", projections)
    _write_json(destination / "json/accepted_trades.json", ledger)
    if config.get("experiment_outputs", {}).get("plots", True):
        (destination / "plots").mkdir(exist_ok=True)
        participation = config.get("continuous_participation_study", {})
        daily_plots = (participation.get("daily_strategy_plots", False)
                       if participation.get("enabled", False) else True)
        _plot_strategy(config, destination / "plots", strategy, frame, plans, daily_plots=daily_plots)
        _plot_projection_errors(config, destination / "plots", projections)
    return summary


def save_daily_imbalance_comparison(config, destination, daily):
    """Plot daily surplus and shortfall energy for each trading strategy."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    daily = pd.DataFrame(daily)
    strategies = [(key, label) for key, label in (
        ("integrated", "Integrated"), ("current_auction_only", "Current auction only"))
        if key in set(daily.strategy)]
    if not strategies:
        return None
    destination = Path(destination) / "plots"
    destination.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(strategies), 1, sharex=True, sharey=True,
        figsize=(13, 4 * len(strategies)), layout="constrained", squeeze=False)
    for axis, (strategy, label) in zip(axes[:, 0], strategies):
        selected = daily.loc[daily.strategy.eq(strategy)].sort_values("delivery_day")
        days = pd.to_datetime(selected.delivery_day)
        axis.bar(days, selected.positive_imbalance_mwh, width=0.75,
            color="teal", label="Surplus delivered")
        axis.bar(days, -selected.negative_imbalance_mwh, width=0.75,
            color="indianred", label="Delivery shortfall")
        axis.axhline(0, color="gray", linewidth=0.7)
        axis.set(ylabel="Daily imbalance (MWh)", axisbelow=True)
        axis.set_title(label, loc="left")
        axis.grid(axis="y", alpha=0.2)
        axis.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1.01), frameon=False)
    locator = mdates.AutoDateLocator(minticks=5, maxticks=12)
    axes[-1, 0].xaxis.set_major_locator(locator)
    axes[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[-1, 0].set_xlabel(f"Delivery date ({config.get('market', {}).get('timezone', 'Europe/Rome')})")
    fig.suptitle("Daily realized imbalances\nSurplus and shortfall summed separately over quarter-hour deliveries")
    path = destination / "daily_imbalances_by_strategy.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def save_continuous_comparison(config, destination, summaries):
    """Compare matched continuous trajectories and preserve each strategy's timing."""
    destination = Path(destination)
    for kind in ("csv", "json"):
        (destination / kind).mkdir(parents=True, exist_ok=True)
    summaries = list(summaries.values()) if isinstance(summaries, dict) else list(summaries)
    by_strategy = {item["strategy"]: item for item in summaries}
    main_strategies = [key for key in by_strategy if key != "perfect_pv"]
    if len(by_strategy) != len(summaries) or not main_strategies:
        raise ValueError("Continuous comparison requires unique strategies and a trading strategy")
    fingerprints = [summary.get("input_fingerprint") for summary in summaries]
    supplied_fingerprints = [value for value in fingerprints if value is not None]
    if supplied_fingerprints and (len(supplied_fingerprints) != len(fingerprints)
            or any(value != supplied_fingerprints[0] for value in supplied_fingerprints)):
        raise ValueError("Continuous strategies require identical complete input fingerprints")
    common_fingerprint = supplied_fingerprints[0] if supplied_fingerprints else None
    reference_strategy = "integrated" if "integrated" in by_strategy else main_strategies[0]
    reference = pd.DataFrame(by_strategy[reference_strategy]["daily_kpis"]).set_index("delivery_day")
    comparisons, daily_rows, paired, timings = [], [], [], []
    common_grid = None
    for strategy, summary in by_strategy.items():
        daily = pd.DataFrame(summary["daily_kpis"])
        if daily.delivery_day.duplicated().any() or set(daily.delivery_day) != set(reference.index):
            raise ValueError("Continuous comparisons require identical delivery dates")
        if not np.isfinite(daily.net_profit_eur).all():
            raise ValueError("Continuous comparisons require finite settled profits")
        execution = pd.read_csv(Path(summary["output_dir"]) / "csv/realized_dispatch.csv")
        columns = ["interval_id", "start", "end", "pv_ac_mw"]
        if common_grid is None:
            common_grid = execution[columns].copy()
        elif (not common_grid[["interval_id", "start", "end"]].equals(execution[["interval_id", "start", "end"]])
              or not continuous_tolerances(config).close(common_grid.pv_ac_mw, execution.pv_ac_mw).all()):
            raise ValueError("Continuous strategies must use the same delivery grid and realized PV within tolerance")
        daily["strategy"] = strategy
        daily["reference_strategy"] = reference_strategy
        daily["reference_profit_eur"] = daily.delivery_day.map(reference.net_profit_eur)
        daily["profit_minus_reference_eur"] = daily.net_profit_eur - daily.reference_profit_eur
        paired_columns = ["strategy", "delivery_day", "net_profit_eur", "reference_strategy",
            "reference_profit_eur", "profit_minus_reference_eur"]
        if reference_strategy == "integrated":
            daily["integrated_profit_eur"] = daily.reference_profit_eur
            daily["profit_minus_integrated_eur"] = daily.profit_minus_reference_eur
            paired_columns += ["integrated_profit_eur", "profit_minus_integrated_eur"]
        daily_rows.extend(daily.to_dict("records"))
        paired.extend(daily[paired_columns].to_dict("records"))
        differences = daily.profit_minus_reference_eur.to_numpy(float)
        comparison_row = {key: summary[key] for key in (
            "strategy", "delivery_days", "total_gain_eur", "mean_daily_profit_eur", "std_daily_profit_eur",
            "min_daily_profit_eur", "max_daily_profit_eur", "initial_soc_percent", "final_soc_percent",
            "final_energy_mwh", "auction_solves", "fallback_count")}
        comparison_row.update(reference_strategy=reference_strategy,
            profit_minus_reference_eur=float(differences.sum()),
            mean_daily_profit_minus_reference_eur=float(differences.mean()),
            std_daily_profit_minus_reference_eur=float(differences.std(ddof=0)))
        if reference_strategy == "integrated":
            comparison_row.update(profit_minus_integrated_eur=float(differences.sum()),
                mean_daily_profit_minus_integrated_eur=float(differences.mean()),
                std_daily_profit_minus_integrated_eur=float(differences.std(ddof=0)))
        comparisons.append(comparison_row)
        timings.extend(summary["optimization_timing"]["solves"])
    daily = pd.DataFrame(daily_rows)
    comparison = pd.DataFrame(comparisons)
    daily.to_csv(destination / "csv/daily_strategy_comparison.csv", index=False)
    comparison.to_csv(destination / "csv/strategy_comparison.csv", index=False)
    pd.DataFrame(paired).to_csv(destination / "csv/daily_profit_differences.csv", index=False)
    timing = optimization_timing_report(timings)
    timing["by_strategy"] = {key: value["optimization_timing"] for key, value in by_strategy.items()}
    report = {"reference_strategy": reference_strategy, "delivery_days": len(reference),
        "comparison_basis": "Continuous realized operating profit under the same daily planning horizon; no daily SOC reset or terminal inventory salvage",
        "common_delivery_grid_and_realized_pv_verified": True,
        "common_input_fingerprint": common_fingerprint,
        "common_prices_weather_settlement_and_assets_verified": common_fingerprint is not None,
        "strategies": comparisons, "daily": daily.to_dict("records"), "std_ddof": 0}
    if "perfect_pv" in by_strategy:
        report["same_horizon_perfect_pv_profit_eur"] = by_strategy["perfect_pv"]["total_gain_eur"]
    _write_json(destination / "json/comparison.json", report)
    _write_json(destination / "json/optimization_timing.json", timing)
    if config.get("experiment_outputs", {}).get("plots", True):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        (destination / "plots").mkdir(exist_ok=True)
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 7), layout="constrained")
        for strategy, selected in daily.groupby("strategy", sort=False):
            selected = selected.sort_values("delivery_day")
            days = pd.to_datetime(selected.delivery_day)
            axes[0].plot(days, selected.net_profit_eur.cumsum(), marker=".", label=strategy)
            axes[1].plot(days, selected.net_profit_eur, marker=".", label=strategy)
        for axis in axes:
            axis.grid(alpha=0.2)
            axis.legend()
        axes[0].set_ylabel("Cumulative profit (EUR)")
        axes[1].set(ylabel="Daily profit (EUR)", xlabel="Delivery date")
        fig.suptitle("Continuous optimization: strategy comparison")
        fig.savefig(destination / "plots/continuous_comparison.png", dpi=140)
        plt.close(fig)
        save_continuous_projection_plots(config, destination, by_strategy)
        save_daily_imbalance_comparison(config, destination, daily)
    settings = config.get("continuous_optimization", {})
    ensemble = settings.get("pv_ensemble", {})
    members = ensemble.get("member_count")
    if ensemble.get("enabled"):
        forecast_label = f"{int(members) + 1} PV scenarios" if members is not None else "PV scenarios"
    else:
        forecast_label = "deterministic PV"
    perfect_label = ("Perfect PV reference (reoptimized at each auction)"
        if settings.get("perfect_pv_reoptimize_at_each_auction", False)
        else "Perfect PV reference (first auction only)")
    write_continuous_markdown(destination / "summary.md", daily, farm_id=config["plant"]["farm_id"],
        labels={"integrated": f"Integrated ({forecast_label})",
                "current_auction_only": f"Current auction only ({forecast_label})",
                "perfect_pv": perfect_label},
        solves_by_strategy={key: value["optimization_timing"]["solves"]
                            for key, value in by_strategy.items()})
    return report
