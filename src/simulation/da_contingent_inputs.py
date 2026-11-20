"""Cutoff-specific price and PV scenarios for the price-contingent pilot."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
import hashlib
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar



@dataclass(frozen=True)
class DAPriceCalibration:
    """Exponential correlation rate per elapsed hour and its training provenance."""

    beta: float
    provenance: dict


@dataclass(frozen=True)
class DAPriceLaw:
    """Common weighted price paths and market-valid thresholds for one DA solve."""

    probabilities: np.ndarray
    prices_eur_per_mwh: np.ndarray
    steps_eur_per_mwh: tuple[tuple[float, ...], ...]
    provenance: dict


def fit_da_price_calibration(frame, first_cutoff, *, start="2025-10-01", end="2025-12-31",
                             variant="auctions+gas+xbid", result_clock="13:30", timezone="Europe/Rome",
                             auction="DA"):
    """Estimate exponential correlation from the auction's prior own-cutoff forecast errors."""
    first_cutoff = pd.Timestamp(first_cutoff)
    calibration_start, calibration_end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    if first_cutoff.tzinfo is None or pd.isna(first_cutoff) or calibration_start > calibration_end:
        raise ValueError(f"{auction} calibration requires ordered dates and an aware first decision")
    clock = time.fromisoformat(result_clock)
    latest_release = pd.Timestamp(datetime.combine(calibration_end - timedelta(days=int(auction != "IDA3")), clock), tz=timezone)
    if latest_release >= first_cutoff:
        raise ValueError(f"{auction} calibration label publication must precede the first {auction} decision")

    # Select the frozen own-cutoff model and fit only on the declared pre-pilot window.
    days = pd.to_datetime(frame["delivery_day"], errors="raise").dt.date
    selected = frame.loc[days.between(calibration_start, calibration_end)
        & frame["gate"].eq(auction) & frame["auction"].eq(auction) & frame["variant"].eq(variant)].copy()
    selected["delivery_day"] = days.loc[selected.index]
    residuals, included, omitted = [], [], []
    for day, rows in selected.groupby("delivery_day", sort=True):
        local_start = pd.Timestamp(day, tz=timezone)
        local_end = pd.Timestamp(day + timedelta(days=1), tz=timezone)
        expected = pd.date_range(local_start, local_end, freq="15min", inclusive="left").tz_convert("UTC")
        # Exclude transition days before comparing products in local clock order.
        if len(expected) != 96:
            omitted.append({"day": day.isoformat(), "reason": "DST day"})
            continue
        if auction == "IDA3":
            expected = expected[expected.tz_convert(timezone).hour >= 12]
        if len(rows) != len(expected):
            omitted.append({"day": day.isoformat(), "reason": "incomplete matched curve"})
            continue
        rows = rows.sort_values("product_start")
        actual_starts = pd.DatetimeIndex(rows["product_start"])
        if actual_starts.tz is None or not actual_starts.tz_convert("UTC").equals(expected):
            raise ValueError(f"{auction} calibration has misaligned or duplicate products for {day}")
        errors = np.asarray(rows["actual"], dtype=float) - np.asarray(rows["prediction"], dtype=float)
        if not np.isfinite(errors).all():
            raise ValueError(f"{auction} calibration has non-finite matched errors for {day}")
        residuals.append(errors)
        included.append(day.isoformat())

    if len(residuals) < 3:
        raise ValueError(f"{auction} price calibration requires at least three complete pre-decision days")
    residuals = np.asarray(residuals)
    centered = residuals - residuals.mean(axis=0)
    std = centered.std(axis=0, ddof=1)
    varying = std > 0
    if varying.sum() < 2:
        raise ValueError(f"{auction} price calibration needs at least two variable clock slots")
    standardized = centered[:, varying] / std[varying]
    correlation = standardized.T @ standardized / (len(residuals) - 1)
    first, second = np.triu_indices(varying.sum(), k=1)
    slot_hours = np.arange(residuals.shape[1])[varying] / 4
    elapsed = slot_hours[second] - slot_hours[first]
    target = correlation[first, second]

    def squared_error(log_beta):
        return float(np.mean((target - np.exp(-np.exp(log_beta) * elapsed)) ** 2))

    # Fit the same off-diagonal least-squares kernel as the paper over positive decay rates.
    fit = minimize_scalar(squared_error, bounds=(np.log(1e-6), np.log(100.0)), method="bounded")
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError(f"{auction} exponential correlation fit failed")
    beta = float(np.exp(fit.x))
    return DAPriceCalibration(beta, {"method": "exponential_clock_correlation_on_matched_forecast_errors",
        "window_start": calibration_start.isoformat(), "window_end": calibration_end.isoformat(),
        "variant": variant, "dates": included, "complete_days": len(included), "omitted_dates": omitted,
        "first_pilot_cutoff_utc": first_cutoff.tz_convert("UTC").isoformat(),
        "latest_assumed_label_publication_utc": latest_release.tz_convert("UTC").isoformat(),
        "label_publication_assumption": f"{auction} result at {result_clock} {timezone} on " + ("D" if auction == "IDA3" else "D-1"),
        "error_definition": "actual_eur_per_mwh_minus_forecast_eur_per_mwh",
        "error_std_by_local_quarter_eur_per_mwh": std.tolist(),
        "beta_per_elapsed_hour": beta, "mean_squared_correlation_fit_error": float(fit.fun)})


def build_da_price_paths(provider, cutoff, starts, calibration, *, seed, pairs=8, minimum_std=1.0,
                         floor=-500.0, cap=4000.0, auction="DA"):
    """Sample antithetic paths around eligible Chronos marginals and build bid ticks."""
    starts = pd.DatetimeIndex(starts)
    cutoff = pd.Timestamp(cutoff)
    if (cutoff.tzinfo is None or starts.tz is None or not len(starts)
            or not starts.is_monotonic_increasing or starts.has_duplicates or starts.hasnans
            or (starts < cutoff).any()):
        raise ValueError(f"{auction} price paths require an aware cutoff and increasing future products")
    if (isinstance(pairs, bool) or not isinstance(pairs, (int, np.integer)) or pairs < 1
            or isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0
            or not np.isfinite([minimum_std, floor, cap, calibration.beta]).all()
            or minimum_std <= 0 or calibration.beta <= 0 or floor >= cap
            or floor != round(floor, 2) or cap != round(cap, 2)):
        raise ValueError(f"Invalid {auction} scenario or price tick settings")
    release = pd.Timestamp(calibration.provenance["latest_assumed_label_publication_utc"])
    if release >= cutoff:
        raise ValueError(f"{auction} price calibration uses labels unavailable at this decision")

    levels, native, provenance = provider.quantiles(auction, cutoff, starts)
    required = (0.1, 0.2, 0.5, 0.8, 0.9)
    if (provenance.get("decision_gate") != auction
            or pd.Timestamp(provenance["forecast_decision_at_utc"]) != cutoff
            or any(level not in levels for level in required)
            or np.shape(native) != (len(starts), len(levels)) or not np.isfinite(native).all()):
        raise ValueError(f"{auction} path construction requires valid native quantiles from the exact {auction} decision")
    native = np.sort(native, axis=1)
    q10, q20, q50, q80, q90 = (native[:, levels.index(level)] for level in required)
    normal = NormalDist()
    std = np.maximum(minimum_std, (q90 - q10) / (normal.inv_cdf(0.9) - normal.inv_cdf(0.1)))
    levels_per_product = np.clip(np.round(np.column_stack((q20, q50, q80)), 2), floor, cap)
    steps = tuple(tuple(sorted({float(floor), float(cap), *map(float, row)})) for row in levels_per_product)

    # The exponential covariance is the exact Gaussian Markov transition in elapsed time.
    key = f"{seed}:{auction}:{cutoff.tz_convert('UTC').isoformat()}".encode()
    draw_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    innovations = np.random.default_rng(draw_seed).normal(size=(pairs, len(starts)))
    correlated = np.empty_like(innovations)
    correlated[:, 0] = innovations[:, 0]
    elapsed = np.diff(starts.as_unit("ns").asi8) / 3.6e12
    rate = calibration.beta * elapsed
    for interval, (decay, innovation_scale) in enumerate(zip(np.exp(-rate), np.sqrt(-np.expm1(-2 * rate))), 1):
        correlated[:, interval] = decay * correlated[:, interval - 1] + innovation_scale * innovations[:, interval]
    draws = np.concatenate((correlated, -correlated), axis=0)
    prices = np.clip(q50 + draws * std, floor, cap)
    probabilities = np.full(len(prices), 1 / len(prices))
    return DAPriceLaw(probabilities, prices, steps, {**provenance,
        "method": "antithetic_gaussian_exponential_chronos_marginals", "scenario_count": len(prices),
        "seed": seed, "draw_seed": draw_seed, "beta_per_elapsed_hour": calibration.beta,
        "volatility": "rearranged_Chronos_q10_to_q90_Gaussian_equivalent_spread_with_floor",
        "minimum_std_eur_per_mwh": minimum_std, "price_floor_eur_per_mwh": floor,
        "price_cap_eur_per_mwh": cap, "threshold_quantiles": [0.2, 0.5, 0.8]})
