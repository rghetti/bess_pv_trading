"""Read gate-specific Chronos forecasts without opening the realized market catalog."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..forecasting.energy_prices import PricePrediction


def file_sha256(path):
    """Fingerprint an immutable forecast input with bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class _ForecastCurve:
    """One issued curve and the provenance shared by all its products."""

    decision: pd.Timestamp
    gate: str
    starts: pd.DatetimeIndex
    quantiles: np.ndarray
    request_sha256: str
    run_identity: str
    issued_at: pd.Timestamp | None = None
    source: str = "chronos2_gate_database"


class ChronosPriceDatabase:
    """Serve exact-cutoff median and quantile curves from a pinned Chronos export."""

    def __init__(self, path, timezone="Europe/Rome"):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Chronos forecast database is missing: {path}")
        sidecar = path.with_suffix(".manifest.json")
        checksum = file_sha256(path)
        if not sidecar.is_file() or json.loads(sidecar.read_text()).get("sha256") != checksum:
            raise ValueError(f"Chronos forecast database checksum mismatch: {path}")

        with duckdb.connect(str(path), read_only=True) as connection:
            metadata_rows = connection.execute("SELECT document::VARCHAR FROM metadata").fetchall()
            if len(metadata_rows) != 1:
                raise ValueError("Forecast database requires exactly one metadata document")
            metadata = json.loads(metadata_rows[0][0])
            if (metadata.get("status") != "complete" or metadata.get("model") != "chronos2"
                    or metadata.get("labels_included") is not False):
                raise ValueError("Forecast database is not a completed Chronos-only export")
            columns = {row[0] for row in connection.execute("DESCRIBE forecasts").fetchall()}
            if {"quantile_levels", "quantiles"} <= columns:
                level_rows = connection.execute("SELECT DISTINCT quantile_levels FROM forecasts").fetchall()
                if len(level_rows) != 1:
                    raise ValueError("Chronos forecast rows require one shared quantile grid")
                self.levels = tuple(map(float, json.loads(level_rows[0][0])))
                prices_column = "quantiles::DOUBLE[]"
            elif {"quantile_levels", "quantiles"} & columns:
                raise ValueError("Chronos quantiles require both levels and values")
            else:
                self.levels = (0.5,)
                prices_column = "[median_eur_per_mwh]"
            data = connection.execute(f"""
                SELECT delivery_day, decision_gate, target_auction, decision_at_utc,
                       product_start_utc, median_eur_per_mwh, {prices_column} AS quantiles,
                       request_sha256, run_identity
                FROM forecasts
            """).df()

        if (not self.levels or any(not 0 < level < 1 for level in self.levels)
                or tuple(sorted(set(self.levels))) != self.levels or 0.5 not in self.levels):
            raise ValueError("Chronos quantile levels must be strictly increasing and include the median")
        if (not len(data) or len(data) != metadata.get("rows")
                or data.isna().any().any()):
            raise ValueError("Chronos forecast database has missing values or an unexpected row count")

        self.timezone = timezone
        self.curves = {}
        median_index = self.levels.index(0.5)
        # Store the complete price curve under its delivery day, auction, and decision cutoff.
        for (day, target, gate, decision), group in data.groupby(
                ["delivery_day", "target_auction", "decision_gate", "decision_at_utc"], sort=False):
            starts = pd.DatetimeIndex(group.product_start_utc).tz_convert("UTC")
            values = np.stack(group.quantiles.to_numpy()).astype(float, copy=False)
            local_day = pd.Timestamp(day).date()
            issue = pd.Timestamp(decision).tz_convert("UTC")
            if (starts.has_duplicates or (starts < issue).any()
                    or any(item != local_day for item in starts.tz_convert(self.timezone).date)
                    or values.shape != (len(starts), len(self.levels)) or not np.isfinite(values).all()
                    or not np.array_equal(values[:, median_index], group.median_eur_per_mwh.to_numpy())):
                raise ValueError(f"Invalid forecast curve for {day}/{gate}/{target}")
            if group.request_sha256.nunique() != 1 or group.run_identity.nunique() != 1:
                raise ValueError(f"Inconsistent forecast provenance for {day}/{gate}/{target}")
            key = (local_day, target, issue)
            if key in self.curves:
                raise ValueError(f"Multiple Chronos curves for {target} at {issue}")
            values.setflags(write=False)
            self.curves[key] = _ForecastCurve(issue, gate, starts, values,
                group.request_sha256.iloc[0], group.run_identity.iloc[0])

        self.models = {target: True for _, target, _ in self.curves}
        self.provenance = {"kind": "chronos2_gate_database", "path": str(path),
            "sha256": checksum, "metadata": metadata, "forecast_is_oracle": False, "point": "median_0.5"}

    def quantiles(self, name, cutoff, starts):
        """Return quantile levels, a product-by-quantile matrix, and issue evidence."""
        starts = pd.DatetimeIndex(starts)
        cutoff = pd.Timestamp(cutoff)
        if starts.tz is None or cutoff.tzinfo is None or not len(starts) or starts.has_duplicates:
            raise ValueError("Forecast request requires a timezone-aware cutoff and unique products")
        starts = starts.tz_convert("UTC")
        cutoff = cutoff.tz_convert("UTC")
        days = starts.tz_convert(self.timezone).date
        if len(set(days)) != 1:
            raise ValueError("Forecast request must stay within one local delivery day")
        curve = self.curves.get((days[0], name, cutoff))
        if curve is None:
            if not any(day == days[0] and target == name and issue <= cutoff for day, target, issue in self.curves):
                raise ValueError(f"No eligible Chronos curve for {days[0]}/{name} by {cutoff}")
            raise ValueError(f"Missing Chronos forecast for {days[0]}/{name} at required decision {cutoff}")
        positions = curve.starts.get_indexer(starts)
        if np.any(positions < 0):
            missing = starts[np.flatnonzero(positions < 0)[0]]
            raise ValueError(f"Chronos {curve.gate}/{name} forecast lacks product {missing}")
        return self.levels, curve.quantiles[positions], {
            "source": curve.source, "decision_gate": curve.gate,
            "forecast_issued_at_utc": (curve.issued_at or curve.decision).isoformat(),
            "forecast_decision_at_utc": curve.decision.isoformat(), "request_sha256": curve.request_sha256,
            "run_identity": curve.run_identity, "database_sha256": self.provenance["sha256"]}

    def predict(self, name, cutoff, starts, scenario_count=1):
        """Expose the stored median through the existing auction forecast interface."""
        if scenario_count != 1:
            raise ValueError("Chronos median adapter supports one deterministic price path")
        levels, matrix, provenance = self.quantiles(name, cutoff, starts)
        values = matrix[:, levels.index(0.5)]
        return PricePrediction(values, values[None, :], pd.Timestamp(provenance["forecast_issued_at_utc"]), provenance)
