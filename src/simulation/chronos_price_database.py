"""Read gate-specific Chronos medians without exposing realized market prices."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ..forecasting.energy_prices import PricePrediction


def file_sha256(path):
    """Fingerprint the immutable forecast database with bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ChronosPriceDatabase:
    """Load the validated price curves once and select the latest eligible gate."""

    def __init__(self, path, timezone="Europe/Rome"):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Chronos forecast database is missing: {path}")
        sidecar = path.with_suffix(".manifest.json")
        if not sidecar.is_file() or json.loads(sidecar.read_text()).get("sha256") != file_sha256(path):
            raise ValueError(f"Chronos forecast database checksum mismatch: {path}")
        connection = duckdb.connect(str(path), read_only=True)
        try:
            metadata_rows = connection.execute("SELECT document::VARCHAR FROM metadata").fetchall()
            if len(metadata_rows) != 1:
                raise ValueError("Forecast database requires exactly one metadata document")
            metadata = json.loads(metadata_rows[0][0])
            if metadata.get("status") != "complete" or metadata.get("model") != "chronos2" or metadata.get("labels_included") is not False:
                raise ValueError("Forecast database is not a completed Chronos-only export")
            data = connection.execute("SELECT delivery_day, decision_gate, target_auction, decision_at_utc, product_start_utc, median_eur_per_mwh, request_sha256, run_identity FROM forecasts").df()
        finally:
            connection.close()
        if len(data) != metadata.get("rows"):
            raise ValueError("Forecast database row count differs from its manifest")
        self.timezone = timezone
        self.curves = {}
        for (day, target, gate, decision), group in data.groupby(
                ["delivery_day", "target_auction", "decision_gate", "decision_at_utc"], sort=False):
            starts = pd.DatetimeIndex(pd.to_datetime(group.product_start_utc, utc=True))
            values = group.median_eur_per_mwh.to_numpy(dtype=float)
            if starts.has_duplicates or not np.isfinite(values).all():
                raise ValueError(f"Invalid forecast curve for {day}/{gate}/{target}")
            if group.request_sha256.nunique() != 1 or group.run_identity.nunique() != 1:
                raise ValueError(f"Inconsistent forecast provenance for {day}/{gate}/{target}")
            issue = pd.Timestamp(decision).tz_convert("UTC")
            record = {"decision": issue, "gate": gate, "prices": pd.Series(values, index=starts),
                      "request_sha256": group.request_sha256.iloc[0], "run_identity": group.run_identity.iloc[0]}
            self.curves.setdefault((pd.Timestamp(day).date().isoformat(), target), []).append(record)
        for values in self.curves.values():
            values.sort(key=lambda record: record["decision"])
        self.models = {auction: True for auction in ("DA", "IDA1", "IDA2", "IDA3")}
        self.provenance = {"kind": "chronos2_gate_database", "path": str(path),
                           "sha256": file_sha256(path), "metadata": metadata,
                           "forecast_is_oracle": False, "point": "median_0.5"}

    def predict(self, name, cutoff, starts, scenario_count=1):
        """Return a curve made no later than the current auction decision."""
        starts = pd.DatetimeIndex(starts)
        cutoff = pd.Timestamp(cutoff)
        if starts.tz is None or cutoff.tzinfo is None or not len(starts):
            raise ValueError("Forecast request requires timezone-aware cutoff and products")
        if scenario_count != 1:
            raise ValueError("Chronos median adapter supports one deterministic price path")
        starts = starts.tz_convert("UTC")
        cutoff = cutoff.tz_convert("UTC")
        days = starts.tz_convert(self.timezone).date
        if len(set(days)) != 1:
            raise ValueError("Forecast request must stay within one local delivery day")
        key = (str(days[0]), name)
        eligible = [record for record in self.curves.get(key, []) if record["decision"] <= cutoff]
        if not eligible:
            raise ValueError(f"No eligible Chronos curve for {key} by {cutoff}")
        record = eligible[-1]
        if record["decision"] != cutoff:
            raise ValueError(f"Missing Chronos forecast for {key} at required decision {cutoff}; latest is {record['decision']}")
        positions = record["prices"].index.get_indexer(starts)
        if np.any(positions < 0):
            missing = starts[np.flatnonzero(positions < 0)[0]]
            raise ValueError(f"Chronos {record['gate']}/{name} forecast lacks product {missing}")
        values = record["prices"].to_numpy()[positions]
        return PricePrediction(values, values[None, :], record["decision"], {
            "source": "chronos2_gate_database", "decision_gate": record["gate"],
            "forecast_decision_at_utc": record["decision"].isoformat(),
            "request_sha256": record["request_sha256"], "run_identity": record["run_identity"],
            "database_sha256": self.provenance["sha256"]})
