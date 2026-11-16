"""Validate completed Chronos gate checkpoints and export a read-only price database."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import duckdb
import numpy as np
import pandas as pd


GATES = {"DA": ("DA", "IDA1", "IDA2", "IDA3"), "IDA1": ("IDA1", "IDA2", "IDA3"),
         "IDA2": ("IDA2", "IDA3"), "IDA3": ("IDA3",)}


def digest(path):
    """Hash large files incrementally instead of loading them into memory."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def object_digest(value):
    """Reproduce the Chronos worker's canonical checkpoint fingerprint."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checked_rows(root, pairs):
    """Check every request and completed prediction before exposing any prices."""
    rows = []
    inventories = []
    for gate, target in pairs:
        directory = root / gate / target
        bundle = directory / "inputs"
        worker = directory / "run/chronos2/shard-0-of-1"
        manifest = json.loads((bundle / "manifest.json").read_text())
        identity = json.loads((worker / "identity.json").read_text())
        status = json.loads((worker / "status.json").read_text())
        if status.get("status") != "complete":
            raise ValueError(f"Forecast job is not complete: {worker}")
        if identity.get("model") != "chronos2" or identity.get("bundle_sha256") != digest(bundle / "manifest.json"):
            raise ValueError(f"Forecast job does not match the pinned Chronos bundle: {worker}")
        run_identity = object_digest(identity)
        requests = sorted((name, checksum) for name, checksum in manifest["files"].items()
                          if name.startswith("requests/") and name.endswith(".json"))
        if len(requests) != status.get("expected_days") or len(requests) != status.get("completed_days"):
            raise ValueError(f"Incomplete checkpoint count for {gate}/{target}")
        for relative, checksum in requests:
            request_path = bundle / relative
            if digest(request_path) != checksum:
                raise ValueError(f"Changed forecast request: {request_path}")
            request = json.loads(request_path.read_text())
            prediction_path = worker / "predictions" / Path(relative).name
            prediction = json.loads(prediction_path.read_text())
            content = {key: value for key, value in prediction.items() if key != "payload_sha256"}
            if (prediction.get("payload_sha256") != object_digest(content)
                    or prediction.get("run_identity") != run_identity
                    or prediction.get("request_sha256") != checksum):
                raise ValueError(f"Invalid forecast checkpoint: {prediction_path}")
            if (prediction["delivery_day"] != request["delivery_day"]
                    or prediction["product_starts_utc"] != request["product_starts_utc"]):
                raise ValueError(f"Prediction and requested delivery grid differ: {prediction_path}")
            levels = np.asarray(prediction["quantile_levels"], dtype=float)
            quantiles = np.asarray(prediction["quantiles"], dtype=float)
            median = np.flatnonzero(np.isclose(levels, 0.5))
            if (len(median) != 1 or quantiles.shape != (request["horizon"], len(levels))
                    or not np.isfinite(quantiles).all()):
                raise ValueError(f"Invalid forecast quantiles: {prediction_path}")
            decision = pd.Timestamp(request["decision_at"])
            starts = pd.DatetimeIndex(pd.to_datetime(request["product_starts_utc"], utc=True))
            if decision.tzinfo is None or starts.has_duplicates or not starts.is_monotonic_increasing:
                raise ValueError(f"Ambiguous forecast clocks: {prediction_path}")
            # Store every quantile and the point median, without labels or actual prices.
            for position, start in enumerate(starts):
                rows.append((request["delivery_day"], gate, target, decision.tz_convert("UTC").to_pydatetime(),
                             start.to_pydatetime(), float(quantiles[position, median[0]]),
                             json.dumps(levels.tolist()), json.dumps(quantiles[position].tolist()),
                             checksum, run_identity))
        inventories.append({"gate": gate, "target": target, "requested_days": manifest.get("requested_days"),
                            "eligible_days": len(requests), "bundle_sha256": digest(bundle / "manifest.json"),
                            "model_identity": run_identity})
        print(f"Validated {gate}/{target}: {len(requests)} daily curves", flush=True)
    return rows, inventories


def export(root, output, pairs, verify_existing=False):
    """Atomically publish the database only after all source checkpoints pass."""
    rows, inventories = checked_rows(Path(root), pairs)
    if not rows:
        raise ValueError("No validated forecast products")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sidecar = output.with_suffix(".manifest.json")
    if output.exists():
        if not verify_existing:
            raise FileExistsError(f"Forecast database exists; use a fresh path: {output}")
        if not sidecar.is_file() or json.loads(sidecar.read_text()).get("sha256") != digest(output):
            raise ValueError("Existing forecast database fails its file checksum")
        with duckdb.connect(str(output), read_only=True) as connection:
            existing = json.loads(connection.execute("SELECT document::VARCHAR FROM metadata").fetchone()[0])
            count = connection.execute("SELECT count(*) FROM forecasts").fetchone()[0]
        if (existing.get("status") != "complete" or existing.get("rows") != len(rows)
                or count != len(rows) or existing.get("inventories") != inventories):
            raise ValueError("Existing forecast database does not match the validated checkpoints")
        print(f"Reusing verified forecast database {output}", flush=True)
        return existing
    descriptor, name = tempfile.mkstemp(prefix=".chronos-", suffix=".duckdb", dir=output.parent)
    os.close(descriptor)
    os.unlink(name)
    temporary = Path(name)
    metadata = {"schema": 1, "status": "complete", "model": "chronos2", "point": "median_0.5",
                "rows": len(rows), "source_root": str(Path(root).resolve()), "inventories": inventories,
                "input_policy": "gate-aligned assumed availability, latest retrospective revisions",
                "labels_included": False}
    try:
        connection = duckdb.connect(str(temporary))
        try:
            connection.execute("CREATE TABLE forecasts (delivery_day DATE, decision_gate VARCHAR, target_auction VARCHAR, decision_at_utc TIMESTAMPTZ, product_start_utc TIMESTAMPTZ, median_eur_per_mwh DOUBLE, quantile_levels VARCHAR, quantiles VARCHAR, request_sha256 VARCHAR, run_identity VARCHAR, PRIMARY KEY (delivery_day, decision_gate, target_auction, product_start_utc))")
            names = ["delivery_day", "decision_gate", "target_auction", "decision_at_utc", "product_start_utc",
                     "median_eur_per_mwh", "quantile_levels", "quantiles", "request_sha256", "run_identity"]
            connection.register("forecast_batch", pd.DataFrame.from_records(rows, columns=names))
            connection.execute("INSERT INTO forecasts SELECT * FROM forecast_batch")
            connection.execute("CREATE TABLE metadata (document JSON)")
            connection.execute("INSERT INTO metadata VALUES (?::JSON)", [json.dumps(metadata, sort_keys=True)])
            connection.execute("CHECKPOINT")
        finally:
            connection.close()
        checksum = digest(temporary)
        os.replace(temporary, output)
        sidecar.write_text(json.dumps({"sha256": checksum, "rows": len(rows)}, indent=2) + "\n")
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps({"database": str(output), "sha256": digest(output), **metadata}, indent=2), flush=True)
    return metadata


def main():
    """Export all ten permitted gate/target combinations after inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    export(args.forecast_root, args.output, [(gate, target) for gate, targets in GATES.items() for target in targets], args.verify_existing)


if __name__ == "__main__":
    main()
