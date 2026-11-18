"""Export selected saved Chronos ablation curves to the participation database."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile

import duckdb
import numpy as np
import pandas as pd


def sha256_file(path):
    """Fingerprint inputs and output without retaining whole files in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export(study, model_root, scores_path, output, start, end):
    """Validate saved inputs and predictions, then publish an immutable database."""
    manifest = json.loads((study / "prepared_complete.json").read_text())
    runtime = json.loads((model_root / "runtime_identity.json").read_text())
    runtime_id = hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()
    if runtime.get("model") != "chronos2" or runtime.get("study_identity") != manifest["identity"]:
        raise ValueError("Chronos runtime does not match the prepared input identity")
    scores = pd.read_csv(scores_path)
    scores = scores.loc[scores.model == "chronos2"].sort_values(
        ["gate", "auction", "mae", "variant"], kind="stable"
    )
    winners = scores.drop_duplicates(["gate", "auction"]).set_index(["gate", "auction"])["variant"]
    levels = np.arange(1, 10, dtype=float) / 10
    rows = []
    inventory = []
    for name, entry in sorted(manifest["files"].items()):
        path = study / "prepared" / name
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Changed prepared bundle: {path}")
        with gzip.open(path, "rb") as stream:
            batch = pickle.load(stream)
        if batch["identity"] != manifest["identity"]:
            raise ValueError(f"Prepared bundle identity mismatch: {path}")
        gate, target = name.removesuffix(".pkl.gz").split("_")
        variant = winners.loc[(gate, target)]
        complete = model_root / "completed" / f"{gate}_{target}__{variant}.json"
        if json.loads(complete.read_text())["runtime_id"] != runtime_id:
            raise ValueError(f"Incomplete or stale task: {complete}")
        count = 0
        for sample in batch["samples"]:
            day = sample["day"]
            if not start <= day <= end:
                continue
            request = sample["request"]
            if sample["gate"] != gate or sample["market"] != target or request["delivery_day"] != day:
                raise ValueError(f"Inconsistent request: {gate}/{target}/{day}")
            forecast = model_root / "predictions" / gate / target / variant / f"{day}.npz"
            with np.load(forecast, allow_pickle=False) as saved:
                quantiles = saved["quantiles"].copy()
                if str(saved["identity"]) != runtime_id:
                    raise ValueError(f"Prediction identity mismatch: {forecast}")
            starts = pd.DatetimeIndex(pd.to_datetime(request["product_starts_utc"], format="ISO8601", utc=True))
            decision = pd.Timestamp(request["decision_at"])
            if (decision.tzinfo is None or starts.has_duplicates or not starts.is_monotonic_increasing
                    or quantiles.shape != (len(starts), len(levels)) or not np.isfinite(quantiles).all()):
                raise ValueError(f"Invalid prediction grid or quantiles: {forecast}")
            request_id = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            for product_start, values in zip(starts, quantiles):
                rows.append((day, gate, target, decision.tz_convert("UTC").to_pydatetime(),
                             product_start.to_pydatetime(), float(values[4]), json.dumps(levels.tolist()),
                             json.dumps(values.tolist()), request_id, runtime_id))
            count += 1
        inventory.append({"gate": gate, "target": target, "variant": variant, "days": count,
                          "prepared_sha256": entry["sha256"]})
        print(f"Validated {gate}/{target} {variant}: {count} curves", flush=True)
    if len(inventory) != 10 or not rows:
        raise ValueError("The export must contain all ten gate and target combinations")
    output.parent.mkdir(parents=True, exist_ok=True)
    sidecar = output.with_suffix(".manifest.json")
    if output.exists() or sidecar.exists():
        raise FileExistsError(f"Choose a new forecast database path: {output}")
    descriptor, filename = tempfile.mkstemp(prefix=".ablation-", suffix=".duckdb", dir=output.parent)
    os.close(descriptor)
    os.unlink(filename)
    temporary = Path(filename)
    metadata = {"schema": 1, "status": "complete", "model": "chronos2", "point": "median_0.5",
                "rows": len(rows), "inventories": inventory, "labels_included": False,
                "selection": "lowest full-period retrospective MAE per gate and target",
                "scores_sha256": sha256_file(scores_path), "runtime_identity": runtime_id,
                "input_policy": "gate-aligned assumed availability, latest retrospective revisions"}
    try:
        with duckdb.connect(str(temporary)) as connection:
            connection.execute("CREATE TABLE forecasts (delivery_day DATE, decision_gate VARCHAR, target_auction VARCHAR, decision_at_utc TIMESTAMPTZ, product_start_utc TIMESTAMPTZ, median_eur_per_mwh DOUBLE, quantile_levels VARCHAR, quantiles VARCHAR, request_sha256 VARCHAR, run_identity VARCHAR, PRIMARY KEY (delivery_day, decision_gate, target_auction, product_start_utc))")
            names = ["delivery_day", "decision_gate", "target_auction", "decision_at_utc", "product_start_utc",
                     "median_eur_per_mwh", "quantile_levels", "quantiles", "request_sha256", "run_identity"]
            connection.register("forecast_batch", pd.DataFrame.from_records(rows, columns=names))
            connection.execute("INSERT INTO forecasts SELECT * FROM forecast_batch")
            connection.execute("CREATE TABLE metadata (document JSON)")
            connection.execute("INSERT INTO metadata VALUES (?::JSON)", [json.dumps(metadata, sort_keys=True)])
            connection.execute("CHECKPOINT")
        checksum = sha256_file(temporary)
        os.replace(temporary, output)
        sidecar.write_text(json.dumps({"sha256": checksum, "rows": len(rows)}, indent=2) + "\n")
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {len(rows)} products to {output}", flush=True)


def main():
    """Export the existing study's selected curves without running inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    export(args.study, args.model_root, args.scores, args.output, args.start, args.end)


if __name__ == "__main__":
    main()
