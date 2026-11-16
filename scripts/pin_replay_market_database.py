"""Copy a locked, consistent market catalog for the participation replay."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import duckdb


def digest(path):
    """Hash a catalog without retaining its contents in memory."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def pin(source, destination, wait_seconds=30):
    """Copy the database and WAL while holding a read lock against writers."""
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    manifest = destination.with_suffix(".manifest.json")
    if destination.exists() or manifest.exists():
        if not destination.is_file() or not manifest.is_file():
            raise ValueError("Incomplete existing market snapshot; choose a fresh output path")
        existing = json.loads(manifest.read_text())
        if existing.get("status") != "complete" or existing.get("snapshot_sha256") != digest(destination):
            raise ValueError("Existing market snapshot fails its integrity check")
        print(f"Reusing verified market snapshot {destination}", flush=True)
        return existing
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # An active downloader owns DuckDB's write lock. Wait without touching it.
    while True:
        try:
            connection = duckdb.connect(str(source), read_only=True, config={"threads": 1})
            break
        except duckdb.IOException as error:
            if "lock" not in str(error).lower() or wait_seconds <= 0:
                raise
            print(f"Market catalog is in use; retrying in {wait_seconds}s: {source}", flush=True)
            time.sleep(wait_seconds)
    temporary_dir = Path(tempfile.mkdtemp(prefix=".market-pin-", dir=destination.parent))
    temporary = temporary_dir / destination.name
    try:
        try:
            # A source reader excludes writers while both committed files are copied.
            counts = {name: connection.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
                      for name in ("api_snapshots", "api_current_requests", "api_records")}
            shutil.copyfile(source, temporary)
            wal = Path(str(source) + ".wal")
            if wal.is_file():
                shutil.copyfile(wal, Path(str(temporary) + ".wal"))
        finally:
            connection.close()
        # Recover/checkpoint only the independent copy, leaving the live catalog alone.
        with duckdb.connect(str(temporary), config={"threads": 1}) as copied:
            observed = {name: copied.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in counts}
            if observed != counts:
                raise ValueError("Copied market catalog differs from the locked source")
            copied.execute("CHECKPOINT")
        result = {"status": "complete", "source": str(source), "snapshot": str(destination),
                  "snapshot_sha256": digest(temporary), "table_counts": counts,
                  "policy": "source read lock; committed database and WAL copied; snapshot checkpointed"}
        os.replace(temporary, destination)
        manifest.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return result
    finally:
        shutil.rmtree(temporary_dir, ignore_errors=True)


def main():
    """Pin or verify the market catalog, optionally waiting for the downloader."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--wait-seconds", type=int, default=30)
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("wait-seconds must be nonnegative")
    pin(args.source, args.output, args.wait_seconds)


if __name__ == "__main__":
    main()
