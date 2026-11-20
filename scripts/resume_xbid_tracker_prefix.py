"""Transfer an interrupted tracker benchmark to a separately prepared, shorter native replay."""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess_pv_trading.simulation.chronos_price_database import file_sha256
from bess_pv_trading.simulation.continuous import ContinuousAuction, ContinuousReplay, _atomic_json, _configuration_fingerprint
from bess_pv_trading.simulation.continuous_participation import _profile_inputs
from bess_pv_trading.simulation.events import EventKind
from bess_pv_trading.simulation.xbid_market import XbidMarket
from scripts.run_xbid_multifarm import batch_lock, pinned_price_sources
from scripts.run_xbid_participation import study_arms


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def source_hash():
    """Match the native benchmark launcher's trajectory-code identity byte for byte."""
    h = hashlib.sha256()
    files = sorted((ROOT / "src").rglob("*.py")) + [
        ROOT / "scripts/run_xbid_tracker_benchmark.py", ROOT / "scripts/run_xbid_participation.py"]
    for f in files:
        h.update(str(f.relative_to(ROOT)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def load_prepared(root):
    cfg = read(root / "json/study_config.json")
    pre = read(root / "preflight.json")
    cache = root / "prepared.pkl"
    require(_configuration_fingerprint(cfg) == pre["config_fingerprint"] and cache.stat().st_size == pre["cache_bytes"]
            and file_sha256(cache) == pre["prepared_sha256"], f"Unverified farm preparation at {root}")
    with cache.open("rb") as stream:
        data = pickle.load(stream)
    require(data["input_fingerprint"] == pre["input_fingerprint"] and list(data["days"]) == pre["days"],
            f"Prepared identity or dates differ at {root}")
    return cfg, pre, data


def compatible_configs(old, new):
    expected = deepcopy(old)
    a, b = expected["continuous_optimization"], new["continuous_optimization"]
    require(a["start_date"] == b["start_date"] <= b["end_date"] < a["end_date"] and
            a["context_end_date"] == a["end_date"] and b["context_end_date"] == b["end_date"]
            and a["terminal_soc_scope"] == "each_delivery_day" and not a["ida3_next_day_horizon"],
            "Requires a shorter same-start replay with daily auction terminal policy and no extra context day")
    for key in ("end_date", "context_end_date", "run_id"):
        a[key] = b[key]
    require(expected == new and new["xbid"]["adviser_policy"] == "tracker_lot_milp",
            "Study changed outside the end date and run ID")


def economic_event(replay, event):
    if isinstance(event.payload, ContinuousAuction):
        day, product = event.payload.delivery_day, event.payload.event.auction
    else:
        product = replay.grid.interval_ids[event.payload]
        day = replay.day_for_product[product]
    return event.at, event.kind, day, product


def remap_events(saved, old, new):
    """Match every processed event, including midnight control before preceding-day settlement."""
    cursor = tuple(saved["event_cursor"])
    trace = saved["event_trace"]
    require(trace and len(trace) <= min(len(old.events), len(new.events)), "Incomplete checkpoint event trace")
    previous = old.events[:len(trace)]
    replacement = new.events[:len(trace)]
    require(cursor == tuple(old._event_key(previous[-1])) and previous[-1].kind == EventKind.SETTLEMENT,
            "The checkpoint must end exactly at a committed settlement event")
    time = previous[-1].at.tz_convert("Europe/Rome")
    require(time == time.normalize() and time < pd.Timestamp(new.days[-1], tz="Europe/Rome"),
            "Checkpoint reaches the final scored day or is not at a local midnight")
    require(pd.Timestamp(saved["state"]["timestamp"]) == time, "Physical boundary differs from the checkpoint cursor")
    for row, original, current in zip(trace, previous, replacement):
        key = economic_event(old, original)
        require(key == economic_event(new, current), "Economic event prefix differs between the two calendars")
        require((row["at"], row["kind"], row["sequence"], row["delivery_day"]) ==
                (original.at.isoformat(), original.kind.name, original.sequence, key[2]),
                "Archived event trace differs from its native calendar")
        if isinstance(original.payload, ContinuousAuction) and row.get("auction") is not None:
            require(row["auction"] == key[3], "Archived auction differs from its native calendar")
        row["sequence"] = current.sequence
    saved["event_cursor"] = new._event_key(replacement[-1])
    return dict(source_cursor=list(cursor), target_cursor=saved["event_cursor"], matched_events=len(trace))


def validate_book(saved, replay, attempts):
    """Strip empty later-day book slots and reject an actually exposed out-of-scope delivery."""
    days, products = set(replay.days), set(replay.grid.interval_ids)
    end = pd.Timestamp(replay.grid.ends[-1])
    for field in ("submitted", "known", "plan_snapshots"):
        days_map = saved[field]
        require(days <= days_map.keys() and all(not days_map[d] for d in days_map.keys() - days),
                f"Active or missing {field} day in the shorter replay")
        saved[field] = {d:days_map[d] for d in replay.days}
    for field in ("records", "pending", "control_plan"):
        require(saved[field].keys() <= products, f"Out-of-period {field} product")
    for field in ("initial_expectations", "initial_revenues"):
        require(saved[field].keys() <= days, f"Out-of-period {field} day")
    for row in saved["accepted_trades"]:
        require(row["interval_id"] in products, "Out-of-period binding trade")
    for field in ("solves", "projections", "publications", "forecast_inputs"):
        require(all(r["delivery_day"] in days for r in saved[field]), f"Out-of-period {field} day")
    require(all(r["delivery_day"] in days for r in attempts), "Out-of-period archived attempt")
    require(all(pd.Timestamp(r["planning_end_utc"]) <= end for r in saved["solves"]),
            "Past auction considered an unscored physical horizon")
    xbid = saved["xbid"]
    for field in ("requests", "fills", "provisional"):
        require(all(r["interval_id"] in products for r in xbid[field]), f"Out-of-period XBID {field}")
    for row in xbid["decisions"]:
        require(row["current_interval_id"] in products and
                (not row.get("horizon_end_utc") or pd.Timestamp(row["horizon_end_utc"]) <= end),
                "Past advisory decision considered an unscored product")


def migrate(source, target):
    from scripts.xbid_prefix_inputs import (
        pool_for_seed, rebind_market_checkpoint, validate_market_prefix, validate_prefix_inputs)
    require(source != target and source.is_dir() and target.is_dir(), "Provide two distinct prepared benchmark roots")
    with (source / "run.lock").open("rb") as lock, batch_lock(target):
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        parent = read(source / "manifest.json")
        require(parent["status"] == "interrupted", "The original tracker benchmark must be stopped at its checkpoints")
        old_cfg, old_pre, old_data = load_prepared(source)
        new_cfg, new_pre, new_data = load_prepared(target)
        compatible_configs(old_cfg, new_cfg)
        expected = {"code":source_hash(), "configuration":_configuration_fingerprint(old_cfg),
                    "market":old_pre["xbid_fingerprint"], "inputs":old_pre["input_fingerprint"],
                    "prices":pinned_price_sources(old_cfg)}
        require(parent["identity"] == expected, "Frozen source benchmark does not match current code, config or prices")
        def tracker_arms(config):
            return {k:v for mode in ("da", "four-auctions") for k,v in study_arms(config, mode).items() if v["xbid"]["enabled"]}
        old_arms, arms = tracker_arms(old_cfg), tracker_arms(new_cfg)
        require(set(arms) == set(parent["cases"]) and len(arms) == 6, "Expected the six matched tracker trajectories")
        hashes = {name:{f:file_sha256(source / "runs" / name / "json" / f) for f in (
            "checkpoint.json", "optimization_attempts.json", "replay_identity.json")} for name in arms}
        origin = dict(source_run=source.name, target_run=target.name, source_identity=expected,
                      source_prepared_sha256=old_pre["prepared_sha256"], target_prepared_sha256=new_pre["prepared_sha256"],
                      target_config_fingerprint=_configuration_fingerprint(new_cfg), target_input_fingerprint=new_pre["input_fingerprint"],
                      target_market_fingerprint=new_pre["xbid_fingerprint"], target_days=list(new_data["days"]), source_arm_sha256=hashes)
        published = target / "runs"
        receipt_name = "checkpoint_continuation.json"
        if published.exists():
            require((published / receipt_name).is_file(), "Target contains unrelated existing trajectories")
            receipt = read(published / receipt_name)
            require(receipt["origin"] == origin, "Previously published continuation uses different native inputs or checkpoints")
            require(all((published/n/"json/replay_identity.json").is_file() and (published/n/"json/checkpoint.json").is_file()
                        for n in arms), "Previously published continuation is incomplete")
            for name in arms:
                folder = published / name / "json"
                require(read(folder / "replay_identity.json") == receipt["arms"][name]["target_identity"],
                        f"Published native identity differs for {name}")
                if not (target / "manifest.json").exists():
                    require(file_sha256(folder / "checkpoint.json") == receipt["arms"][name]["target_checkpoint_sha256"],
                            f"Published initial checkpoint differs for {name}")
            if not (target / receipt_name).exists():
                _atomic_json(target / receipt_name, receipt)
            require(receipt == read(target / receipt_name), "Continuation receipts disagree")
            return receipt
        require(not (target / "manifest.json").exists() and not (target / receipt_name).exists(),
                "Target benchmark already started without the verified transferred checkpoints")
        proof_inputs = validate_prefix_inputs(old_data, new_data)
        seed = new_cfg["xbid"]["seeds"][0]
        db = Path(new_cfg["_project_root"]) / new_cfg["xbid"]["database"]
        old_market, new_market = [XbidMarket.from_database(db, p["days"][0], p["days"][-1], seed) for p in (old_pre, new_pre)]
        require((old_market.fingerprint, new_market.fingerprint) == (old_pre["xbid_fingerprint"], new_pre["xbid_fingerprint"]),
                "Native XBID pool fingerprints disagree with preflight")
        prefix = validate_market_prefix(old_market, new_market)
        receipt = dict(origin=origin, inputs=proof_inputs, arms={})
        with tempfile.TemporaryDirectory(prefix=".transfer-", dir=target) as temporary:
            temp = Path(temporary)
            out = temp / "runs"
            for name, config in arms.items():
                old_config = read(source / "arm_configs" / (name+".json"))
                require(old_config == old_arms[name], f"Archived arm configuration differs from the matched source for {name}")
                compatible_configs(old_config, config)
                gates = config["gme_oracle_experiment"]["participating_auctions"]
                arm_seed = config["xbid"]["seed"]
                def native(cfg, data, market, path, resume=False):
                    profiled = _profile_inputs(data, gates)
                    profiled["xbid_market"] = pool_for_seed(market, arm_seed)
                    return ContinuousReplay(cfg, profiled, "integrated", path, resume=resume)
                old = native(old_config, old_data, old_market, temp / "old" / name)
                new = native(config, new_data, new_market, out / name)
                old_folder = source / "runs" / name / "json"
                saved = read(old_folder / "checkpoint.json")
                require(saved["identity"] == read(old_folder / "replay_identity.json") == old.identity,
                        f"Unverified source arm or checkpoint identity for {name}")
                attempts = read(old_folder / "optimization_attempts.json")
                native_ids = {a["attempt_id"] for a in attempts}
                require(all(r["attempt_id"] in native_ids for r in saved["solves"]), "Missing checkpointed auction attempt")
                details = remap_events(saved, old, new)
                validate_book(saved, new, attempts)
                saved["xbid"]["pool"] = rebind_market_checkpoint(old_market, new_market, saved["xbid"]["pool"],
                                                                seed=arm_seed, proof=prefix)
                saved["identity"] = new.identity
                dest = out / name / "json"
                _atomic_json(dest / "checkpoint.json", saved)
                _atomic_json(dest / "optimization_attempts.json", attempts)
                del saved, old, new, attempts
                restored = native(config, new_data, new_market, out / name, resume=True)
                require(restored.cursor == details["target_cursor"] and
                        restored.xbid.pool.checkpoint()["fingerprint"] == restored.identity["xbid_fingerprint"],
                        f"Native restore failed for {name}")
                receipt["arms"][name] = dict(details, target_identity=restored.identity,
                    settled_quarters=len(restored.records), pending_quarters=len(restored.pending),
                    transferred_fills=len(restored.xbid.fills), retired_legs=len(restored.xbid.pool.checkpoint()["retired_indices"]),
                    attempts=len(restored.attempts), rolled_back_attempts=sum(bool(r.get("rolled_back_for_resume")) for r in restored.attempts),
                    target_checkpoint_sha256=file_sha256(dest / "checkpoint.json"))
                del restored
            _atomic_json(out / receipt_name, receipt)
            out.rename(published)
        _atomic_json(target / receipt_name, receipt)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    args = parser.parse_args()
    receipt = migrate(args.source.resolve(), args.target.resolve())
    print(f"Verified native continuation for {len(receipt['arms'])} tracker arms.", flush=True)


if __name__ == "__main__":
    main()
