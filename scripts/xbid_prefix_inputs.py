"""Verify native prepared input and execution-pool prefixes before transferring replay state."""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from bess_pv_trading.simulation.xbid_market import PROXY_VERSION, ROME, _digest


def _require(ok, message):
    if not ok:
        raise ValueError(f"Invalid native XBID prefix: {message}")


def _equal(source, target, label):
    """Exact value equality for nested, timezone-aware prepared scientific inputs."""
    if isinstance(target, (pd.DataFrame, pd.Series, pd.Index)):
        _require(type(source) is type(target) and source.equals(target), label)
    elif isinstance(target, np.ndarray):
        _require(isinstance(source, np.ndarray) and source.dtype == target.dtype, label)
        try:
            np.testing.assert_array_equal(source, target, strict=True)
        except AssertionError as error:
            raise ValueError(f"Invalid native XBID prefix: {label}") from error
    elif isinstance(target, dict):
        _require(isinstance(source, dict) and source.keys() == target.keys(), label)
        for key in target:
            _equal(source[key], target[key], f"{label}.{key}")
    elif is_dataclass(target):
        _require(type(source) is type(target), label)
        for field in fields(target):
            _equal(getattr(source, field.name), getattr(target, field.name), f"{label}.{field.name}")
    elif isinstance(target, (list, tuple)):
        _require(type(source) is type(target) and len(source) == len(target), label)
        for old, new in zip(source, target):
            _equal(old, new, label)
    else:
        _require(source == target, label)


def _without(mapping, keys):
    return {name: value for name, value in mapping.items() if name not in keys}


def _verify_forecasts(source, target, end):
    expected_keys = {key for key in source._bundles if pd.Timestamp(key) < end}
    _require(set(target._bundles) == expected_keys, "forecast decision cutoffs")
    rows = shortened = 0
    for key, bundle in target._bundles.items():
        original = source._bundles[key]
        label = f"weather/PV at {key}"
        _require(type(original) is type(bundle), label)
        _equal(_without(vars(original), {"values"}), _without(vars(bundle), {"values"}), label)
        full = original.values
        _require(full.index.is_unique and full.index.is_monotonic_increasing, label)
        size = int(full.index.searchsorted(end, side="left"))
        _equal(full.iloc[:size], bundle.values, label)
        shortened += int(size < len(full))
        rows += size
    return len(expected_keys), rows, shortened


def validate_prefix_inputs(source_prepared, target_prepared):
    """Check all decision cutoffs and retained physical/financial products on a strict native prefix.

    Arm choices and resolved policy configs are checked separately by the continuation script.
    This verifier supports the deterministic scored-day-only Chronos study.
    """
    old, new = source_prepared, target_prepared
    days = list(new["days"])
    source_days = list(old["days"])
    _require(days and len(days) < len(source_days) and source_days[:len(days)] == days,
             "delivery dates must be a strict prefix")
    _require(days == [stamp.date().isoformat() for stamp in pd.date_range(days[0], days[-1])],
             "non-contiguous delivery dates")
    for prepared in (old, new):
        _require(set(prepared["days_data"]) == set(prepared["days"]) and not prepared.get("context_days"),
                 "unsupported extra context days")
        _require(prepared["provenance"]["pv_ensemble"] is None, "unsupported ensemble inputs")
    for key in ("calendar", "plant", "initial_energy_mwh", "terminal_energy_mwh", "terminal_minimum_energy_mwh"):
        _equal(old[key], new[key], key)
    n = len(new["full_grid"].starts)
    for key in ("interval_ids", "starts", "ends"):
        _equal(getattr(old["full_grid"], key)[:n], getattr(new["full_grid"], key), f"physical grid.{key}")
    for key in ("full_realized_pv", "imbalance_prices_eur_per_mwh"):
        _equal(old[key][:n], new[key], key)
    _equal(old["settlement_frame"].iloc[:n], new["settlement_frame"], "settlement values and source records")
    for day in days:
        left, right = old["days_data"][day], new["days_data"][day]
        # Configuration is compared independently, including the intended end-date change.
        _equal(_without(left, {"daily_config"}), _without(right, {"daily_config"}), day)
        _equal(old["provenance"]["days"][day], new["provenance"]["days"][day], f"source evidence for {day}")
    p, q = old["provenance"], new["provenance"]
    scope_fields = {"end_date", "days", "weather_forecasts", "settlement", "settlement_values_sha256",
                    "energy_price_prediction_checks"}
    _equal(_without(p, scope_fields), _without(q, scope_fields), "shared prepared provenance")
    _equal(_without(p["settlement"], {"snapshots", "records"}),
           _without(q["settlement"], {"snapshots", "records"}), "settlement provider")
    _require(q["settlement"]["records"] == n, "settlement record count")
    snapshots = {item["manifest"]: item for item in p["settlement"]["snapshots"]}
    selected = 0
    for item in q["settlement"]["snapshots"]:
        source = snapshots.get(item["manifest"])
        _require(source is not None and 0 <= item["selected_records"] <= source["selected_records"],
                 "settlement snapshot record count")
        _equal(_without(source, {"selected_records"}), _without(item, {"selected_records"}),
               "settlement snapshot identity, revision and checksum")
        selected += item["selected_records"]
    _require(selected == n, "settlement snapshot coverage")
    cutoff_count, forecast_rows, shortened = _verify_forecasts(
        old["forecast_provider"], new["forecast_provider"], pd.Timestamp(new["full_grid"].ends[-1]))
    provider, other = old["energy_price_provider"], new["energy_price_provider"]
    _require(type(provider) is type(other) and other.provenance["kind"] == "chronos2_gate_database",
             "Chronos provider")
    for attr in ("provenance", "models", "timezone"):
        _equal(getattr(provider, attr), getattr(other, attr), f"Chronos {attr}")
    checks = sum(future.results_at > gate.submission_at for day in days for gate in new["days_data"][day]["schedule"]
                 for future in new["days_data"][day]["schedule"])
    _require(q["energy_price_prediction_checks"] == checks, "Chronos decision coverage")
    eligible_days = set(days)
    curves = {key for key in other.curves if key[0] in eligible_days}
    _require(curves == {key for key in provider.curves if key[0] in eligible_days}, "Chronos day/auction curves")
    for key in curves:
        _equal(provider.curves[key], other.curves[key], f"Chronos gate/issue/median for {key}")
    return {"source_input_fingerprint": old["input_fingerprint"], "target_input_fingerprint": new["input_fingerprint"],
            "first_day": days[0], "last_day": days[-1], "scored_days": len(days), "physical_quarters": n,
            "forecast_cutoffs": cutoff_count, "forecast_rows": forecast_rows,
            "shortened_forecast_cutoffs": shortened, "chronos_gate_curves": sum(len(other.curves[k]) for k in curves),
            "chronos_database_sha256": other.provenance["sha256"]}


@dataclass(frozen=True)
class MarketPrefixProof:
    """Identities of immutable source and target content checked row-for-row at common indices."""
    first_day: str
    source_last_day: str
    target_last_day: str
    source_records_sha256: str
    target_records_sha256: str
    source_rows: int
    target_rows: int
    target_products: int


def _market_identity(old, new):
    return MarketPrefixProof(str(new.first_day), str(old.last_day), str(new.last_day),
                             old.provenance["records_sha256"], new.provenance["records_sha256"],
                             len(old._events), len(new._events), len(new._slices))


def _fingerprint(pool, seed):
    return _digest([PROXY_VERSION, str(pool.first_day), str(pool.last_day), seed, pool.provenance["records_sha256"]])


def pool_for_seed(pool, seed):
    """Fork a native empty execution state while sharing immutable records across experiment seeds."""
    _require(isinstance(seed, (int, np.integer)) and not isinstance(seed, bool) and seed >= 0, "invalid seed")
    _require(pool.provenance["version"] == PROXY_VERSION and pool.fingerprint == _fingerprint(pool, pool.seed)
             and pool.provenance["fingerprint"] == pool.fingerprint, "base market fingerprint")
    seeded = pool.fork()
    seeded.seed = int(seed)
    seeded.fingerprint = _fingerprint(pool, seeded.seed)
    seeded.provenance = {**pool.provenance, "seed": seeded.seed, "fingerprint": seeded.fingerprint}
    return seeded


def validate_market_prefix(old_pool, new_pool):
    """Verify product offsets, canonical leg identities/quantities and full mirror groups before index reuse."""
    old, new = old_pool, new_pool
    _require(old.first_day == new.first_day and new.first_day <= new.last_day < old.last_day, "market date range")
    for pool in (old, new):
        pool_for_seed(pool, pool.seed)
    end = pd.Timestamp(new.last_day + timedelta(days=1), tz=ROME).value // 1000
    expected = {key: bounds for key, bounds in old._slices.items() if key < end}
    _equal(expected, new._slices, "market product offsets")
    size = len(new._events)
    _require(size == max((stop for _, stop in expected.values()), default=0), "market prefix size")
    for name in ("_events", "_prices", "_lots", "_historical_buy", "_occurrences", "_offers", "_sources", "_groups"):
        _equal(getattr(old, name)[:size], getattr(new, name), f"market leg index {name}")
    for name in ("_offer_names", "_source_names", "_group_lots"):
        target = getattr(new, name)
        _equal(getattr(old, name)[:len(target)], target, f"market identities {name}")
    return _market_identity(old, new)


def rebind_market_checkpoint(old_pool, new_pool, old_saved_pool, *, seed=None, proof=None):
    """Restore source and target through the native checks, returning a seed-specific target checkpoint."""
    if proof is None:
        proof = validate_market_prefix(old_pool, new_pool)
    _require(old_pool.first_day == new_pool.first_day and proof == _market_identity(old_pool, new_pool),
             "market prefix certificate does not identify both pools")
    if seed is None:
        _require(old_pool.seed == new_pool.seed, "seed differs between market pools")
        seed = old_pool.seed
    old = pool_for_seed(old_pool, seed)
    new = pool_for_seed(new_pool, seed)
    old.restore(old_saved_pool)
    rebound = {"fingerprint": new.fingerprint, "retired_indices": old.checkpoint()["retired_indices"]}
    new.restore(rebound)
    _require(old._retired == new._retired and old._group_side == new._group_side, "retired legs and mirror locks")
    return new.checkpoint()
