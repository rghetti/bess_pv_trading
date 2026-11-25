"""Seeded execution proxy from historical NORD quarter-hour award legs."""

from bisect import bisect_left
from copy import copy
from datetime import date, datetime, time, timedelta
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd


ROME = ZoneInfo("Europe/Rome")
LOT_MWH = 0.025  # 0.1 MW for a quarter hour
QUARTERS_PER_HOUR = 4
HOUR = pd.Timedelta(hours=1)
PROXY_VERSION = "nord-pt15-accepted-legs-hour-v1"


def quantize_mwh(signed_mwh):
    """Round toward zero to a tradable quarter-hour lot (0.1 MW)."""
    if not math.isfinite(signed_mwh):
        raise ValueError("XBID order must be finite")
    lots = math.floor(abs(signed_mwh) / LOT_MWH + 1e-10)
    return math.copysign(lots * LOT_MWH, signed_mwh) if lots else 0.0


def _utc(value):
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None or pd.isna(timestamp):
        raise ValueError("XBID timestamps must be timezone-aware")
    return timestamp.tz_convert("UTC")


def _local(day, hour, minute=0):
    return pd.Timestamp(datetime.combine(day, time(hour, minute), tzinfo=ROME))


@lru_cache(maxsize=20000)
def _sessions(product):
    local = product.tz_convert(ROME)
    if local.minute % 15 or local.second or local.microsecond or local.nanosecond:
        return ()
    day = local.date()
    previous = day - timedelta(days=1)
    lag = 30 if local >= _local(date(2026, 1, 14), 10, 45) else 60
    gate = product - pd.Timedelta(minutes=lag)
    periods = [("I", _local(previous, 15, 30), _local(previous, 21, 40))]
    if local.hour < 12:
        periods.append(("II", _local(previous, 22, 30), gate))
    else:
        periods.append(("II", _local(previous, 22, 30), _local(day, 9, 40)))
        final_gate = min(gate, _local(day, 13)) if day == date(2026, 1, 31) else gate
        periods.append(("III", _local(day, 10, 30), final_gate))
    return tuple((label, start.tz_convert("UTC"), stop.tz_convert("UTC")) for label, start, stop in periods)


def market_phase(cutoff, product_start):
    """Return the active phase and its opening instant, or None at/after closure."""
    at = _utc(cutoff)
    return next(((label, start) for label, start, stop in _sessions(_utc(product_start))
                 if start <= at < stop), None)


def _digest(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class XbidMarket:
    """Replay-only proxy. Executions consume each sampled award leg at most once."""

    product_pattern = r"[0-9]{8}-H[0-9]+-QH[0-9]+-NORD"

    @classmethod
    def from_database(cls, path, first_day, last_day, seed):
        """Load inclusive local delivery dates. Share records between arms via fork()."""
        first, last = date.fromisoformat(str(first_day)), date.fromisoformat(str(last_day))
        if first > last or first.year < 2025:
            raise ValueError("XBID pool requires ordered delivery dates with MW archive units (2025 onward)")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("XBID seed must be a nonnegative integer")
        database = Path(path).resolve(strict=True)
        with duckdb.connect(str(database), read_only=True) as connection:
            # A missing source day is different from a supplied day without awards.
            source_days = {row[0] for row in connection.execute("""
                SELECT DISTINCT file_day FROM source_file_days
                WHERE kind = 'electricity' AND file_day BETWEEN ? AND ?
            """, [first, last]).fetchall()}
            missing = [day.date().isoformat() for day in pd.date_range(first, last) if day.date() not in source_days]
            if missing:
                raise ValueError(f"Missing XBID source dates: {', '.join(missing)}")
            # Repeated indistinguishable awards in one archive can be genuine
            # distinct execution legs. Keep their full multiplicity. If archives
            # overlap, use the source with the most occurrences (lexical tie).
            records = connection.execute("""
                WITH per_source AS (
                    SELECT epoch_us(product_start_utc) AS product_us, epoch_us(event_time_utc) AS event_us,
                           side, price_eur_per_mwh AS price, quantity, offer_id, source_id, count(*) AS n
                    FROM xbid_accepted_offers
                    WHERE delivery_day BETWEEN ? AND ? AND market = 'MI-XBID'
                      AND regexp_full_match(product_code, ?)
                    GROUP BY ALL
                ), canonical AS (
                    SELECT *, sum(n) OVER economic_row AS raw_copies
                    FROM per_source
                    WINDOW economic_row AS (PARTITION BY product_us, event_us, side, price, quantity, offer_id)
                    QUALIFY row_number() OVER (
                        PARTITION BY product_us, event_us, side, price, quantity, offer_id
                        ORDER BY n DESC, source_id ASC) = 1
                )
                SELECT product_us, event_us, side, price, quantity, offer_id, source_id, occurrence,
                       CASE WHEN occurrence = 1 THEN CAST(raw_copies AS BIGINT) ELSE 0 END AS copies
                FROM canonical, LATERAL range(1, n+1) AS ordinals(occurrence)
                ORDER BY product_us, event_us, price, side, offer_id, quantity, occurrence
            """, [first, last, cls.product_pattern]).fetchdf()
        return cls(records, first, last, int(seed))

    def __init__(self, records, first, last, seed):
        if records.isna().any().any() or not records.side.isin(["buy", "sell"]).all():
            raise ValueError("Invalid or missing XBID award fields")
        quantity = records.quantity.to_numpy()
        integer_lots = np.rint(quantity * 10)
        if (not np.isfinite(records.price).all() or not np.isfinite(quantity).all() or
                (integer_lots < 1).any() or not np.allclose(quantity * 10, integer_lots, rtol=0, atol=1e-7)):
            raise ValueError("Invalid XBID award price or 0.1 MW quantity")
        self.seed = seed
        self.price_priority = False
        self.linear_depth_decay = False
        self.first_day, self.last_day = first, last
        # The sorted economic rows and duplicate counts determine stable content and row identities.
        data_sha = hashlib.sha256(pd.util.hash_pandas_object(records, index=False).values.tobytes()).hexdigest()
        self.fingerprint = _digest([PROXY_VERSION, str(first), str(last), seed, data_sha])
        self.provenance = {
            "version": PROXY_VERSION, "seed": seed, "first_delivery_day": str(first),
            "last_delivery_day": str(last), "source_table": "xbid_accepted_offers",
            "source_days": (last - first).days + 1, "raw_legs": int(records.copies.sum()),
            "distinct_legs": len(records), "distinct_economic_rows": int((records.occurrence == 1).sum()),
            "occurrences": "full multiplicity from one canonical source per economic row", "records_sha256": data_sha, "fingerprint": self.fingerprint,
            "source_files": sorted(records.source_id.unique().tolist()), "lot_mwh": LOT_MWH,
            "lookback_minutes": 60, "volume_unit": "MW", "phase_eligibility": "GME scheduled hours",
            "execution": "uniform permutation of prior opposite-side award legs, full selected leg retired",
            "mirror_handling": "first fill locks product/time/price group to its historical side",
        }
        self._events = records.event_us.to_numpy(dtype=np.int64)
        products = records.product_us.to_numpy(dtype=np.int64)
        self._prices = records.price.to_numpy(dtype=float)
        self._lots = integer_lots.astype(np.int64)
        self._original_lots = self._lots
        self._historical_buy = records.side.eq("buy").to_numpy()
        self._occurrences = records.occurrence.to_numpy(dtype=np.int64)
        self._offers, self._offer_names = pd.factorize(records.offer_id)
        self._sources, self._source_names = pd.factorize(records.source_id)
        keys, offsets = np.unique(products, return_index=True)
        self._slices = {int(p): (int(start), int(stop)) for p, start, stop in
                        zip(keys, offsets, [*offsets[1:], len(products)])}
        if len(products):
            new_group = ((products[1:] != products[:-1]) | (self._events[1:] != self._events[:-1]) |
                         (self._prices[1:] != self._prices[:-1]))
            self._groups = np.r_[0, np.cumsum(new_group)].astype(np.int64)
            buys = np.bincount(self._groups, weights=self._lots * self._historical_buy)
            sells = np.bincount(self._groups, weights=self._lots * ~self._historical_buy)
            self._group_lots = np.maximum(buys, sells).astype(np.int64)
        else:
            self._groups = self._group_lots = np.array([], dtype=np.int64)
        self._original_group_lots = self._group_lots
        self._retired = set()
        self._group_side = {}

    def __setstate__(self, state):
        """Older prepared markets stored only the full-sized leg and mirror-group arrays."""
        self.__dict__.update(state)
        self._original_lots = state.get("_original_lots", self._lots)
        self._original_group_lots = state.get("_original_group_lots", self._group_lots)
        self.price_priority = state.get("price_priority", False)
        self.linear_depth_decay = state.get("linear_depth_decay", False)

    def fork(self, *, seed=None, liquidity_fraction=None):
        """Start independent consumption with the same depth unless a new fraction is supplied."""
        if liquidity_fraction is None:
            liquidity_fraction = self.provenance.get("liquidity_fraction", 1.0)
        if not 0 < liquidity_fraction <= 1:
            raise ValueError("XBID liquidity fraction must be in (0, 1]")
        other = copy(self)
        other._retired, other._group_side = set(), {}
        other.seed = self.seed if seed is None else seed
        other._lots, other._group_lots = self._original_lots, self._original_group_lots
        if liquidity_fraction != 1:
            other._lots = np.floor(self._original_lots * liquidity_fraction).astype(np.int64)
            buys = np.bincount(self._groups, weights=other._lots * self._historical_buy)
            sells = np.bincount(self._groups, weights=other._lots * ~self._historical_buy)
            other._group_lots = np.maximum(buys, sells).astype(np.int64)
        identity = [PROXY_VERSION, str(self.first_day), str(self.last_day), other.seed,
                    self.provenance["records_sha256"]]
        if liquidity_fraction != 1:
            identity.append(liquidity_fraction)
        other.fingerprint = _digest(identity)
        other.provenance = {**self.provenance, "fingerprint": other.fingerprint, "seed": other.seed,
                            "liquidity_fraction": liquidity_fraction}
        other.configure_execution(price_priority=self.price_priority, linear_depth_decay=self.linear_depth_decay)
        return other

    def configure_execution(self, *, price_priority=False, linear_depth_decay=False):
        """Set the execution rule on an unused pool and bind its checkpoint identity."""
        if self._retired:
            raise ValueError("Cannot change execution policy mid-replay")
        identity = [PROXY_VERSION, str(self.first_day), str(self.last_day), self.seed,
                    self.provenance["records_sha256"]]
        fraction = self.provenance.get("liquidity_fraction", 1.0)
        if fraction != 1:
            identity.append(fraction)
        self.fingerprint = _digest(identity)
        if price_priority or linear_depth_decay:
            self.fingerprint = _digest([self.fingerprint, price_priority, linear_depth_decay])
        execution = ("best price, oldest first on ties" if price_priority
                     else "uniform permutation of prior opposite-side award legs")
        self.provenance = {**self.provenance, "fingerprint": self.fingerprint,
            "execution": execution + ", full selected leg retired", "linear_depth_decay": linear_depth_decay}
        self.price_priority = price_priority
        self.linear_depth_decay = linear_depth_decay

    def _visible_lots(self, indices, cutoff):
        lots = self._lots[indices]
        if self.linear_depth_decay:
            hour_us = HOUR.value // 1000
            age_us = cutoff.value // 1000 - self._events[indices]
            lots = lots * np.maximum(0, hour_us - age_us) // hour_us
        return lots

    def checkpoint(self):
        return {"fingerprint": self.fingerprint, "retired_indices": sorted(self._retired)}

    def restore(self, checkpoint):
        if checkpoint.get("fingerprint") != self.fingerprint:
            raise ValueError("Incompatible XBID consumption checkpoint")
        indices = checkpoint["retired_indices"]
        if (not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < len(self._events)
                                                 for i in indices) or len(set(indices)) != len(indices)):
            raise ValueError("Invalid XBID retired legs")
        locked = {}
        for i in indices:
            group, historical_buy = int(self._groups[i]), bool(self._historical_buy[i])
            if locked.setdefault(group, historical_buy) != historical_buy:
                raise ValueError("XBID checkpoint consumed mirrored award legs")
        self._retired, self._group_side = set(indices), locked

    def open_products(self, cutoff, starts):
        at = _utc(cutoff)
        return [pd.Timestamp(start) for start in starts if self._in_range(_utc(start))
                and market_phase(at, start) is not None]

    def _in_range(self, start):
        return self.first_day <= start.tz_convert(ROME).date() <= self.last_day

    def _candidates(self, at, start, side):
        if side not in {"buy", "sell"}:
            raise ValueError("Farm order side must be buy or sell")
        active = market_phase(at, start) if self._in_range(start) else None
        bounds = self._slices.get(start.value // 1000)
        if active is None or bounds is None:
            return [], None
        phase, opening = active
        earliest = max(at - HOUR, opening)
        # ceil to the first archive microsecond at or after each nanosecond bound.
        lower = bisect_left(self._events, -(-earliest.value // 1000), *bounds)
        upper = bisect_left(self._events, -(-at.value // 1000), lower, bounds[1])
        historical_buy = side == "sell"
        indices = (lower + np.flatnonzero(self._historical_buy[lower:upper] == historical_buy)).tolist()
        # Matching records lack a shared trade ID. A group can contain genuine
        # separate executions on both sides. Suppress all opposing legs once a
        # side consumes any member rather than assuming independent liquidity.
        eligible = [i for i in indices if self._lots[i] and i not in self._retired and
                    self._group_side.get(int(self._groups[i]), historical_buy) == historical_buy]
        return eligible, (phase, opening, earliest)

    def available_lots(self, cutoff, product_start, side):
        """Return remaining whole lots for this farm side before selecting any award legs."""
        at = _utc(cutoff)
        indices, _ = self._candidates(at, _utc(product_start), side)
        return int(self._visible_lots(indices, at).sum())

    def available_mwh(self, cutoff, product_start, side):
        return self.available_lots(cutoff, product_start, side) * LOT_MWH

    def available_depth_and_price(self, cutoff, product_start, side):
        """Return eligible MWh and lot-weighted price without consuming historical legs."""
        at = _utc(cutoff)
        indices, _ = self._candidates(at, _utc(product_start), side)
        lots = self._visible_lots(indices, at)
        volume = lots.sum() * LOT_MWH
        return volume, float(np.average(self._prices[indices], weights=lots)) if volume else 0.0

    def _execution_order(self, at, start, side, eligible):
        sign = 1 if side == "sell" else -1
        if self.price_priority:
            return sorted(eligible, key=lambda i: (-sign * self._prices[i], self._events[i], i))
        draw_key = _digest([self.seed, at.value, start.value, side])
        rng = np.random.Generator(np.random.PCG64(int(draw_key[:32], 16)))
        return [eligible[i] for i in rng.permutation(len(eligible))]

    def price_ladder(self, cutoff, product_start, side, *, max_lots=None):
        """Read executable proxy prices and lots in matching order without taking liquidity."""
        if max_lots is not None and max_lots <= 0:
            return ()
        at, start = _utc(cutoff), _utc(product_start)
        eligible, _ = self._candidates(at, start, side)
        ordered = self._execution_order(at, start, side, eligible)
        ladder = []
        for index, depth in zip(ordered, self._visible_lots(ordered, at)):
            if not depth:
                continue
            lots = int(depth if max_lots is None else min(depth, max_lots))
            price = float(self._prices[index])
            if ladder and ladder[-1][0] == price:
                ladder[-1] = (price, ladder[-1][1] + lots)
            else:
                ladder.append((price, lots))
            if max_lots is not None:
                max_lots -= lots
                if not max_lots:
                    break
        return tuple(ladder)

    def match(self, cutoff, product_start, signed_mwh, *, reservation_price=None):
        """Positive sales consume prior buy-side awards. Return one row per fill."""
        requested_lots = round(abs(quantize_mwh(signed_mwh)) / LOT_MWH)
        if not requested_lots:
            return []
        at, start = _utc(cutoff), _utc(product_start)
        side = "sell" if signed_mwh > 0 else "buy"
        eligible, session = self._candidates(at, start, side)
        if not eligible:
            return []
        phase, opening, earliest = session
        sign = 1 if signed_mwh > 0 else -1
        if reservation_price is not None:
            if not math.isfinite(reservation_price):
                raise ValueError("Invalid XBID reservation price")
            eligible = [i for i in eligible if sign * (self._prices[i] - reservation_price) >= 0]
        ordered = self._execution_order(at, start, side, eligible)
        remaining = requested_lots
        fills = []
        for i, depth in zip(ordered, self._visible_lots(ordered, at)):
            if not depth:
                continue
            group = int(self._groups[i])
            taken = min(remaining, int(depth))
            signed = sign * taken * LOT_MWH
            price = float(self._prices[i])
            event = pd.Timestamp(int(self._events[i]), unit="us", tz="UTC").as_unit("ns")
            award_side = "buy" if self._historical_buy[i] else "sell"
            group_key = [start.isoformat(), event.isoformat(), price]
            offer_id = str(self._offer_names[self._offers[i]])
            fills.append({
                "row_id": _digest([*group_key, award_side, offer_id, int(self._original_lots[i]), int(self._occurrences[i])]),
                "occurrence": int(self._occurrences[i]),
                "liquidity_group_id": _digest(group_key), "source_id": str(self._source_names[self._sources[i]]),
                "offer_id": offer_id, "decision_time_utc": at.isoformat(), "product_start_utc": start.isoformat(),
                "event_time_utc": event.isoformat(), "historical_side": award_side, "phase": phase,
                "phase_open_utc": opening.isoformat(), "window_start_utc": earliest.isoformat(),
                "awarded_quantity_mw": int(self._original_lots[i]) / 10, "row_capacity_mwh": int(depth) * LOT_MWH,
                "group_capacity_mwh": int(self._group_lots[group]) * LOT_MWH,
                "signed_mwh": signed, "price_eur_per_mwh": price, "cashflow_eur": signed * price,
            })
            self._retired.add(i)
            self._group_side[group] = bool(self._historical_buy[i])
            remaining -= taken
            if remaining == 0:
                break
        return fills
