"""A native prefix preserves the exact seeded execution and forecast input universes."""
from dataclasses import dataclass
from datetime import date, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from bess_pv_trading.simulation.xbid_market import XbidMarket
from scripts.xbid_prefix_inputs import (
    _verify_forecasts, pool_for_seed, rebind_market_checkpoint, validate_market_prefix,
)


def markets():
    first = date(2026, 7, 1)
    second = first + timedelta(days=1)
    product = pd.Timestamp("2026-07-01 14:15:00", tz="Europe/Rome")
    cutoff = product - pd.Timedelta(hours=2)
    rows = []
    for day in (0, 1):
        start = product + pd.Timedelta(days=day)
        for side, offer in (("buy", "one"), ("buy", "two"), ("sell", "mirror")):
            rows.append((start.value // 1000, (start - pd.Timedelta(hours=2, minutes=20)).value // 1000,
                         side, 81., .1, offer, f"source-{day}", 1, 1))
    frame = pd.DataFrame(rows, columns=["product_us", "event_us", "side", "price", "quantity", "offer_id",
                                        "source_id", "occurrence", "copies"])
    return XbidMarket(frame, first, second, 43), XbidMarket(frame.iloc[:3], first, first, 43), cutoff, product


def test_reseeded_native_prefix_preserves_random_draw_and_side_locks():
    old, new, cutoff, product = markets()
    proof = validate_market_prefix(old, new)
    source, target = pool_for_seed(old, 45), pool_for_seed(new, 45)
    source.match(cutoff, product, .025)
    saved = source.checkpoint()
    rebound = rebind_market_checkpoint(old, new, saved, seed=45, proof=proof)
    assert rebound["fingerprint"] != saved["fingerprint"]
    assert rebound["retired_indices"] == saved["retired_indices"]
    target.restore(rebound)
    assert target.available_lots(cutoff, product, "buy") == 0
    assert source.match(cutoff, product, .025) == target.match(cutoff, product, .025)
    assert new.checkpoint()["retired_indices"] == []
    with pytest.raises(ValueError, match="Incompatible"):
        rebind_market_checkpoint(old, new, saved, seed=44, proof=proof)
    with pytest.raises(ValueError, match="Invalid XBID retired legs"):
        rebind_market_checkpoint(old, new, {**saved, "retired_indices": [4]}, seed=45, proof=proof)
    with pytest.raises(ValueError, match="mirrored"):
        rebind_market_checkpoint(old, new, {**saved, "retired_indices": [0, 2]}, seed=45, proof=proof)


def test_correct_offsets_and_sizes_cannot_hide_changed_market_legs():
    old, new, _, _ = markets()
    new._lots = new._lots.copy()
    new._lots[1] += 1
    with pytest.raises(ValueError, match="_lots"):
        validate_market_prefix(old, new)


@dataclass
class Bundle:
    forecast_vintage: pd.Timestamp
    values: pd.DataFrame


def test_last_day_forecast_may_only_drop_rows_after_final_product():
    index = pd.date_range("2026-07-15 21:30", periods=4, freq="15min", tz="UTC")
    key = index[0].isoformat()
    values = pd.DataFrame({"pv_mw": [1., .5, 0., 0.]}, index=index)
    def provider(frame):
        return SimpleNamespace(_bundles={key: Bundle(index[0], frame)})
    old, target = provider(values), provider(values.iloc[:2].copy())
    assert _verify_forecasts(old, target, index[2]) == (1, 2, 1)
    target._bundles[key].values.iloc[-1, 0] = .6
    with pytest.raises(ValueError, match="weather/PV"):
        _verify_forecasts(old, target, index[2])
    with pytest.raises(ValueError, match="weather/PV"):
        _verify_forecasts(old, provider(values.iloc[:1]), index[2])
    with pytest.raises(ValueError, match="cutoffs"):
        _verify_forecasts(old, SimpleNamespace(_bundles={}), index[2])
