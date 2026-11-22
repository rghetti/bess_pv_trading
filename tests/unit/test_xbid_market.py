"""Record-level accounting and Italian trading phases of the execution proxy."""
import json

import duckdb
import pandas as pd
import pytest

from bess_pv_trading.simulation.xbid_market import XbidMarket, market_phase


def rome(value):
    return pd.Timestamp(value, tz="Europe/Rome")


def make_pool(tmp_path):
    path = tmp_path / "awards.duckdb"
    with duckdb.connect(str(path)) as conn:
        conn.execute("create table source_file_days(kind varchar, file_day date)")
        conn.execute("insert into source_file_days values ('electricity', '2026-07-01')")
        conn.execute("""create table xbid_accepted_offers(
            delivery_day date, product_start_utc timestamptz, event_time_utc timestamptz,
            product_code varchar, market varchar, side varchar, price_eur_per_mwh double,
            quantity double, offer_id varchar, source_id varchar)""")
        # Two identical same-source legs and another partial award of order A, plus a mirror.
        rows = [
            ("11:00:00", "buy", -10, 1.2, "A"),
            ("11:00:00", "buy", -10, 1.2, "A"),
            ("11:00:00", "sell", -10, 1.2, "B"),
            ("11:35:00", "buy", 42, 0.9, "A"),
            ("10:59:59", "buy", 100, 3.0, "too old"),
            ("12:00:00", "buy", 99, 2.0, "current"),
            ("12:01:00", "sell", 77, 0.2, "future"),
            ("09:35:00", "sell", 82, 1.0, "earlier phase"),
        ]
        for clock, side, price, mw, offer in rows:
            conn.execute("""insert into xbid_accepted_offers
                values ('2026-07-01','2026-07-01 14:15:00+02', ?, '20260701-H15-QH58-NORD',
                        'MI-XBID', ?, ?, ?, ?, 'sample.zip')""",
                         [f"2026-07-01 {clock}+02", side, price, mw, offer])
        conn.execute("""insert into xbid_accepted_offers
            select delivery_day, product_start_utc, event_time_utc, product_code, market, side,
                   price_eur_per_mwh, quantity, offer_id, 'archive_copy.zip'
            from xbid_accepted_offers where offer_id = 'A' and price_eur_per_mwh = -10 limit 1""")
    return XbidMarket.from_database(path, "2026-07-01", "2026-07-01", 11)


def test_duplicate_partial_mirror_and_time_boundaries(tmp_path):
    pool = make_pool(tmp_path)
    t, product = rome("2026-07-01 12:00"), rome("2026-07-01 14:15")
    assert pool.provenance["raw_legs"] == 9
    assert pool.provenance["distinct_legs"] == 8
    assert pool.provenance["distinct_economic_rows"] == 7
    assert pool.available_mwh(t, product, "sell") == pytest.approx(0.825)
    assert pool.available_mwh(t, product, "buy") == pytest.approx(.30)
    fills = pool.match(t, product, 1)
    assert {r["offer_id"] for r in fills} == {"A"}
    assert len({r["row_id"] for r in fills}) == 3
    assert sorted(r["occurrence"] for r in fills if r["price_eur_per_mwh"] == -10) == [1, 2]
    assert sum(r["signed_mwh"] for r in fills) == pytest.approx(.825)
    assert sum(r["cashflow_eur"] for r in fills) == pytest.approx(-.6*10+.225*42)
    assert pool.match(t, product, -1) == []
    assert pool.match(t, product, 1) == []
    assert pool.available_mwh(t + pd.Timedelta(minutes=2), product, "sell") == pytest.approx(.5)
    assert pool.available_mwh(t + pd.Timedelta(minutes=2), product, "buy") == pytest.approx(.05)
    assert pool.available_mwh(rome("2026-07-01 10:31"), product, "buy") == 0


def test_partial_retires_entire_record_and_rounds_down(tmp_path):
    pool = make_pool(tmp_path)
    t, p = rome("2026-07-01 12:00"), rome("2026-07-01 14:15")
    assert pool.match(t, p, .024) == []
    fill = pool.match(t, p, -.043)[0]
    assert fill["row_capacity_mwh"] == pytest.approx(.3)
    assert fill["signed_mwh"] == -.025
    assert fill["historical_side"] == "sell"
    assert fill["cashflow_eur"] == .25
    assert pool.available_mwh(t, p, "buy") == 0
    assert pool.available_mwh(t, p, "sell") == pytest.approx(.225)
    assert pool.match(rome("2026-07-01 13:45"), p, .1) == []


def test_price_ladder_matches_best_price_age_decay_and_reservation(tmp_path):
    pool = make_pool(tmp_path)
    pool.configure_execution(price_priority=True, linear_depth_decay=True)
    cutoff, product = rome("2026-07-01 11:45"), rome("2026-07-01 14:15")
    assert pool.price_ladder(cutoff, product, "sell") == ((100.0, 7), (42.0, 7), (-10.0, 6))
    copy = pool.fork()
    copy.configure_execution(price_priority=True, linear_depth_decay=True)
    assert copy.fingerprint == pool.fingerprint
    assert pool.price_ladder(cutoff, product, "sell", max_lots=9) == ((100.0, 7), (42.0, 2))
    fills = pool.match(cutoff, product, 0.3, reservation_price=45.0)
    assert [fill["price_eur_per_mwh"] for fill in fills] == [100.0]
    assert fills[0]["signed_mwh"] == pytest.approx(0.175)
    assert pool.price_ladder(cutoff, product, "sell") == ((42.0, 7), (-10.0, 6))


def test_checkpoint_and_seeded_fork(tmp_path):
    pool = make_pool(tmp_path)
    t, p = rome("2026-07-01 12:00"), rome("2026-07-01 14:15")
    other = pool.fork()
    assert other.match(t, p, .1) == pool.match(t, p, .1)
    restored = pool.fork()
    restored.restore(json.loads(json.dumps(pool.checkpoint())))
    assert restored.match(t, p, 1) == pool.match(t, p, 1)
    assert other.available_mwh(t, p, "sell") > 0
    with pytest.raises(ValueError, match="Incompatible"):
        restored.restore({**pool.checkpoint(), "fingerprint": "other"})
    bad = pool.checkpoint()
    bad["retired_indices"] += bad["retired_indices"]
    with pytest.raises(ValueError, match="Invalid"):
        restored.restore(bad)


def test_morning_products_and_phase_reopen(tmp_path):
    pool = make_pool(tmp_path)
    morning, afternoon = rome("2026-07-01 11:45"), rome("2026-07-01 12:00")
    assert pool.open_products(rome("2026-07-01 09:40"), [morning, afternoon]) == [morning]
    assert pool.open_products(rome("2026-07-01 10:30"), [morning, afternoon]) == [morning, afternoon]
    assert not pool.open_products(rome("2026-07-01 11:30"), [morning, afternoon])
    assert market_phase(rome("2026-06-30 15:30"), morning)[0] == "I"
    assert market_phase(rome("2026-06-30 21:40"), morning) is None
    assert market_phase(rome("2026-06-30 22:30"), morning)[0] == "II"
    assert market_phase(rome("2026-01-14 10:00"), rome("2026-01-14 10:30")) is None
    assert market_phase(rome("2026-01-14 10:00"), rome("2026-01-14 10:45"))[0] == "II"
    assert market_phase(rome("2026-01-31 13:00"), rome("2026-01-31 16:00")) is None
    # The repeated 02:30 delivery instants in October have different UTC gates.
    first = pd.Timestamp("2026-10-25 02:30:00+02:00")
    second = pd.Timestamp("2026-10-25 02:30:00+01:00")
    assert market_phase(first, first) is None
    assert market_phase(first, second)[0] == "II"
