"""Regressions for market calendar changes and matched aggregation beyond one July table."""
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import report_xbid_multiperiod as portfolio
from scripts.report_xbid_participation import ZONE, check_market_prices, open_session


@pytest.mark.parametrize("cutoff,product,active,phase_start", [
    ("2026-01-14 09:45", "2026-01-14 10:30", False, None),
    ("2026-01-14 10:00", "2026-01-14 10:45", True, "2026-01-13 22:30"),
    ("2026-01-14 10:15", "2026-01-14 10:45", False, None),
    ("2026-01-31 12:45", "2026-01-31 15:00", True, "2026-01-31 10:30"),
    ("2026-01-31 13:00", "2026-01-31 15:00", False, None),
    ("2026-03-29 09:45", "2026-03-29 12:00", False, None),
    ("2026-03-29 10:30", "2026-03-29 12:00", True, "2026-03-29 10:30"),
    ("2026-03-28 22:30", "2026-03-29 07:00", True, "2026-03-28 22:30"),
    ("2026-10-24 15:30", "2026-10-25 09:00", True, "2026-10-24 15:30"),
    ("2026-10-25 09:45", "2026-10-25 12:00", False, None),
    ("2026-10-25 10:30", "2026-10-25 13:00", True, "2026-10-25 10:30"),
])
def test_reconstruct_historical_italian_wall_clock_and_gate(cutoff, product, active, phase_start):
    def as_utc(value):
        return pd.Series([pd.Timestamp(value, tz=ZONE).tz_convert("UTC")])
    flag, opening = open_session(as_utc(cutoff), as_utc(product))
    assert bool(flag[0]) == active
    if active:
        assert opening[0] == as_utc(phase_start)[0]


def test_native_hourly_da_prices_expand_only_inside_each_hour(tmp_path):
    grid = pd.date_range("2025-09-30 22:00", periods=16, freq="15min", tz=ZONE).tz_convert("UTC")
    starts = grid[[0, 4, *range(8, 16)]]
    prices = pd.DataFrame({"provider":"gme", "dataset":"day_ahead_prices", "zone":"NORD", "unit":"EUR/MWh",
                           "product_start":starts, "value":range(100, 100 + len(starts))})
    terna = pd.DataFrame({"provider":"terna", "dataset":"imbalance_prices", "zone":"NORD", "unit":"EUR/MWh",
                          "product_start":grid, "value":5.})
    raw = pd.concat([prices, terna])
    database = tmp_path / "historical.duckdb"
    with duckdb.connect(str(database)) as db:
        db.register("rows", raw)
        db.execute("create table current_api_records as select * from rows")
    config = {"_project_root":str(tmp_path), "settlement":{"database_path":str(database)},
              "gme_oracle_experiment":{"price_database":str(database), "participating_auctions":["DA"],
                                       "auction_datasets":{"DA":{"dataset":"day_ahead_prices"}}}}
    dispatch = pd.DataFrame({"start":grid, "end":grid + pd.Timedelta(minutes=15), "imbalance_price_eur_mwh":5.})
    auctions = pd.DataFrame({"auction":"DA","interval_id":grid,
                             "price_eur_per_mwh":[100]*4 + [101]*4 + list(range(102,110))})
    check_market_prices(config, dispatch, auctions)
    with duckdb.connect(str(database)) as db:
        db.execute("delete from current_api_records where provider='gme' and value=101")
    with pytest.raises(ValueError, match="Missing or duplicated binding DA"):
        check_market_prices(config, dispatch, auctions)


def test_period_ratios_matched_controls_and_partial_calendar_years():
    data = []
    for date, pv in (("2025-12-31", 0.), ("2026-01-01", 8.), ("2026-01-02", 2.)):
        for arm, gain in (("da_only", 0), ("da_xbid_43", 2), ("all_auctions", 20), ("all_auctions_xbid_43", 17)):
            data.append(dict(farm=345, arm=arm, delivery_day=date, net_profit_eur=100+gain, auction_cash_eur=120.,
                             xbid_cash_eur=gain, imbalance_cash_eur=-20., fees_eur=0., wear_eur=0., pv_mwh=pv,
                             abs_imbalance_mwh=1., curtailment_mwh=.2, throughput_mwh=2., actual_internal_efc=.8,
                             actual_efc=1., closing_soc_pct=50. if date.endswith("02") else 75.,
                             filled_mwh=0., requested_mwh=0.))
    days = pd.DataFrame(data)
    y = portfolio.period_metrics(days, "year").set_index(["period","arm"])
    assert np.isnan(y.loc[("2025","da_only"),"abs_imbalance_pct_pv"])
    values = y.loc[("2026","all_auctions_xbid_43")]
    assert values.matched_control == "all_auctions" and values.seed == 43
    assert (values.first_day,values.last_day,values.days_observed) == ("2026-01-01","2026-01-02",2)
    assert values.delta_net_profit_eur == -6.
    assert values.abs_imbalance_pct_pv == 20.
    assert values.curtailment_pct_pv == 4.
    assert values.actual_internal_efc == 1.6 and values.terminal_soc_pct == 50.
    whole = portfolio.period_metrics(days, "window").set_index("arm")
    assert whole.loc["da_xbid_43","delta_net_profit_eur"] == 6.
    incomplete = days.loc[~(days.arm.eq("da_only") & days.delivery_day.eq("2026-01-02"))]
    with pytest.raises(ValueError,match="Unmatched period"):
        portfolio.period_metrics(incomplete, "month")


def test_missing_declared_farm_is_not_published_as_complete(tmp_path):
    import json
    (tmp_path / "manifest.json").write_text(json.dumps({"start_date":"2026-11-01", "end_date":"2026-11-01",
        "days":["2026-11-01"], "farms":[1,910], "cases":["da_only"], "completed":["farm_1/da_only"]}))
    with pytest.raises(ValueError, match="incomplete trajectory inventory"):
        portfolio.report(tmp_path)
    assert not (tmp_path / "report/audit.json").exists()


def test_entire_range_with_cancelled_ida3_has_no_overlay_column_or_product():
    from scripts.report_xbid_participation import KEY, check_ida3_evidence

    q = "2026-07-13T10:00:00Z"
    cut = "2026-07-12T19:45:00Z"
    booked = pd.DataFrame({"interval_id":[q], "auction":["IDA2"], "submission_time":[cut]})
    snapshots = pd.DataFrame({"interval_id":[q], "auction":["IDA2"], "optimizer_cutoff_utc":[cut]})
    decisions = pd.DataFrame({"cutoff_utc":[cut], "horizon_start_utc":[q],
                              "horizon_end_utc":["2026-07-13T10:15:00Z"]})
    for key in ("products", "signed_mwh", "gross_mwh"):
        decisions["provisional_ida3_" + key] = 0
        decisions["tradable_provisional_ida3_" + key] = 0
    marks = pd.DataFrame(columns=[*KEY, "delivery_start_utc", "provisional_ida3_mwh",
                                  "provisional_ida3_source_cutoff_utc", "provisional_ida3_source_auction"])
    _, result = check_ida3_evidence(snapshots, booked, decisions, pd.DataFrame(columns=KEY), marks)
    assert result["active_decisions"] == result["eligible_tradable_pairs"] == 0
