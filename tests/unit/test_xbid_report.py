"""Independent cross-ledger checks for the July XBID report."""

import copy
import importlib.util
from pathlib import Path

import duckdb
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("xbid_report", ROOT / "scripts/report_xbid_participation.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_previous_course_of_fills_updates_binding_position_before_each_order():
    product = "2026-07-15T12:00:00+00:00"
    times = ["2026-07-15T10:45:00+00:00","2026-07-15T11:00:00+00:00"]
    decisions = pd.DataFrame({"cutoff_utc":times, "has_plan":[True, True]})
    dispatch = pd.DataFrame({"interval_id":[*times, product], "start":[*times, product]})
    decisions = pd.concat([decisions, pd.DataFrame([{"cutoff_utc":product,"has_plan":False}])], ignore_index=True)
    auction = pd.DataFrame([{"interval_id":product,"quantity_mwh":1.,
                              "submission_time":"2026-07-14T09:45:00+00:00"}])
    request = pd.DataFrame({"cutoff_utc":times,"interval_id":[product]*2,"delivery_start_utc":[product]*2,
        "requested_mwh":[.2,.15],"desired_mwh":[.214,.164],"planned_grid_mwh":[1.214,1.214],
        "planned_curtailment_mwh":[0,0],"poi_headroom_mwh":[.286,.286],
        "recoverable_curtailment_mwh":[0,0],"residual_mwh":[.214,.164],"binding_position_mwh":[1.,1.05],
        "filled_mwh":[.05,0.],"available_mwh":[.05,0.]})
    fills = pd.DataFrame([{"cutoff_utc":times[0],"interval_id":product, "signed_mwh":.05}])
    config = {"xbid":{"horizon_minutes":120}, "plant":{"poi_export_mw":6.0}}
    report.check_requests(request,fills,decisions,dispatch,auction,config)
    request.loc[1,"binding_position_mwh"] = 1.2
    with pytest.raises(ValueError, match="Pre-decision"):
        report.check_requests(request,fills,decisions,dispatch,auction,config)


def test_fill_audit_accepts_exact_splits_but_rejects_reuse_mirrors_and_late_prints(tmp_path):
    prod, decision, event = "2026-07-15T12:00:00+00:00", "2026-07-15T11:00:00+00:00", "2026-07-15T10:45:00+00:00"
    fields = dict(product_start_utc=prod,event_time_utc=event,side="buy",quantity=.3,
                  offer_id="7",source_id="a",price_eur_per_mwh=100.,market="MI-XBID",product_code="20260715-H15-QH57-NORD")
    rows = [fields.copy(), fields.copy(), dict(fields,source_id="copy"), dict(fields,side="sell",offer_id="8")]
    source = pd.DataFrame(rows)
    for name in ["product_start_utc","event_time_utc"]:
        source[name] = pd.to_datetime(source[name], utc=True)
    db = tmp_path / "history.duckdb"
    with duckdb.connect(str(db)) as c:
        c.register("source_data",source)
        c.execute("create table xbid_accepted_offers as select * from source_data")
    fill = dict(cutoff_utc=decision, delivery_start_utc=prod,event_time_utc=event,
                row_id="0", historical_side="buy", price_eur_per_mwh=100.,
                signed_mwh=.05,cashflow_eur=5.,awarded_quantity_mw=.3,source_id="a",offer_id="7",
                occurrence=1,row_capacity_mwh=.075,group_capacity_mwh=.15)
    valid = [fill.copy(),dict(fill, row_id="1",occurrence=2)]
    report.check_source_fills(pd.DataFrame(valid),db)
    for change, pattern in [
        ({"row_id":"0"}, "used twice"), ({"occurrence":1},"occurrence was used twice"),
        ({"occurrence":3},"not present"), ({"signed_mwh":-.05,"historical_side":"sell","offer_id":"8"},"Both sides"),
        ({"event_time_utc":decision},"strictly historical"),
        ({"signed_mwh":.10},"exceeds original row budget")]:
        invalid = copy.deepcopy(valid)
        invalid[1].update(change)
        with pytest.raises(ValueError,match=pattern):
            report.check_source_fills(pd.DataFrame(invalid),db)
