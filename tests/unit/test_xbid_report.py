"""Independent cross-ledger checks for the July XBID report."""

import copy
import importlib.util
import json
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
    auction = pd.DataFrame([{"auction":"DA","interval_id":product,"quantity_mwh":1.,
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


@pytest.mark.parametrize("arms", [report.ARMS, report.ALL_AUCTION_ARMS])
def test_full_report_checks_pinned_auctions_and_interval_cash(tmp_path, arms):
    import hashlib
    import numpy as np

    times = pd.date_range("2026-07-01", periods=96, freq="15min", tz="Europe/Rome").tz_convert("UTC")
    ids = [i.isoformat() for i in times]
    side = pd.Series(0., index=range(96))
    dispatch = pd.DataFrame({"start":ids,"interval_id":ids,"end":times+pd.Timedelta(minutes=15),
        "delivery_day":"2026-07-01","duration_hours":.25,"energy_start_mwh":2.5,"energy_end_mwh":2.5,
        "charge_mw":side,"discharge_mw":side,"curtailment_mw":side,"pv_ac_mw":1.,"pv_injection_mw":1.,
        "grid_mw":1.,"throughput_mwh":side,"degradation_eur":side,"net_position_mwh":.25,
        "grid_target_mw":1.,"auction_revenue_eur":25.,"net_profit_eur":25.,
        "transaction_fee_eur":side,"imbalance_mwh":side,"imbalance_price_eur_mwh":42.,
        "imbalance_cashflow_eur":side,"imbalance_penalty_eur":side,"import_fee_eur":side})
    # A round trip returns the battery to its initial energy while AC and internal EFC differ.
    dispatch.loc[0, ["charge_mw", "pv_ac_mw", "pv_injection_mw", "energy_end_mwh"]] = [1., 2., 2., 2.7375]
    dispatch.loc[1, ["discharge_mw", "pv_ac_mw", "pv_injection_mw", "energy_start_mwh"]] = [.9025, .0975, .0975, 2.7375]
    dispatch["throughput_mwh"] = .25 * (dispatch.charge_mw + dispatch.discharge_mw)
    dispatch["degradation_eur"] = dispatch.throughput_mwh
    dispatch["net_profit_eur"] -= dispatch.degradation_eur
    prices = {"DA":"day_ahead_prices","IDA1":"ida1_prices","IDA2":"ida2_prices","IDA3":"ida3_prices"}
    quotes = []
    for dataset in [*prices.values(),"imbalance_prices"]:
        for t in (times[48:] if dataset=="ida3_prices" else times):
            quotes.append({"dataset":dataset,"zone":"NORD","unit":"EUR/MWh","product_start":t,
                           "provider":"terna" if dataset=="imbalance_prices" else "gme",
                           "value":42. if dataset=="imbalance_prices" else 100.})
    quotes = pd.DataFrame(quotes)
    db = tmp_path / "market.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.register("p", quotes)
        conn.execute("create table current_api_records as select * from p")
    (tmp_path/"arm_configs").mkdir()
    (tmp_path/"preflight.json").write_text(json.dumps({"xbid_market":{"records_sha256":"test"}}))
    issues = {"DA":"2026-06-30T09:45:00Z","IDA1":"2026-06-30T12:45:00Z",
              "IDA2":"2026-06-30T19:45:00Z","IDA3":"2026-07-01T07:45:00Z"}
    curve_rows = []
    for gate in prices:
        for target in prices:
            if list(prices).index(target) >= list(prices).index(gate):
                curve_rows.append(dict(delivery_day=pd.Timestamp("2026-07-01").date(),decision_gate=gate,
                    target_auction=target,decision_at_utc=pd.Timestamp(issues[gate]),
                    request_sha256=f"request-{gate}-{target}",run_identity="fixture"))
    curves = pd.DataFrame(curve_rows)
    chronos = tmp_path/"forecast.duckdb"
    with duckdb.connect(str(chronos)) as conn:
        conn.register("f",curves)
        conn.execute("create table forecasts as select * from f")
        conn.execute("create table metadata(document json)")
        conn.execute("insert into metadata values (?)",[json.dumps({"status":"complete","model":"chronos2","labels_included":False})])
    sha = hashlib.sha256(chronos.read_bytes()).hexdigest()
    chronos.with_suffix(".manifest.json").write_text(json.dumps({"sha256":sha}))
    (tmp_path/"json").mkdir()
    (tmp_path/"json/input_provenance.json").write_text(json.dumps({"energy_price_forecasts":
        {"kind":"chronos2_gate_database","forecast_is_oracle":False,"point":"median_0.5","sha256":sha}}))
    for arm in arms:
        dst = tmp_path/"runs"/arm
        csv = dst/"csv"
        csv.mkdir(parents=True)
        (dst/"json").mkdir()
        (dst/"json"/"manifest.json").write_text('{"status":"complete"}')
        config = {"_project_root":str(tmp_path), "battery":{"capacity_mwh":5.,"max_power_mw":2.5,
            "efficiency_convention":"combined","combined_charge_efficiency":.95,"combined_discharge_efficiency":.95,
            "soc_min_percent":7,"soc_max_percent":93,"self_discharge_per_hour":0},
            "plant":{"poi_export_mw":6.,"poi_import_mw":6.}, "state":{"initial_soc_percent":50},
            "continuous_optimization":{"start_date":"2026-07-01","end_date":"2026-07-01"},
            "execution":{}, "degradation":{"model":"throughput","cost_eur_per_mwh_throughput":1.},
            "gme_oracle_experiment":{"price_database":str(db),"participating_auctions":list(prices) if arm.startswith("all_auctions") else ["DA"],
                                   "auction_datasets":{k:{"dataset":v} for k,v in prices.items()}},
            "settlement":{"database_path":str(db)}, "trading":{"grid_import_fee_eur_per_mwh":0},
            "energy_price_forecast":{"chronos_database":str(chronos)}}
        df = dispatch.copy()
        aq = []
        participating = config["gme_oracle_experiment"]["participating_auctions"]
        attempts = []
        for venue in participating:
            market_data = {}
            for target in participating:
                if list(prices).index(target) < list(prices).index(venue):
                    market_data[target] = {"source":"published_actual_clearing_price"}
                else:
                    market_data[target] = dict(source="chronos2_gate_database",decision_gate=venue,
                        forecast_decision_at_utc=issues[venue],database_sha256=sha,run_identity="fixture",
                        request_sha256=f"request-{venue}-{target}")
            attempts.append(dict(delivery_day="2026-07-01",current_auction=venue,cutoff_utc=issues[venue],
                auction_price_information="causal_point_forecast",price_forecast_cutoff_utc=issues[venue],
                auction_price_forecasts=market_data))
            for k in range(48 if venue=="IDA3" else 0,96):
                qty = .25 if venue=="DA" else 0.
                aq.append({"trade_id":f"{venue}-{k}","auction":venue,"delivery_day":"2026-07-01","interval_id":ids[k],"quantity_mwh":qty,
                           "price_eur_per_mwh":100.,"cashflow_eur":100*qty,"transaction_fee_eur":0.,
                           "submission_time":issues[venue],"publication_time":(pd.Timestamp(issues[venue])+pd.Timedelta(minutes=45)).isoformat()})
        (dst/"json/optimization_attempts.json").write_text(json.dumps(attempts))
        pd.DataFrame(aq).to_csv(csv/"accepted_trades.csv",index=False)
        if "xbid" in arm:
            config["xbid"] = {"seed":int(arm[-2:]),"database":str(db),"horizon_minutes":120}
            (dst/"json"/"xbid_market.json").write_text(json.dumps({"seed":int(arm[-2:]),"records_sha256":"test"}))
            df["auction_position_mwh"]=.25
            for field in ("xbid_position_mwh","xbid_cashflow_eur","xbid_fee_eur"):
                df[field]=0.
            pd.DataFrame(columns=["cutoff_utc","interval_id","delivery_start_utc","requested_mwh","filled_mwh"]).to_csv(csv/"xbid_requests.csv",index=False)
            pd.DataFrame(columns=["trade_id","cutoff_utc","signed_mwh","interval_id","price_eur_per_mwh","cashflow_eur","transaction_fee_eur"]).to_csv(csv/"xbid_fills.csv",index=False)
            pd.DataFrame({"cutoff_utc":ids,"status":"no_open_products","has_plan":False,
                "horizon_start_utc":None,"horizon_end_utc":None}).to_csv(csv/"xbid_decisions.csv",index=False)
            if arm in report.ALL_AUCTION_ARMS:
                pd.DataFrame({"interval_id":ids,"auction":"IDA2","planned_trade_IDA3_mwh":0.,
                    "optimizer_cutoff_utc":issues["IDA2"]}).to_csv(csv/"expected_dispatch_plans.csv",index=False)
                pd.DataFrame(columns=["cutoff_utc","interval_id","delivery_start_utc","provisional_ida3_mwh",
                    "provisional_ida3_source_cutoff_utc","provisional_ida3_source_auction"]).to_csv(csv/"xbid_provisional_ida3.csv",index=False)
        (tmp_path/"arm_configs"/(arm+".json")).write_text(json.dumps(config))
        df.to_csv(csv/"realized_dispatch.csv",index=False)
        pd.DataFrame([{"delivery_day":"2026-07-01","net_profit_eur":dispatch.net_profit_eur.sum(),"auction_revenue_eur":2400.,
                       "imbalance_cashflow_eur":0.,"absolute_imbalance_mwh":0.,
                       "pv_realized_energy_mwh":dispatch.pv_ac_mw.sum()*.25,"curtailment_mwh":0.}]).to_csv(csv/"daily_kpis.csv",index=False)
    result = report.report(tmp_path)
    assert result["status"]=="passed"
    assert result["chronos_common_inputs"]["identical_da_requests"] == 1
    assert result["arms"]["all_auctions"]["chronos"]["verified_chronos_curves"] == 10
    assert result["arms"]["all_auctions"]["chronos"]["already_published_curves"] == 6
    summary = pd.read_csv(tmp_path/"monthly_metrics.csv")
    assert np.allclose(summary.net_profit_eur, 2400. - .475625)
    assert np.allclose(summary.terminal_soc_pct, 50.)
    assert np.allclose(summary[["unfilled_mwh","xbid_buy_cash_eur","xbid_sell_cash_eur"]], 0.)
    for frame in (summary, pd.read_csv(tmp_path/"daily_metrics.csv")):
        assert np.allclose(frame.actual_efc, .475625/10)
        assert np.allclose(frame.actual_internal_efc, .475/10)
    assert set(summary.arm) == set(arms)
    assert (tmp_path/"summary.md").is_file()
    assert report.DISPLAY[arms[0]]+" is the matched comparison" in (tmp_path/"summary.md").read_text()
    if arms == report.ALL_AUCTION_ARMS:
        assert result["chronos_common_inputs"]["identical_gate_target_requests"] == 10
        assert result["arms"][arms[1]]["ida3_planning"]["eligible_tradable_pairs"] == 0
        assert "Provisional IDA3 commitments" in (tmp_path/"summary.md").read_text()
    assert (tmp_path/"daily_comparison.png").stat().st_size > 0
    bad_daily = tmp_path/"runs"/arms[0]/"csv"/"realized_dispatch.csv"
    bad = pd.read_csv(bad_daily)
    bad.loc[2,"imbalance_price_eur_mwh"]=43.
    bad.to_csv(bad_daily,index=False)
    with pytest.raises(ValueError,match="pinned Terna"):
        report.audit_arm(tmp_path,arms[0])
    bad_attempts = tmp_path/"runs"/arms[-2]/"json/optimization_attempts.json"
    active = json.loads(bad_attempts.read_text())
    active[0]["auction_price_forecasts"]["DA"]["request_sha256"]="wrong-forecast"
    bad_attempts.write_text(json.dumps(active))
    with pytest.raises(ValueError,match="gate-specific Chronos"):
        report.audit_arm(tmp_path,arms[-2])


def test_fee_audit_recomputes_marginal_crossings_and_submission_month_volume():
    trades = pd.DataFrame({
        "trade_id":["b","a","c"],"submission_time":["2026-07-02T00:00:00+02:00",
            "2026-07-01T00:00:00+02:00","2026-08-01T00:00:00+02:00"],
        "quantity_mwh":[-6.,4.,-8.],"transaction_month":["2026-07","2026-07","2026-08"],
        "tariff_version":["v"]*3,"monthly_volume_before_mwh":[12.,8.,0.],
        "monthly_volume_after_mwh":[18.,12.,8.],"transaction_fee_eur":[1.8,.4,0.]})
    settings = {"mode":"gme_real","timezone":"Europe/Rome","initial_state":{"monthly_volume_mwh":{"2026-07":8}},
        "tariffs":[{"version":"v","valid_from":"2026-01-01","valid_to":"2026-12-31",
                    "thresholds_mwh":[10,15],"marginal_eur_per_mwh":[0,.2,.4]}]}
    report.check_fee_schedule(trades,settings)
    trades.loc[0,"transaction_fee_eur"] = 1.2
    with pytest.raises(ValueError,match="marginal tariff"):
        report.check_fee_schedule(trades,settings)


def test_reused_control_receipt_detects_stale_source_file(tmp_path):
    arm = "all_auctions"
    origin, target = tmp_path/"original", tmp_path/"matched"
    config = {"farm_id":910}
    receipt = {"arm":arm,"source_run":origin.name,"source_git_revision":"44b5852",
               "input_fingerprint":"inputs","config_fingerprint":report._configuration_fingerprint(config)}
    for root in (origin, target):
        folder = root/"runs"/arm/"json"
        folder.mkdir(parents=True)
        (root/"arm_configs").mkdir()
        (root/"arm_configs"/f"{arm}.json").write_text(json.dumps(config))
        (root/"prepared.pkl").write_bytes(b"shared preparation")
        receipt["prepared_sha256"] = report.file_sha256(root/"prepared.pkl")
        preflight = {k:receipt[k] for k in ("input_fingerprint","prepared_sha256")}
        (root/"preflight.json").write_text(json.dumps(preflight))
        (root/"manifest.json").write_text(json.dumps({"git_revision":receipt["source_git_revision"],
            "status":"complete","completed":[arm],"identity":{"inputs":"inputs"}}))
        for filename in ("replay_identity.json","manifest.json"):
            (folder/filename).write_text(json.dumps({k:receipt[k] for k in ("input_fingerprint","config_fingerprint")}))
        (folder/"checked.txt").write_text("original")
    receipt["files_sha256"] = {"json/"+p.name:report.file_sha256(p) for p in folder.iterdir()}
    (target/"reused_control.json").write_text(json.dumps(receipt))
    assert report.verify_reused_control(target,arm)["verified_file_count"] == 3
    (origin/"runs"/arm/"json/checked.txt").write_text("modified")
    with pytest.raises(ValueError, match="Reused control file checksum mismatch"):
        report.verify_reused_control(target,arm)


def test_auction_cycle_budget_uses_only_observed_and_projected_prefix():
    times = pd.date_range("2026-07-01", periods=96, freq="15min", tz="Europe/Rome").tz_convert("UTC")
    dispatch = pd.DataFrame({"start":times,"throughput_mwh":[.4]*40+[.5]*56})
    plans = pd.DataFrame({"delivery_day":"2026-07-01","auction":"IDA3","interval_start_utc":times[48:],
        "interval_end_utc":times[48:]+pd.Timedelta(minutes=15),"charge_mw":.25,"discharge_mw":0.})
    prefix = [{"start":t.isoformat(),"end":(t+pd.Timedelta(minutes=15)).isoformat(),
               "charge_mw":0.5,"discharge_mw":0.} for t in times[40:48]]
    solves = [{"delivery_day":"2026-07-01","current_auction":"IDA3","locked_prefix_projection":prefix}]
    battery = {"capacity_mwh":5.,"daily_cycle_limit_efc":2}
    result, skipped = report.check_auction_plans(plans,solves,dispatch,battery,1e-6)
    assert result[0]["remaining_mwh"] == pytest.approx(3.)
    assert result[0]["planned_mwh"] == pytest.approx(3.)
    assert skipped == 0
    plans.loc[0,"charge_mw"] += 0.01
    with pytest.raises(ValueError,match="Auction cycle budget exceeded"):
        report.check_auction_plans(plans,solves,dispatch,battery,1e-6)


def test_pending_ida3_is_scoped_to_source_book_before_submission_in_whole_horizon():
    import numpy as np
    q = "2026-07-14T10:00:00Z"
    cancelled_q = "2026-07-13T10:00:00Z"
    second = "2026-07-13T19:45:00Z"
    third = "2026-07-14T07:45:00Z"
    cuts = ["2026-07-13T19:30:00Z",second,"2026-07-14T07:30:00Z",third]
    d = pd.DataFrame({"cutoff_utc":cuts,"horizon_start_utc":pd.to_datetime(cuts)+pd.Timedelta(minutes=15),
        "horizon_end_utc":"2026-07-14T10:15:00Z","provisional_ida3_products":[0,1,1,0],
        "provisional_ida3_source_cutoffs_utc":[None,pd.Timestamp(second).isoformat(),pd.Timestamp(second).isoformat(), None],
        "provisional_ida3_signed_mwh":[0,-.25,-.25,0],"provisional_ida3_gross_mwh":[0,.25,.25,0],
        "tradable_provisional_ida3_products":0,"tradable_provisional_ida3_signed_mwh":0.,
        "tradable_provisional_ida3_gross_mwh":0.})
    trades = pd.DataFrame([{"interval_id":q,"auction":"IDA2","submission_time":second},
        {"interval_id":q,"auction":"IDA3","submission_time":third},
        {"interval_id":cancelled_q,"auction":"IDA2","submission_time":"2026-07-12T19:45:00Z"}])
    snapshots = pd.DataFrame({"interval_id":[q,cancelled_q],"auction":"IDA2",
        "optimizer_cutoff_utc":[second,"2026-07-12T19:45:00Z"],"planned_trade_IDA3_mwh":[-.25,np.nan]})
    marks = pd.DataFrame({"cutoff_utc":cuts[1:3],"interval_id":q,"delivery_start_utc":q,
        "provisional_ida3_mwh":-.25,"provisional_ida3_source_auction":"IDA2",
        "provisional_ida3_source_cutoff_utc":second})
    requests = pd.DataFrame(columns=report.KEY)
    _, info = report.check_ida3_evidence(snapshots,trades,d,requests,marks)
    assert info["active_decisions"] == 2
    assert info["distinct_eligible_delivery_products"] == 1
    assert info["gross_mwh_across_decision_product_pairs"] == .5
    assert info["eligible_tradable_pairs"] == 0
    bad = pd.concat([marks,marks.iloc[[0]].assign(cutoff_utc=third)],ignore_index=True)
    with pytest.raises(ValueError, match="Incorrect set of provisional"):
        report.check_ida3_evidence(snapshots,trades,d,requests,bad)
    # A longer execution horizon includes the 12:00 local product at 09:30, before the session suspension.
    long_window = d.assign(has_plan=False)
    long_window.loc[2, ["tradable_provisional_ida3_products", "tradable_provisional_ida3_signed_mwh",
                        "tradable_provisional_ida3_gross_mwh"]] = [1,-.25,.25]
    _, info = report.check_ida3_evidence(snapshots,trades,long_window,requests,marks, horizon_minutes=180)
    assert info["eligible_tradable_pairs"] == 1


def test_binding_uses_submitted_auction_at_cutoff_and_planning_adds_only_eligible_snapshot():
    q = "2026-07-15T12:00:00Z"
    t = "2026-07-15T11:00:00Z"
    ids = [t,q]
    dispatch = pd.DataFrame({"interval_id":ids,"start":ids})
    decisions = pd.DataFrame({"cutoff_utc":ids,"has_plan":[True,False]})
    auction = pd.DataFrame({"auction":["DA","IDA1","IDA2","IDA3"],"quantity_mwh":[.4,-.1,.15,-.9],
        "interval_id":q,"submission_time":["2026-07-14T09:45:00Z","2026-07-14T12:45:00Z",t,"2026-07-15T11:15:00Z"]})
    request = pd.DataFrame([{"cutoff_utc":t,"interval_id":q,"delivery_start_utc":q,"binding_position_mwh":.45,
        "provisional_ida3_mwh":-.2,"provisional_ida3_source_auction":"IDA2","provisional_ida3_source_cutoff_utc":t,
        "planning_position_mwh":.25,"planned_grid_mwh":.3,"poi_headroom_mwh":.2,"planned_curtailment_mwh":.1,
        "recoverable_curtailment_mwh":.1,"residual_mwh":.05,"desired_mwh":.15,"binding_limited_desired_mwh":.05,
        "requested_mwh":.05,"filled_mwh":0.,"available_mwh":0.}])
    overlay = request.assign(cutoff_utc=report.utc(request.cutoff_utc)).set_index(report.KEY)
    config = {"xbid":{"horizon_minutes":120},"plant":{"poi_export_mw":2,"poi_import_mw":2}}
    report.check_requests(request,pd.DataFrame(),decisions,dispatch,auction,config,overlay)
    request.loc[0,"binding_position_mwh"]= -.45
    with pytest.raises(ValueError,match="Pre-decision"):
        report.check_requests(request,pd.DataFrame(),decisions,dispatch,auction,config,overlay)


def test_solved_short_horizon_accepts_an_empty_provisional_ida3_source():
    delivery = "2026-07-14T10:00:00Z"
    ida2 = "2026-07-13T19:45:00Z"
    ida3 = "2026-07-14T07:45:00Z"
    cutoff = "2026-07-14T07:30:00Z"
    plans = pd.DataFrame([dict(auction="IDA2", interval_id=delivery, optimizer_cutoff_utc=ida2,
                               planned_trade_IDA3_mwh=.25)])
    auctions = pd.DataFrame([dict(interval_id=delivery, auction=venue, submission_time=time)
                             for venue, time in (("IDA2", ida2), ("IDA3", ida3))])
    decisions = pd.DataFrame([dict(cutoff_utc=cutoff, has_plan=True,
        horizon_start_utc="2026-07-14T07:45:00Z", horizon_end_utc="2026-07-14T09:45:00Z",
        provisional_ida3_products=0, provisional_ida3_source_cutoffs_utc=None,
        provisional_ida3_signed_mwh=0., provisional_ida3_gross_mwh=0., tradable_provisional_ida3_products=0,
        tradable_provisional_ida3_signed_mwh=0., tradable_provisional_ida3_gross_mwh=0.)])
    marks = pd.DataFrame(columns=[*report.KEY, "delivery_start_utc", "provisional_ida3_mwh",
                                  "provisional_ida3_source_auction", "provisional_ida3_source_cutoff_utc"])
    requests = pd.DataFrame(columns=report.KEY)
    _, metrics = report.check_ida3_evidence(plans, auctions, decisions, requests, marks)
    assert metrics["eligible_decision_product_pairs"] == 0
    decisions.loc[0, "provisional_ida3_source_cutoffs_utc"] = ida2
    with pytest.raises(ValueError, match="wrong provisional source"):
        report.check_ida3_evidence(plans, auctions, decisions, requests, marks)


def test_short_horizon_inventory_audit_reconstructs_internal_boundary_from_local_calendar():
    import numpy as np

    zone = "Europe/Rome"
    at = lambda local: pd.Timestamp(local, tz=zone).tz_convert("UTC")
    step = pd.Timedelta(minutes=15)
    final = at("2026-07-17 00:00")
    cuts = [at(f"2026-07-15 {hour}") for hour in ("13:00", "21:45", "22:00", "22:30", "23:45")]
    cuts.extend([at("2026-07-16 23:00"), at("2026-07-16 23:15")])
    config = {"xbid":{"horizon_minutes":120, "planning_horizon_policy":"trading_window",
                       "terminal_soc_policy":"midnight_in_trading_window"},
              "battery":{"capacity_mwh":5}, "realtime_mpc":{"terminal_soc_target_percent":40.,
                        "terminal_inventory_penalty_eur_per_mwh":20.}}
    dispatch = pd.DataFrame({"end":[final]})
    records = []
    for cut, open_count, target_index, solved in zip(cuts, [6,6,5,6,6,1,0], [None,None,7,5,0,3,None],
                                                     [True,True,True,False,True,True,False]):
        midnight = at("2026-07-16 00:00") if cut < at("2026-07-16 00:00") else final
        end = min(cut + 9*step, final)
        start = cut + step
        target = target_index is not None
        records.append(dict(cutoff_utc=cut, next_midnight_utc=midnight, midnight_in_trading_window=midnight <= cut+8*step,
            planning_horizon_policy="trading_window", terminal_soc_policy="midnight_in_trading_window", open_products=open_count,
            horizon_start_utc=start if open_count else None, horizon_end_utc=end if open_count else None,
            horizon_intervals=(end-start)//step if open_count else 0, has_plan=solved,
            soft_target_applied=target, soft_target_energy_mwh=2. if target else None, soft_target_boundary_index=target_index,
            soft_target_boundary_utc=midnight if target else None, soft_target_forecast_energy_mwh=2.25 if target and solved else None,
            soft_target_cost_eur=(5. if target else 0.) if solved else None, projected_energy_mwh=2.25))
    decisions = pd.DataFrame(records)
    info = report.check_advisory_inventory(decisions, dispatch, config)
    assert info["solved_with_target"] == 3
    assert info["solved_with_target_at_locked_boundary"] == 1
    assert info["terminal_inventory_penalty_eur_per_mwh"] == 20.
    for row, name, wrong, message in [
        (0, "horizon_end_utc", at("2026-07-16 00:00"), "physical window"),
        (1, "soft_target_applied", True, "activation"),
        (2, "soft_target_boundary_utc", cuts[2] + 9*step, "wrong time"),
        (3, "soft_target_cost_eur", 0., "Unsolved"),
        (4, "projected_energy_mwh", 2., "locked boundary"),
        (5, "soft_target_cost_eur", np.nan, "boundary deviation")]:
        bad = decisions.copy()
        bad.loc[row, name] = wrong
        with pytest.raises(ValueError, match=message):
            report.check_advisory_inventory(bad, dispatch, config)
    archived = decisions[["cutoff_utc", "has_plan"]]
    with pytest.raises(ValueError, match="Missing XBID"):
        report.check_advisory_inventory(archived, dispatch, config)
    assert report.check_advisory_inventory(archived, dispatch, {"xbid":{"horizon_minutes":120}}) is None
