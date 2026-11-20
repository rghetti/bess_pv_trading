"""Independent checks of the tracker benchmark rather than its solver's own traces."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.report_xbid_tracker_benchmark import audit_forecast_path, paired_results, TRACKER, K25, CONTROL


def test_reconstructs_closed_quarters_without_a_solver_and_detects_wrong_energy(tmp_path):
    root = tmp_path / "run"
    folder = root / "csv"
    folder.mkdir(parents=True)
    starts = pd.date_range("2026-07-01 08:00", periods=4, freq="15min", tz="UTC")
    key = starts[0].isoformat()
    target = starts[-1].isoformat()
    config = {"battery":{"capacity_mwh":5., "max_power_mw":2., "soc_min_percent":0., "soc_max_percent":100.,
                         "efficiency_convention":"combined","combined_charge_efficiency":1.,"combined_discharge_efficiency":1.,
                         "self_discharge_per_hour":0.}, "plant":{"poi_import_mw":4., "poi_export_mw":4.},
              "realtime_mpc":{"terminal_inventory_penalty_eur_per_mwh":50., "planning_imbalance_penalty_eur_per_mwh":500.},
              "trading":{"grid_import_fee_eur_per_mwh":0.}}
    pd.DataFrame({"start":starts, "energy_start_mwh":[2.5,2.75,3.25,3.25]}).to_csv(folder/"realized_dispatch.csv",index=False)
    cut = dict(cutoff_utc=key, has_plan=True, horizon_intervals=3, current_forecast_pv_mw=1., current_energy_mwh=2.5,
               current_binding_position_mwh=0., projected_energy_mwh=2.75, soft_target_energy_mwh=2.5,
               soft_target_forecast_energy_mwh=3.45, pv_forecast_available_at_utc=key, pv_forecast_vintage_utc=key,
               model_issue_context_weather_sha256="pinned", tracker_absolute_imbalance_mwh=0., tracker_wear_cost_eur=3.5,
               tracker_curtailment_mwh=.25, tracker_first_absolute_imbalance_mwh=0.,tracker_import_cost_eur=0.,
               tracker_terminal_cost_eur=47.5, tracker_primary_cost_eur=51., tracker_gross_trade_mwh=.05,
               tracker_zero_trade_primary_cost_eur=53.75, tracker_primary_certified=True, tracker_selected_stage="volume",
               tracker_curtailment_certified=True,tracker_volume_certified=True)
    pd.DataFrame([cut]).to_csv(folder/"xbid_decisions.csv",index=False)
    request = dict(cutoff_utc=key, interval_id=target, requested_mwh=.05,binding_position_mwh=0.,planning_position_mwh=0.,
                   forecast_pv_mw=1.,planned_grid_mwh=.05,planned_charge_mw=.8,planned_discharge_mw=0.,
                   planned_curtailment_mwh=0.,planned_energy_start_mwh=3.25,planned_energy_end_mwh=3.45,
                   planned_imbalance_after_trade_mwh=0.)
    pd.DataFrame([request]).to_csv(folder/"xbid_requests.csv",index=False)
    pd.DataFrame([dict(auction="XBID",quantity_mwh=.05,submission_time=key,interval_id=target)]).to_csv(
        folder/"accepted_trades.csv",index=False)
    pd.DataFrame(columns=["interval_id","cutoff_utc","provisional_ida3_mwh"]).to_csv(folder/"xbid_provisional_ida3.csv",index=False)
    bundle = SimpleNamespace(forecast_vintage=key,available_at=key,provenance={"model_issue_context_weather_sha256":"pinned"},
                             values=pd.DataFrame({"pv_ac_mw":[1.,3.,0.,1.]},index=starts))
    result = audit_forecast_path(root,config,{key:bundle},5.)
    assert (result["modeled_quarters"],result["open_quarter_observations"]) == (3,1)
    pd.DataFrame([dict(request,planned_energy_start_mwh=3.)]).to_csv(folder/"xbid_requests.csv",index=False)
    with pytest.raises(ValueError,match="planned_energy_start_mwh"):
        audit_forecast_path(root,config,{key:bundle},5.)


def test_comparisons_match_each_seed_or_its_own_auction_control():
    data = pd.DataFrame(dict(policy=[CONTROL,CONTROL,K25,K25,TRACKER,TRACKER],
                  matched_control=["da_only","all_auctions"]*3, arm=["da_only","all_auctions"]+
                  ["da_xbid_43","all_auctions_xbid_43"]*2, net_profit_eur=[10.,20.,13.,22.,12.,21.]))
    out = paired_results(data,[CONTROL,K25],["net_profit_eur"]).set_index(["reference","arm"])
    assert out.loc[(CONTROL,"da_xbid_43"),"net_profit_eur"] == 2.
    assert out.loc[(CONTROL,"all_auctions_xbid_43"),"net_profit_eur"] == 1.
    assert out.loc[(K25,"all_auctions_xbid_43"),"net_profit_eur"] == -1.
    data.loc[3,"arm"] = "all_auctions_xbid_45"
    with pytest.raises(ValueError,match="Missing reference arm"):
        paired_results(data,[K25],["net_profit_eur"])


def test_buy_sell_opportunities_exclude_retired_legs_and_future_or_mirrored_awards(tmp_path):
    import duckdb
    from scripts.report_xbid_tracker_benchmark import check_available_lots

    prod = pd.Timestamp("2026-07-11 09:00",tz="UTC")
    cuts = [prod-pd.Timedelta(minutes=n) for n in (90,75,60)]
    event = cuts[0]-pd.Timedelta(minutes=15)
    base = dict(product_start_utc=prod,event_time_utc=event,price_eur_per_mwh=100.,product_code="20260711-H11-QH41-NORD",
                market="MI-XBID",quantity=.4,offer_id="a",source_id="one",side="sell")
    # Two identical 0.4-MW remaining sell prints in the canonical source. The copy must not add a third.
    source = pd.DataFrame([base, base, dict(base,source_id="two"), dict(base,side="buy",quantity=.9,offer_id="b"),
                           dict(base,event_time_utc=cuts[1],price_eur_per_mwh=102.,side="buy",quantity=.2)])
    database = tmp_path/"history.duckdb"
    with duckdb.connect(str(database)) as conn:
        conn.register("rows",source)
        conn.execute("create table xbid_accepted_offers as select * from rows")
    decisions = pd.DataFrame({"delivery_start_utc":prod,"cutoff_utc":cuts, "available_buy_lots":[8,4,4],
                              "available_sell_lots":[9,0,2]})
    fill = pd.DataFrame([dict(delivery_start_utc=prod,event_time_utc=event,price_eur_per_mwh=100.,
                              historical_side="sell",cutoff_utc=cuts[0],awarded_quantity_mw=.4)])
    assert check_available_lots(database,decisions,fill) == 3
    with pytest.raises(ValueError,match="sell-capacity mismatch"):
        check_available_lots(database,decisions.assign(available_sell_lots=9),fill)


def test_tracker_order_uses_signed_integer_choice_and_directional_budget():
    from scripts.report_xbid_participation import check_requests

    cut, product = "2026-07-11T07:30:00Z", "2026-07-11T09:00:00Z"
    dispatch = pd.DataFrame({"start":[cut, product],"interval_id":[cut,product]})
    auction = pd.DataFrame({"interval_id":[product],"submission_time":[cut],"auction":["DA"],"quantity_mwh":[0.]})
    decisions = pd.DataFrame({"cutoff_utc":[cut,product],"has_plan":[True,False],"open_products":[1,0]})
    req = pd.DataFrame([dict(cutoff_utc=cut, interval_id=product,delivery_start_utc=product,adviser_policy="tracker_lot_milp",
        requested_mwh=-.05,optimized_signed_lots=-2,available_buy_lots=2,available_sell_lots=5,
        filled_mwh=-.05,available_mwh=.05,planned_grid_mwh=-.05,planned_curtailment_mwh=0.,poi_headroom_mwh=1.05,
        residual_mwh=-.05,binding_position_mwh=0.,planned_imbalance_after_trade_mwh=0.)])
    fills = pd.DataFrame({"cutoff_utc":[cut],"interval_id":[product],"signed_mwh":[-.05]})
    config = {"xbid":{"horizon_minutes":180,"adviser_policy":"tracker_lot_milp"},"plant":{"poi_export_mw":4.,"poi_import_mw":4.}}
    check_requests(req,fills,decisions,dispatch,auction,config)
    with pytest.raises(ValueError,match="directional capacity"):
        check_requests(req.assign(available_buy_lots=1),fills,decisions,dispatch,auction,config)


def test_short_reference_period_recomputes_ratios_terminal_inventory_and_matched_seed():
    from scripts.report_xbid_tracker_benchmark import reference_period
    rows = []
    for arm, profit in (("da_only",10.),("da_xbid_43",12.)):
        for day, pv, amt, soc in (("2026-07-01",1.,0.,33.),("2026-07-02",9.,2.,45.),("2026-07-03",99.,90.,95.)):
            rows.append(dict(arm=arm, delivery_day=day, pv_mwh=pv, abs_imbalance_mwh=amt, curtailment_mwh=amt/2,
                actual_efc=.5, actual_internal_efc=.4, throughput_mwh=5., closing_soc_pct=soc, wear_eur=25.,
                net_profit_eur=profit, auction_cash_eur=20., xbid_cash_eur=0., imbalance_cash_eur=-10.,
                fees_eur=0., requested_mwh=0., filled_mwh=0.))
    archive = pd.DataFrame(rows).set_index(["arm","delivery_day"])
    days = ["2026-07-01","2026-07-02"]
    period, daily = reference_period(archive,days)
    assert len(daily) == 4 and list(period.days_observed) == [2,2]
    assert period.at["da_xbid_43","net_profit_eur"] == 24.
    assert period.at["da_xbid_43","delta_net_profit_eur"] == 4.
    assert period.at["da_xbid_43","curtailment_pct_pv"] == 10.
    assert period.at["da_xbid_43","terminal_soc_pct"] == 45.
    assert period.at["da_xbid_43","actual_internal_efc"] == .8
    with pytest.raises(ValueError,match="exact scored delivery days"):
        reference_period(archive.drop(("da_xbid_43",days[0])),days)


def test_receipt_must_match_scored_preparation_before_checkpoint_is_trusted(tmp_path):
    import json
    from scripts.report_xbid_tracker_benchmark import check_continuation

    arm = "da_xbid_43"
    pre = {"days":["2026-07-01"],"prepared_sha256":"native","config_fingerprint":"cfg",
           "input_fingerprint":"input","xbid_fingerprint":"xbid"}
    receipt = {"arms":{arm:{}}, "origin":{"target_run":tmp_path.name,"target_days":pre["days"],
               "target_prepared_sha256":"stale","target_config_fingerprint":"cfg","target_input_fingerprint":"input",
               "target_market_fingerprint":"xbid"}}
    (tmp_path/"runs").mkdir()
    for base in (tmp_path,tmp_path/"runs"):
        (base/"checkpoint_continuation.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match="receipt differs"):
        check_continuation(tmp_path,pre,[arm])
