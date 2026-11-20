"""Compare the July tracker-lot adviser with the archived same-farm controls and residual advisers."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import pickle
import sys

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_xbid_matched_comparison import CONTROLS, NAMES, advisory_outcomes, read_study, seed_arms
from scripts.report_xbid_multiperiod import canonical_sha, matched_control, period_metrics
from scripts.report_xbid_participation import ZONE, audit_arm, check, check_chronos_prices, close, file_sha256, phase_start, utc
from bess_pv_trading.domain import battery_parameters_from_config
from bess_pv_trading.simulation.continuous import _configuration_fingerprint

METRICS = ["net_profit_eur","abs_imbalance_mwh","curtailment_mwh","abs_imbalance_pct_pv","curtailment_pct_pv",
           "auction_cash_eur","xbid_cash_eur","imbalance_cash_eur","fees_eur","wear_eur","throughput_mwh",
           "actual_internal_efc","filled_mwh","requested_mwh","terminal_soc_pct"]
TRACKER = "tracker_lot_3h"
K25 = "residual_k25_2h"
EQUAL = "residual_equal_2h"
CONTROL = "no_xbid"
POLICY_NAMES = {CONTROL:"Auction only", K25:"K25 residual · 2 h", EQUAL:"Equal-weight residual · 2 h", TRACKER:"Tracker lots · 3 h"}


def load(path):
    with path.open() as stream:
        return json.load(stream)


def check_available_lots(database, requests, fills):
    """Independently rebuild both directional lot budgets before every open-product decision."""
    if requests.empty:
        return 0
    cuts, products = utc(requests.cutoff_utc), utc(requests.delivery_start_utc)
    opening = phase_start(cuts, products)
    earliest = cuts - pd.Timedelta(hours=1)
    orders = pd.DataFrame({"i":np.arange(len(requests)), "product":products, "cut":cuts,
                           "first_event":earliest.where(earliest.ge(opening),opening)})
    retired = pd.DataFrame({"product":utc(fills.delivery_start_utc), "event":utc(fills.event_time_utc),
                            "price":fills.price_eur_per_mwh.astype(float), "side":fills.historical_side.astype("string"),
                            "booked":utc(fills.cutoff_utc), "lots":np.rint(fills.awarded_quantity_mw*10).astype(int)})
    with duckdb.connect(str(database), read_only=True) as db:
        db.register("orders",orders)
        db.register("retired",retired)
        rebuilt = db.execute("""
            WITH copies AS (
                SELECT product_start_utc AS product,event_time_utc AS event,price_eur_per_mwh AS price,side,
                       offer_id,quantity,source_id,count(*) AS n
                FROM xbid_accepted_offers
                WHERE market='MI-XBID' AND regexp_full_match(product_code,'[0-9]{8}-H[0-9]+-QH[0-9]+-NORD')
                    AND product_start_utc BETWEEN (SELECT min(product) FROM orders) AND (SELECT max(product) FROM orders)
                GROUP BY ALL
            ), legs AS (
                SELECT product,event,price,side,offer_id,quantity,max(n) AS n FROM copies GROUP BY ALL
            ), book AS (
                SELECT product,event,price,side,sum(round(10*quantity)*n) AS lots FROM legs GROUP BY ALL
            ), locks AS (
                SELECT product,event,price,min(booked) AS locked,first(side) AS locked_side FROM retired GROUP BY ALL
            ), consumed AS (
                SELECT product,event,price,side,booked,sum(sum(lots)) OVER
                    (PARTITION BY product,event,price,side ORDER BY booked) AS spent
                FROM retired GROUP BY product,event,price,side,booked
            ), eligible AS (
                SELECT o.i,o.cut,b.*,l.locked,l.locked_side FROM orders o JOIN book b USING(product)
                LEFT JOIN locks l USING(product,event,price)
                WHERE b.event >= o.first_event AND b.event < o.cut
            ), residual AS (
                SELECT e.i,e.side,CASE WHEN e.locked < e.cut AND e.locked_side <> e.side THEN 0
                                    ELSE e.lots-coalesce(c.spent,0) END AS lots
                FROM eligible e ASOF LEFT JOIN consumed c ON e.product=c.product AND e.event=c.event
                    AND e.price=c.price AND e.side=c.side AND e.cut>c.booked
            )
            SELECT o.i,coalesce(sum(r.lots) FILTER(WHERE r.side='sell'),0) AS buy_lots,
                       coalesce(sum(r.lots) FILTER(WHERE r.side='buy'),0) AS sell_lots
            FROM orders o LEFT JOIN residual r USING(i) GROUP BY o.i ORDER BY o.i
            """).df()
    close(requests.available_buy_lots, rebuilt.buy_lots, "Archived farm buy-capacity mismatch")
    close(requests.available_sell_lots, rebuilt.sell_lots, "Archived farm sell-capacity mismatch")
    return len(requests)


def greedy_step(pv, target, start, bat, plant):
    """One quarter, forecast AC MW, target MWh and stored internal MWh."""
    hours = .25
    target = target / hours
    retained = start * (1-bat.self_discharge_per_hour)**hours
    charge_limit = np.minimum(bat.max_power_mw, np.maximum(bat.maximum_energy-retained,0) / (hours*bat.eta_charge))
    discharge_limit = np.minimum(bat.max_power_mw, np.maximum(retained-bat.energy_min_mwh,0) * bat.eta_discharge / hours)
    charge = np.minimum(charge_limit, np.maximum(pv-target, 0))
    discharge = np.minimum(discharge_limit, np.maximum(target-pv, 0))
    spill = np.minimum(pv, np.maximum(pv+discharge-charge-target, 0))
    grid = pv + discharge - charge - spill
    charge -= np.minimum(charge, np.maximum(-plant["poi_import_mw"]-grid, 0))
    grid = pv + discharge - charge - spill
    discharge -= np.minimum(discharge, np.maximum(grid-plant["poi_export_mw"], 0))
    spill += np.maximum(pv+discharge-charge-spill-plant["poi_export_mw"], 0)
    grid = pv + discharge - charge - spill
    end = retained + hours*(charge*bat.eta_charge-discharge/bat.eta_discharge)
    return grid, charge, discharge, spill, end


def audit_forecast_path(folder, config, forecasts, wear):
    """Independently propagate the tracker through every future quarter, including those closed to trade."""
    csv = folder / "csv"
    dispatch = pd.read_csv(csv / "realized_dispatch.csv", float_precision="round_trip")
    decisions = pd.read_csv(csv / "xbid_decisions.csv", float_precision="round_trip")
    decisions = decisions.loc[decisions.has_plan.eq(True)].reset_index(drop=True)
    if decisions.empty:
        return {"solved_decisions":0, "modeled_quarters":0, "open_quarter_observations":0}
    req = pd.read_csv(csv / "xbid_requests.csv", float_precision="round_trip")
    all_trades = pd.read_csv(csv / "accepted_trades.csv", float_precision="round_trip")
    overlay = pd.read_csv(csv / "xbid_provisional_ida3.csv", float_precision="round_trip")
    products = pd.DatetimeIndex(utc(dispatch.start))
    cuts = pd.DatetimeIndex(utc(decisions.cutoff_utc))
    i = products.get_indexer(cuts)
    lengths = decisions.horizon_intervals.to_numpy(int)
    offsets = np.arange(lengths.max()+1)
    active = offsets[None,:] <= lengths[:,None]
    ix = np.minimum(i[:,None]+offsets, len(products)-1)
    check((i >= 0).all() and np.all(i+lengths < len(products)), "Invalid forecast delivery grid")
    binding = np.zeros(ix.shape)
    for venue, rows in all_trades.groupby("auction"):
        if venue == "XBID":
            continue
        trades = rows.set_index(utc(rows.interval_id)).reindex(products)
        known = pd.DatetimeIndex(utc(trades.submission_time)).to_numpy(dtype="datetime64[ns]")[ix] <= cuts.to_numpy(dtype="datetime64[ns]")[:,None]
        binding += np.where(known, trades.quantity_mwh.fillna(0).to_numpy()[ix], 0)
    filled = all_trades.loc[all_trades.auction.eq("XBID")].groupby(["submission_time","interval_id"]).quantity_mwh.sum()
    for (submission, product), volume in filled.items():
        j = products.get_loc(pd.Timestamp(product))-i
        mask = (cuts > pd.Timestamp(submission)) & (j >= 0) & (j <= lengths)
        binding[np.flatnonzero(mask), j[mask]] += volume
    def indices(frame):
        rows = cuts.get_indexer(utc(frame.cutoff_utc))
        cols = products.get_indexer(utc(frame.interval_id)) - i[rows]
        check((rows >= 0) & (cols >= 1) & (cols <= lengths[rows]), "Request or provisional position outside horizon")
        return rows, cols
    orders = np.zeros(ix.shape)
    oi = indices(req)
    orders[oi] = req.requested_mwh
    close(req.binding_position_mwh, binding[oi], "Historic fills and auction volumes differ from binding forecast input")
    position = binding.copy()
    ov = overlay.loc[utc(overlay.cutoff_utc).isin(cuts)]
    position[indices(ov)] += ov.provisional_ida3_mwh
    close(req.planning_position_mwh, position[oi], "Historic provisional book differs from planning input")
    pv = np.zeros(ix.shape)
    for r, cutoff in enumerate(cuts):
        bundle = forecasts[cutoff.isoformat()]
        check(pd.Timestamp(bundle.available_at) == pd.Timestamp(decisions.pv_forecast_available_at_utc[r])
              and pd.Timestamp(bundle.forecast_vintage) == pd.Timestamp(decisions.pv_forecast_vintage_utc[r])
              and bundle.provenance["model_issue_context_weather_sha256"] == decisions.model_issue_context_weather_sha256[r],
              "Advisory decision used different pinned weather context")
        ids = ix[r, active[r]]
        pv[r,active[r]] = bundle.values.pv_ac_mw.reindex(products[ids]).to_numpy()
    check(np.isfinite(pv).all(), "Missing pinned forecast PV in tracker horizon")
    close(req.forecast_pv_mw, pv[oi], "Planned future PV differs from pinned forecast")
    close(decisions.current_forecast_pv_mw, pv[:,0], "Locked quarter forecast differs")
    close(decisions.current_energy_mwh, dispatch.energy_start_mwh.iloc[i], "Tracker started from wrong actual battery state")
    close(decisions.current_binding_position_mwh, binding[:,0], "Locked tracker target differs from binding settlement")
    bat = battery_parameters_from_config(config["battery"])
    plant, mpc = config["plant"], config["realtime_mpc"]
    e0 = greedy_step(pv[:,0], binding[:,0], decisions.current_energy_mwh.to_numpy(), bat, plant)[-1]
    close(decisions.projected_energy_mwh, e0, "Locked projection differs from independent tracker")
    def simulate(lots, validate):
        energy = e0.copy()
        accum = {k:np.zeros(len(cuts)) for k in ("absolute_imbalance_mwh","wear_cost_eur","import_cost_eur",
                                                 "curtailment_mwh","first_absolute_imbalance_mwh")}
        for j in offsets[1:]:
            included = active[:,j]
            target = position[:,j] + lots[:,j]
            grid, ch, dis, spill, end = greedy_step(pv[:,j], target, energy, bat, plant)
            imbalance = grid*.25-target
            if validate:
                mask = oi[1] == j
                rows = oi[0][mask]
                for name, computed in (("planned_grid_mwh",grid*.25),("planned_charge_mw",ch),("planned_discharge_mw",dis),
                                       ("planned_curtailment_mwh",spill*.25),("planned_energy_start_mwh",energy),
                                       ("planned_energy_end_mwh",end),("planned_imbalance_after_trade_mwh",imbalance)):
                    close(req.loc[mask,name], computed[rows], "Independent greedy path disagrees with "+name, atol=2e-6)
            accum["absolute_imbalance_mwh"] += included*np.abs(imbalance)
            accum["wear_cost_eur"] += included*.25*wear*(ch+dis)
            accum["import_cost_eur"] += included*.25*np.maximum(-grid,0)*config["trading"]["grid_import_fee_eur_per_mwh"]
            accum["curtailment_mwh"] += included*.25*spill
            if j == 1:
                accum["first_absolute_imbalance_mwh"] = np.abs(imbalance)
            energy = np.where(included, end, energy)
        accum["terminal_cost_eur"] = mpc["terminal_inventory_penalty_eur_per_mwh"]*np.abs(energy-decisions.soft_target_energy_mwh)
        accum["primary_cost_eur"] = (mpc["planning_imbalance_penalty_eur_per_mwh"]*accum["absolute_imbalance_mwh"] +
                                     accum["wear_cost_eur"] + accum["terminal_cost_eur"])
        if validate:
            close(decisions.soft_target_forecast_energy_mwh, energy, "Forecast terminal energy differs", atol=2e-6)
        return accum
    actual = simulate(orders, True)
    zero = simulate(np.zeros_like(orders), False)
    for key, expected in actual.items():
        close(decisions["tracker_"+key], expected, "Full-horizon tracker objective differs: "+key, atol=2e-5)
    close(decisions.tracker_gross_trade_mwh, np.abs(orders).sum(axis=1), "Tracker gross quantity mismatch")
    zero_ok = np.all(~active[:,1:] | ((binding[:,1:] >= -plant["poi_import_mw"]*.25 - 3e-12) &
                                     (binding[:,1:] <= plant["poi_export_mw"]*.25 + 3e-12)), axis=1)
    check(decisions.tracker_zero_trade_primary_cost_eur.notna().eq(zero_ok), "Wrong zero-trade admissibility")
    close(decisions.loc[zero_ok,"tracker_zero_trade_primary_cost_eur"], zero["primary_cost_eur"][zero_ok],
          "Zero-trade primary baseline differs", atol=2e-5)
    counts = {k: int(decisions["tracker_"+k+"_certified"].eq(True).sum()) for k in ("primary","curtailment","volume")}
    return {"solved_decisions":len(cuts), "modeled_quarters":int(lengths.sum()), "open_quarter_observations":len(req),
            "certified_decisions":counts,"selected_stages":decisions.tracker_selected_stage.value_counts().to_dict(),
            "max_primary_cost_difference_eur":float(np.abs(actual["primary_cost_eur"]-decisions.tracker_primary_cost_eur).max())}


def check_policy(new, old, reference):
    """Permit only the study label and the declared experimental changes."""
    check(new["xbid"]["adviser_policy"] == "tracker_lot_milp" and new["xbid"]["horizon_minutes"] == 180
          and new["realtime_mpc"]["first_interval_priority"] == "none" and new["realtime_mpc"]["first_interval_weight"] == 1,
          "Unexpected tracker benchmark settings")
    check(old["xbid"].get("adviser_policy","dispatch_residual") == "dispatch_residual" and old["xbid"]["horizon_minutes"] == 120,
          "Unexpected residual reference settings")
    priority, weight = ("weighted",25) if reference == K25 else ("none",1)
    check(old["realtime_mpc"]["first_interval_priority"] == priority and old["realtime_mpc"]["first_interval_weight"] == weight,
          "Reference first-interval objective differs")
    comparable = deepcopy(new)
    if new["continuous_optimization"]["end_date"] != old["continuous_optimization"]["end_date"]:
        opts = new["continuous_optimization"]
        check(opts["start_date"] == old["continuous_optimization"]["start_date"]
              and opts["start_date"] <= opts["end_date"] < old["continuous_optimization"]["end_date"]
              and opts["context_end_date"] == opts["end_date"], "Unexpected difference in scored or planning dates")
        for name in ("end_date","context_end_date"):
            comparable["continuous_optimization"][name] = old["continuous_optimization"][name]
    for section, fields in (("xbid",("adviser_policy","horizon_minutes")),
                            ("realtime_mpc",("first_interval_priority","first_interval_weight")),
                            ("continuous_optimization",("run_id",))):
        for field in fields:
            if field in old[section]:
                comparable[section][field] = old[section][field]
            else:
                comparable[section].pop(field, None)
    check(_configuration_fingerprint(comparable) == _configuration_fingerprint(old), "Undeclared experimental differences")


def reference_period(frame, days):
    """Aggregate each archived arm over precisely the requested local delivery days."""
    rows = frame.reset_index()
    rows = rows.loc[rows.delivery_day.isin(days)].sort_values(["arm","delivery_day"]).copy()
    by_arm = rows.groupby("arm").delivery_day.agg(list)
    check(len(by_arm) == frame.index.get_level_values("arm").nunique() and all(x == days for x in by_arm),
          "Archived study lacks the exact scored delivery days")
    # The four-auction archived root contains its one matched baseline; DA has two controls.
    month = period_metrics(rows.assign(farm=910), "window").set_index("arm")
    return month, rows.set_index(["arm","delivery_day"])


def check_archived_dispatch(raw, arm, expected, prepared):
    """Tie the archived day table to settled physical quarters on the short scoring grid."""
    needed = ["start","delivery_day","duration_hours","pv_ac_mw","imbalance_mwh","curtailment_mw","throughput_mwh",
              "energy_end_mwh","degradation_eur","imbalance_cashflow_eur","auction_revenue_eur","net_profit_eur",
              "transaction_fee_eur","import_fee_eur","imbalance_penalty_eur"]
    if "_xbid_" in arm:
        needed += ["xbid_cashflow_eur"]
    dispatch = pd.read_csv(raw/"runs"/arm/"csv/realized_dispatch.csv",usecols=needed,float_precision="round_trip")
    q = dispatch.loc[dispatch.delivery_day.isin(expected.index)].copy()
    check(pd.DatetimeIndex(utc(q.start)).as_unit("ns").equals(pd.DatetimeIndex(prepared["full_grid"].starts).as_unit("ns")),
          "Archived score grid differs from tracker")
    close(q.pv_ac_mw,prepared["full_realized_pv"],"Compared arms used different scored PV")
    cash = q.auction_revenue_eur + q.get("xbid_cashflow_eur",0) + q.imbalance_cashflow_eur
    cash -= q.transaction_fee_eur + q.import_fee_eur + q.degradation_eur + q.imbalance_penalty_eur
    close(q.net_profit_eur,cash,"Archived quarter profit reconciliation failed")
    checked = pd.DataFrame({"net_profit_eur":cash,"auction_cash_eur":q.auction_revenue_eur,
                            "imbalance_cash_eur":q.imbalance_cashflow_eur,"wear_eur":q.degradation_eur,
                            "abs_imbalance_mwh":q.imbalance_mwh.abs(),"curtailment_mwh":q.curtailment_mw*q.duration_hours,
                            "pv_mwh":q.pv_ac_mw*q.duration_hours,"throughput_mwh":q.throughput_mwh})
    daily = checked.groupby(q.delivery_day).sum().reindex(expected.index)
    close(daily,expected[daily.columns],"Archived daily table differs from scored quarter ledgers",atol=1e-5)
    config = load(raw/"arm_configs"/f"{arm}.json")
    close(100*q.groupby("delivery_day").energy_end_mwh.last()/config["battery"]["capacity_mwh"],
          expected.closing_soc_pct,"Archived closure state differs from last scored dispatch")
    return len(q)


def shared_inputs(root, previous, pre, ref, days):
    """Compare both frozen input bundles only on the scored dates and retain source identities."""
    datasets = []
    for folder, receipt in ((root,pre),(previous,ref)):
        check(file_sha256(folder/"prepared.pkl") == receipt["prepared_sha256"], "Prepared input checksum differs")
        with (folder/"prepared.pkl").open("rb") as stream:
            bundle = pickle.load(stream)
        check(bundle["input_fingerprint"] == receipt["input_fingerprint"] == canonical_sha(bundle["provenance"]),
              "Prepared inputs differ from the claimed fingerprint")
        datasets.append(bundle)
    new, old = datasets
    new_p, old_p = new["provenance"], old["provenance"]
    for field in ("plant","asset_input_settings","forecast_model_artifacts","delivery_timezone"):
        check(new_p[field] == old_p[field], "Different archived inputs: "+field)
    for day in days:
        for field in ("realized_pv_sha256","auction_price_sha256","skipped_auctions"):
            check(new_p["days"][day][field] == old_p["days"][day][field], f"Different {field} on {day}")
        for bundle in datasets:
            check(bundle["provenance"]["days"][day]["pv_provenance"]["initial_forecast_model"] == pre["model"],
                  "Archived daily PV model differs")
    old_settle = pd.Series(old["imbalance_prices_eur_per_mwh"], index=old["full_grid"].starts)
    close(old_settle.reindex(new["full_grid"].starts),new["imbalance_prices_eur_per_mwh"],"Archived Terna data differ")
    before, after = old["forecast_provider"]._bundles, new["forecast_provider"]._bundles
    end = pd.Timestamp(days[-1],tz=ZONE) + pd.DateOffset(days=1)
    common = extra = previous_only = 0
    check(after and all(cutoff in before for cutoff in after),"Different forecast cutoff inventories")
    for cutoff, current in after.items():
        older = before[cutoff]
        check(current.forecast_vintage == older.forecast_vintage and current.available_at == older.available_at,
              "Different weather release at "+cutoff)
        shared = older.values.index.intersection(current.values.index)
        check(current.values.loc[shared].equals(older.values.loc[shared]), "Forecast values differ at "+cutoff)
        lost = older.values.index.difference(current.values.index)
        check((lost >= end).all(), "Missing archived forecast input inside scored period")
        common += len(shared)
        extra += len(current.values)-len(shared)
        previous_only += len(lost)
    if len(days) < len(ref["days"]):
        # The raw award archive is pinned separately for the shorter local delivery-date range.
        files = pre["xbid_market"]["source_files"]
        check(pre["xbid_market"]["source_days"] == len(days) and pre["xbid_market"]["first_delivery_day"] == days[0]
              and pre["xbid_market"]["last_delivery_day"] == days[-1] and files and set(files) <= set(ref["xbid_market"]["source_files"]),
              "Short auction-offer pool contains unknown archive files")
    else:
        check(after.keys() == before.keys() and pre["xbid_fingerprint"] == ref["xbid_fingerprint"],
              "Full-month forecast cutoff inventory or historical market pool differs")
    return new, {"cutoffs":len(after),"identical_shared_forecast_rows":common,"tracker_only_rows":extra,
                 "reference_only_rows_at_shared_cutoffs":previous_only,"scored_days":days,
                 "reference_input_fingerprint":ref["input_fingerprint"],"tracker_input_fingerprint":pre["input_fingerprint"],
                 "reference_archive_records_sha256":ref["xbid_market"]["records_sha256"]}


def paired_results(table, references, metrics, daily=False):
    keys = ["arm","delivery_day"] if daily else ["arm"]
    current = table.loc[table.policy.eq(TRACKER)].set_index(keys).sort_index()
    parts = []
    for policy in references:
        ref = table.loc[table.policy.eq(policy)].set_index(keys).sort_index()
        same_arm = current.reset_index()[keys].copy()
        if policy == CONTROL:
            same_arm["arm"] = same_arm.arm.map(matched_control)
        index = pd.MultiIndex.from_frame(same_arm) if daily else pd.Index(same_arm.arm)
        reference = ref.reindex(index)
        check(reference.net_profit_eur.notna(), "Missing reference arm or delivery day")
        delta = current[metrics].sub(reference[metrics].to_numpy())
        parts.append(delta.assign(reference=policy, matched_control=current.matched_control))
    return pd.concat(parts).reset_index()


def check_continuation(root, pre, cases):
    path = root/"checkpoint_continuation.json"
    if not path.is_file():
        return None
    receipt = load(path)
    origin = receipt["origin"]
    check(receipt == load(root/"runs"/path.name) and set(receipt["arms"]) == set(cases) and
          root.name == origin["target_run"] and origin["target_days"] == pre["days"] and
          all(origin["target_"+key] == pre[field] for key,field in
              (("prepared_sha256","prepared_sha256"),("config_fingerprint","config_fingerprint"),
               ("input_fingerprint","input_fingerprint"),("market_fingerprint","xbid_fingerprint"))),
          "Checkpoint receipt differs from the native scored run")
    source = root.with_name(origin["source_run"])
    check(origin["source_identity"] == load(source/"manifest.json")["identity"] and
          origin["source_prepared_sha256"] == load(source/"preflight.json")["prepared_sha256"],
          "Wrong frozen source for transferred checkpoint")
    for case in cases:
        arm = receipt["arms"][case]
        check(arm["target_identity"] == load(root/"runs"/case/"json/replay_identity.json"),
              "Restored identity differs from final trajectory")
        folder = source/"runs"/case/"json"
        for name,digest in origin["source_arm_sha256"][case].items():
            check(file_sha256(folder/name) == digest,"Frozen checkpoint source file changed")
        frozen = load(folder/"checkpoint.json")
        prefix = pd.DataFrame(frozen["records"].values()).set_index("interval_id").sort_index()
        check(len(prefix) == arm["settled_quarters"],"Incorrect transferred settled-quarter count")
        cols = ["net_position_mwh","grid_mw","energy_end_mwh","imbalance_mwh","curtailment_mw","degradation_eur",
                "imbalance_cashflow_eur","imbalance_penalty_eur","import_fee_eur"]
        final = pd.read_csv(root/"runs"/case/"csv/realized_dispatch.csv",usecols=["interval_id",*cols]).set_index("interval_id")
        close(prefix[cols],final[cols].reindex(prefix.index),"Settled checkpoint quarters differ from final results")
    return receipt


def benchmark(root, da, four, out, equal_weight=None, end_date=None):
    root, out = Path(root), Path(out)
    k25_roots = dict(zip(CONTROLS, (Path(da),Path(four))))
    cases = [arm for ctrl in CONTROLS for arm in seed_arms(ctrl)]
    state, pre, study = (load(root / p) for p in ("manifest.json","preflight.json","json/study_config.json"))
    check(state["status"] == "complete" and set(state["cases"]) == set(state["completed"]) == set(cases),
          "July tracker trajectories incomplete")
    check(state["identity"]["configuration"] == pre["config_fingerprint"] == _configuration_fingerprint(study)
          and state["identity"]["inputs"] == pre["input_fingerprint"] and state["identity"]["market"] == pre["xbid_fingerprint"],
          "New configuration or input provenance differs")
    settings = study["continuous_optimization"]
    scored = pd.date_range(settings["start_date"], settings["end_date"]).strftime("%Y-%m-%d").tolist()
    check(scored and pre["days"] == scored and (end_date is None or scored[-1] == end_date),
          "Scored tracker dates differ from requested period or preflight")
    check(scored[0] == "2026-07-01" and scored[-1] <= "2026-07-31" and settings["context_end_date"] == scored[-1],
          "Expected native July scoring and planning boundaries")
    reference_receipt = load(k25_roots["da_only"] / "preflight.json")
    short = len(scored) < len(reference_receipt["days"])
    prepared, inputs = shared_inputs(root,k25_roots["da_only"],pre,reference_receipt,scored)
    source = prepared["provenance"]["energy_price_forecasts"]
    ref_roots = {K25:k25_roots}
    if equal_weight:
        portable = load(Path(equal_weight) / "provenance.json")
        ref_roots[EQUAL] = {c:k25_roots[c].parent / portable[c]["source_run"] for c in CONTROLS}
    monthly, daily, controls, audits, paths = [], [], {}, {}, {}
    for policy, roots in ref_roots.items():
        for ctrl, raw in roots.items():
            m, d, a, _, receipt = read_study(raw, ctrl)
            ids = seed_arms(ctrl)
            check(receipt["days"][:len(scored)] == scored and pre["model"] == receipt["model"] and
                  receipt["xbid_fingerprint"] == reference_receipt["xbid_fingerprint"], "Archived run has different market or dates")
            check(receipt["input_fingerprint"] == reference_receipt["input_fingerprint"],
                  "Archived controls and residual advisers used different prepared forecasts")
            if short:
                m,d = reference_period(d,scored)
                checked = {arm:check_archived_dispatch(raw,arm,d.loc[arm],prepared) for arm in [ctrl,*ids]}
            if policy == K25:
                controls[ctrl] = d.loc[ctrl].reset_index().assign(arm=ctrl, policy=CONTROL, matched_control=ctrl)
                monthly.append(m.loc[[ctrl]].reset_index().assign(policy=CONTROL,matched_control=ctrl))
                daily.append(controls[ctrl])
                if short:
                    where = raw / "runs" / ctrl
                    cfg = load(raw/"arm_configs"/f"{ctrl}.json")
                    trades = pd.read_csv(where/"csv/accepted_trades.csv")
                    cho = check_chronos_prices(raw,where,cfg,trades.loc[trades.delivery_day.isin(scored)],source,
                                               delivery_days=set(scored))
                    audits[ctrl] = {"chronos":cho, "score_days":scored,
                                    "archived_full_period_audit_sha256":file_sha256(raw/"independent_audit.json")}
                else:
                    audits[ctrl] = a["arms"][ctrl]
            else:
                pd.testing.assert_frame_equal(controls[ctrl].drop(columns=["arm","policy","matched_control"]).set_index("delivery_day"),
                                              d.loc[ctrl], check_dtype=False)
            for arm in ids:
                check_policy(load(root / "arm_configs" / f"{arm}.json"),load(raw / "arm_configs" / f"{arm}.json"),policy)
            monthly.append(m.loc[ids].reset_index().assign(policy=policy,matched_control=ctrl))
            daily.append(d.loc[ids].reset_index().assign(policy=policy,matched_control=ctrl))
            paths[f"{policy}/{ctrl}"] = {"root":str(raw), "input_fingerprint":receipt["input_fingerprint"],
                "files_sha256":{name:file_sha256(raw / name) for name in ("manifest.json","preflight.json","independent_audit.json",
                                                                          "monthly_metrics.csv","daily_metrics.csv")}}
            if short:
                paths[f"{policy}/{ctrl}"]["verified_scored_dispatch_quarters"] = checked
    check(source["sha256"] == state["identity"]["prices"]["chronos_sha256"], "Chronos database differs from run identity")
    market_path = Path(study["_project_root"]) / study["gme_oracle_experiment"]["price_database"]
    check(file_sha256(market_path) == state["identity"]["prices"]["auction_settlement_sha256"], "Settlement catalog differs from run identity")
    results, forecast_audits, statuses = [], {}, {}
    for arm in cases:
        ctrl = matched_control(arm)
        config = load(root / "arm_configs" / f"{arm}.json")
        where = root / "runs" / arm
        trajectory = load(where / "json/manifest.json")
        check(trajectory["days"] == pre["days"] and trajectory["input_fingerprint"] == pre["input_fingerprint"]
              and trajectory["config_fingerprint"] == _configuration_fingerprint(config), "Wrong trajectory inputs")
        day, audit, actual = audit_arm(root, arm, forecast_provider=source)
        close(actual.pv_ac_mw, prepared["full_realized_pv"], "Dispatch PV differs from prepared source")
        close(actual.imbalance_price_eur_mwh, prepared["imbalance_prices_eur_per_mwh"], "Dispatch price differs from prepared settlement")
        check(all(audit["chronos"][key] == audits[ctrl]["chronos"][key]
                  for key in ("requests_sha256","database_sha256","da_requests_by_delivery_day")),
              "Chronos curves differ from matched auction-only baseline")
        forecast_audits[arm] = audit_forecast_path(where, config, prepared["forecast_provider"]._bundles,
                                                   audit["wear_eur_per_mwh_ac_throughput"])
        forecast_audits[arm]["two_sided_books_checked"] = check_available_lots(
            Path(config["_project_root"]) / config["xbid"]["database"], pd.read_csv(where/"csv/xbid_requests.csv"),
            pd.read_csv(where/"csv/xbid_fills.csv",float_precision="round_trip"))
        statuses[arm] = advisory_outcomes(root,arm)
        audits[arm] = audit
        results.append(day)
    new_days = pd.concat(results,ignore_index=True)
    new_days["matched_control"] = new_days.arm.map(matched_control)
    daily.append(new_days.assign(policy=TRACKER))
    with_controls = pd.concat([new_days, *controls.values()], ignore_index=True).assign(farm=910)
    new_month = period_metrics(with_controls.drop(columns=["matched_control","policy"]), "month")
    monthly.append(new_month.loc[new_month.seed.notna()].assign(policy=TRACKER))
    months = pd.concat(monthly, ignore_index=True).drop(columns=["period","farm","first_day","last_day","days_observed"], errors="ignore")
    months = months.drop(columns=months.filter(regex="^delta_").columns)
    days = pd.concat(daily, ignore_index=True)
    for table in (months, days):
        table["seed"] = table.arm.str.extract(r"_xbid_(\d+)$", expand=False).astype("Int64")
    for col,num in (("abs_imbalance_pct_pv","abs_imbalance_mwh"),("curtailment_pct_pv","curtailment_mwh")):
        days[col] = 100*days[num]/days.pv_mwh.where(days.pv_mwh.gt(0))
    refs = [CONTROL, *ref_roots]
    pairs = paired_results(months, refs, METRICS)
    pairs_by_day = paired_results(days, refs, [k for k in METRICS if k != "terminal_soc_pct"], daily=True)
    continuation = check_continuation(root,pre,cases)
    out.mkdir(parents=True,exist_ok=True)
    unit = "period" if short else "monthly"
    dates = f"{scored[0]} to {scored[-1]}"
    months["first_day"], months["last_day"] = scored[0], scored[-1]
    months.to_csv(out/f"{unit}_metrics.csv",index=False)
    days.to_csv(out/"daily_metrics.csv",index=False)
    pairs.to_csv(out/f"paired_{unit}_deltas.csv",index=False)
    pairs_by_day.to_csv(out/"paired_daily_deltas.csv",index=False)
    medians = months.groupby(["policy","matched_control"])[METRICS].median()
    ranges = months.groupby(["policy","matched_control"])[METRICS].agg(["min","median","max"])
    ranges.columns = ["_".join(parts) for parts in ranges.columns]
    ranges.to_csv(out / "seed_ranges.csv")
    record = {"status":"passed","new_run":str(root),"manifest":state,"input_checks":inputs,"reference_runs":paths,
              "forecasts":forecast_audits,"outcomes":statuses,"arms":audits,
              "prepared_sha256":pre["prepared_sha256"],"model":pre["model"],"pv_source_counts":pre["pv_source_counts"],
              "cancellations":pre["cancellations"],"archive_records_sha256":pre["xbid_market"]["records_sha256"]}
    if continuation is not None:
        record["checkpoint_continuation"] = continuation
        record["checkpoint_continuation_sha256"] = file_sha256(root/"checkpoint_continuation.json")
    (out/"audit.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    comparison_figure(out, months, dates)
    write_summary(out, medians, pairs, refs, forecast_audits, statuses, pre, unit)
    return record


def comparison_figure(out, months, dates="July 2026"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    policies = [key for key in POLICY_NAMES if key in set(months.policy)]
    colors = {CONTROL:"#505c68", K25:"#205aaa", EQUAL:"#aa6300", TRACKER:"#00816f"}
    y = np.arange(len(policies))[::-1]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
    for ax, (field, label, divisor) in zip(axes.flat, [
            ("net_profit_eur","Operating profit after wear (€ thousands)",1000),
            ("abs_imbalance_mwh","Absolute imbalance (MWh)",1),
            ("curtailment_mwh","Curtailed PV (MWh)",1),
            ("wear_eur","Battery wear (€)",1)], strict=True):
        for j, ctrl in enumerate(CONTROLS):
            for level, policy in enumerate(policies):
                values = months.loc[months.policy.eq(policy) & months.matched_control.eq(ctrl),field] / divisor
                mid = values.median()
                ax.errorbar(mid, y[level] + (.13 if j == 0 else -.13), xerr=[[mid-values.min()],[values.max()-mid]],
                            fmt="o" if j == 0 else "s", ms=6, mew=1.4, mfc=colors[policy] if j == 0 else "white",
                            ecolor=colors[policy], mec=colors[policy], color=colors[policy], capsize=3)
        ax.set(title=label, yticks=y, yticklabels=[POLICY_NAMES[k] for k in policies], ylim=(-.6,len(y)-.4))
        ax.grid(axis="x",color="#d4dce1",linewidth=.75)
        decimals = 1 if divisor == 1000 else 0
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _, digits=decimals: f"{x:,.{digits}f}"))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.tick_params(axis="both",length=0,pad=5)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#a5afb7")
    from matplotlib.lines import Line2D
    legend = [Line2D([],[],marker=m,ls="",mfc=fill,mec="#394958",label=label)
              for m,fill,label in [("o","#394958","DA"),("s","white","DA + IDA1–3")]]
    fig.suptitle("Farm 910  |  "+dates, fontsize=17, x=.04, ha="left")
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.96,.98), ncol=2, frameon=False)
    fig.text(.04,.033,"Points show period medians. Whiskers span execution seeds 43–45. Auction-only controls are single trajectories.",
             fontsize=10, color="#435462")
    fig.subplots_adjust(left=.17,right=.98,bottom=.11,top=.86,hspace=.47,wspace=.52)
    fig.savefig(out/"comparison.png",dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def write_summary(out, medians, pairs, references, audits, outcomes, preflight, unit="monthly"):
    names = POLICY_NAMES
    pv = sum(preflight["pv_source_counts"].values())
    changes = pairs.groupby(["reference","matched_control"])[METRICS].median()
    days = preflight["days"]
    title = f"{pd.Timestamp(days[0]).day}–{pd.Timestamp(days[-1]).day} July 2026" if unit == "period" else "July 2026"
    lines = [f"# {title} · Farm 910 · Tracker-based XBID offers", "",
             f"Farm 910 traded Italian NORD quarter-hours across {len(preflight['days'])} delivery days "
             f"({pv:,} quarters). Each simulated continuous-market strategy uses execution seeds 43, 44 and 45. "
             "Each auction-only control has one deterministic trajectory.", ""]
    if unit == "period":
        lines.extend([f"The tracker’s physical planning, auction participation and XBID eligibility end at midnight following "
                      f"{pd.Timestamp(days[-1]).strftime('%d %B')}, Italian time. The archived auction-only and residual results "
                      "are sliced to the same delivery dates. Their original planning horizon could extend into the following day, "
                      "so late final-day decisions can also reflect this horizon difference.", ""])
    if preflight["cancellations"]:
        cancelled = ", ".join(f"{row['auction']} on {pd.Timestamp(row['day']).strftime('%d %B')}" for row in preflight["cancellations"])
        lines.extend(["Documented cancellations in the scored period affected "+cancelled+".", ""])
    for ctrl in CONTROLS:
        base = changes.loc[(CONTROL,ctrl)]
        k25 = changes.loc[(K25,ctrl)]
        lines.append(f"With **{NAMES[ctrl]}**, the tracker changed median-seed operating profit by "
                     f"**€{base.net_profit_eur:+,.2f}** and absolute imbalance by **{base.abs_imbalance_mwh:+,.2f} MWh** "
                     f"against its auction-only control. Against K25, the median same-seed changes were "
                     f"€{k25.net_profit_eur:+,.2f} and {k25.abs_imbalance_mwh:+,.2f} MWh.")
        lines.append("")
    lines.extend(["![Period profit after wear, absolute imbalance, curtailed PV and wear by auction access and adviser](comparison.png)", "",
                  "| Auction access | Adviser | Profit after wear (€) | Imbalance cash (€) | Absolute imbalance (MWh) | Imbalance / PV | Curtailed PV (MWh) | Curtailment / PV | Wear (€) | Internal EFC |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for ctrl in CONTROLS:
        for policy in [*references, TRACKER]:
            v = medians.loc[(policy,ctrl)]
            lines.append(f"| {NAMES[ctrl]} | {names[policy]} | {v.net_profit_eur:,.2f} | {v.imbalance_cash_eur:,.2f} | "
                         f"{v.abs_imbalance_mwh:,.2f} | {v.abs_imbalance_pct_pv:.2f}% | {v.curtailment_mwh:,.2f} | "
                         f"{v.curtailment_pct_pv:.2f}% | {v.wear_eur:,.2f} | {v.actual_internal_efc:.3f} |")
    lines.extend(["", "The table gives the median across seeds for each quantity. Absolute imbalance sums the absolute "
                  "difference between grid delivery and the final market position in each quarter. Operating profit includes "
                  "auction cash, gross XBID cash, imbalance settlement, fees and realized AC-throughput wear. Internal EFC "
                  "divides efficiency-adjusted cell throughput by twice nominal battery capacity.", "",
                  "## Same-seed changes", "",
                  "| Auction access | Tracker minus reference | Profit (€) | Imbalance (MWh) | Curtailment (MWh) | Wear (€) | Filled XBID volume (MWh) |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for ctrl in CONTROLS:
        for policy in references:
            v = changes.loc[(policy,ctrl)]
            lines.append(f"| {NAMES[ctrl]} | {names[policy]} | {v.net_profit_eur:+,.2f} | {v.abs_imbalance_mwh:+,.2f} | "
                         f"{v.curtailment_mwh:+,.2f} | {v.wear_eur:+,.2f} | {v.filled_mwh:+,.3f} |")
    lines.extend(["", "Each entry is the median of the three paired period changes. The daily and period CSVs "
                  "retain each seed, separate fees, settlement, auction cash and XBID cash, turnover, wear and curtailment.", "",
                  "## Adviser and execution", "",
                  "The tracker chooses signed 0.025 MWh lots for products open within three hours and projects the "
                  "future battery with the same greedy commitment tracker used at delivery. Signed sales add to the "
                  "farm’s binding commitment. Purchases reduce it. The forecast includes eligible incremental IDA3 positions. "
                  "The physical horizon covers the remaining local day and extends to include later tradable quarters. "
                  "The first optimization level prices absolute forecast imbalance at €500/MWh in every modeled quarter, "
                  "plus battery wear and a soft 50% end-of-plan inventory target. Later levels minimize PV "
                  "curtailment and then gross requested lots, subject to retaining the earlier objectives within solver tolerances.",
                  "", "K25 uses a two-hour commercial window and a €12,500/MWh penalty in the first modeled quarter. "
                  "It derives orders from a continuous dispatch plan. The equal-weight residual reference, where shown, "
                  "uses €500/MWh throughout and retains the two-hour window and residual order rule. These comparisons "
                  "measure the joint change in trade selection, physical planning and commercial window.", "",
                  "| Auction access | Seed | Plans issued | No open product | Rejected | Primary certified | Curtailment certified | Volume certified | Checked forecast quarters |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for ctrl in CONTROLS:
        for arm in seed_arms(ctrl):
            a, o = audits[arm], outcomes[arm]
            cert = a.get("certified_decisions",{})
            lines.append(f"| {NAMES[ctrl]} | {arm.rsplit('_',1)[1]} | {a['solved_decisions']:,} | {o['no_open_products']} | "
                         f"{len(o['rejected_cutoffs_utc'])} | {cert.get('primary',0):,} | {cert.get('curtailment',0):,} | "
                         f"{cert.get('volume',0):,} | {a['modeled_quarters']:,} |")
    lines.extend(["", "Certification counts use the recorded solver stages. The audit reconstructs every issued plan from "
                  "its pinned forecast, submitted auctions, previous fills and chosen lots, carrying SOC through closed quarters. "
                  "The historical pool represents accepted opposite-side award legs. The preceding-hour, open-session proxy "
                  "cannot reconstruct live resting depth, queue priority or price impact. The PV models and market revisions "
                  "are retrospective. Execution seeds vary the sampled counterparties over the same delivery dates.", "",
                  f"[Period metrics]({unit}_metrics.csv) · [Daily metrics](daily_metrics.csv) · "
                  f"[Period paired changes](paired_{unit}_deltas.csv) · [Daily paired changes](paired_daily_deltas.csv) · "
                  "[Seed ranges](seed_ranges.csv) · [Independent audit and provenance](audit.json)"])
    (out/"summary.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","da_root","four_root","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--equal-weight",type=Path,help="Previously audited portable equal-weight residual comparison")
    parser.add_argument("--end-date", help="Require this inclusive scored and physical end date (YYYY-MM-DD)")
    args = parser.parse_args()
    benchmark(args.root,args.da_root,args.four_root,args.output,args.equal_weight,args.end_date)
