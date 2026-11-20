"""Audit NORD physical, auction and simulated XBID ledgers and report the July comparison."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess_pv_trading.domain import battery_parameters_from_config
from bess_pv_trading.optimization.degradation import degradation_settings_from_config
from bess_pv_trading.optimization.mpc import MpcSettings
from bess_pv_trading.simulation.chronos_price_database import file_sha256
from bess_pv_trading.simulation.continuous import _configuration_fingerprint


ARMS = ("da_only", "all_auctions", "da_xbid_43", "da_xbid_44", "da_xbid_45")
LABELS = ("DA only", "DA + IDA1–3", "DA + XBID 43", "DA + XBID 44", "DA + XBID 45")
ALL_AUCTION_ARMS = ("all_auctions", "all_auctions_xbid_43", "all_auctions_xbid_44", "all_auctions_xbid_45")
DISPLAY = dict(zip(ARMS, LABELS))
DISPLAY.update({name: f"DA + IDA1–3 + XBID {name.rsplit('_',1)[1]}" for name in ALL_AUCTION_ARMS[1:]})
KEY = ["cutoff_utc", "interval_id"]
LOT_MWH = 0.025
ZONE = "Europe/Rome"


def check(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def close(observed, expected, message, atol=1e-6):
    if not np.isclose(np.asarray(observed, dtype=float), np.asarray(expected, dtype=float),
                      atol=atol, rtol=1e-9).all():
        raise ValueError(message)


def utc(series):
    return pd.to_datetime(series, utc=True, format="mixed")


def open_session(cutoff, delivery):
    """Reconstruct the supported Italian sessions using local wall clocks, also across DST."""
    local = delivery.dt.tz_convert(ZONE)
    midnight = local.dt.tz_localize(None).dt.normalize()
    previous = midnight - pd.Timedelta(days=1)
    def wall(day, hour, minute=0):
        return (day + pd.Timedelta(hours=hour, minutes=minute)).dt.tz_localize(ZONE).dt.tz_convert("UTC")
    first, second, third = wall(previous, 15, 30), wall(previous, 22, 30), wall(midnight, 10, 30)
    shorter_gate = local.ge(pd.Timestamp("2026-01-14 10:45", tz=ZONE))
    closing = delivery - pd.to_timedelta(np.where(shorter_gate, 30, 60), unit="min")
    early = local.dt.hour < 12
    phase1 = cutoff.ge(first) & cutoff.lt(wall(previous, 21, 40))
    phase2 = cutoff.ge(second) & cutoff.lt(closing.where(early, wall(midnight, 9, 40)))
    early_stop = midnight.eq(pd.Timestamp("2026-01-31"))
    phase3 = ~early & cutoff.ge(third) & cutoff.lt(closing) & (~early_stop | cutoff.lt(wall(midnight, 13)))
    return phase1 | phase2 | phase3, first.where(phase1, second.where(phase2, third))


def phase_start(cutoff, delivery):
    active, opening = open_session(cutoff, delivery)
    check(active, "XBID action outside its open session")
    return opening


def check_source_fills(fills, database, liquidity_fraction=1.0):
    """Rebuild eligibility and single-use budgets from the pinned GME accepted rows."""
    if fills.empty:
        return
    product = utc(fills.delivery_start_utc)
    cutoff = utc(fills.cutoff_utc)
    event = utc(fills.event_time_utc)
    opening = phase_start(cutoff, product)
    check(event.ge(opening) & event.ge(cutoff - pd.Timedelta(hours=1)) & event.lt(cutoff),
          "Consumed XBID record outside the strictly historical session window")
    check(fills.historical_side.eq(np.where(fills.signed_mwh.gt(0), "buy", "sell")),
          "XBID fill side does not oppose the farm")
    check(fills.row_id.notna() & ~fills.row_id.duplicated(), "XBID row used twice")
    lots = fills.signed_mwh.abs() / LOT_MWH
    check(lots.ge(1 - 1e-8), "XBID fill below one lot")
    close(lots, np.rint(lots), "XBID volume is off lot")
    legs = pd.DataFrame({"product": product, "event": event, "side": fills.historical_side,
        "price": fills.price_eur_per_mwh, "mw": fills.awarded_quantity_mw,
        "source": fills.source_id.astype(str), "offer": fills.offer_id.astype(str),
        "occurrence": fills.occurrence})
    check(~legs.duplicated(), "The same historical occurrence was used twice")
    check(legs.groupby(["product", "event", "price"]).side.nunique().eq(1),
          "Both sides of a potentially mirrored execution were used")
    # Only the accepted economic row is a source of simulated residual liquidity.
    # Multiple source records can share an offer identifier and have different prices or times.
    with duckdb.connect(str(database), read_only=True) as con:
        con.register("legs", legs)
        sources = con.execute("""
            WITH groups_used AS (SELECT DISTINCT product,event,price FROM legs),
            copies AS (
                SELECT g.*, h.side AS side, h.quantity AS mw, h.offer_id AS offer,
                       h.source_id AS source, count(*) AS multiplicity
                FROM xbid_accepted_offers h JOIN groups_used g
                  ON h.product_start_utc=g.product AND h.event_time_utc=g.event
                     AND h.price_eur_per_mwh=g.price
                WHERE h.market='MI-XBID'
                  AND regexp_full_match(h.product_code, '[0-9]{8}-H[0-9]+-QH[0-9]+-NORD')
                GROUP BY ALL
            ), canonical AS (
                SELECT * FROM copies QUALIFY row_number() OVER (
                    PARTITION BY product,event,price,side,mw,offer
                    ORDER BY multiplicity DESC,source)=1
            ), side_capacity AS (
                SELECT product,event,price,side,sum(floor(round(mw*10)*?) * multiplicity * 0.025) AS capacity
                FROM canonical GROUP BY ALL
            ), max_capacity AS (
                SELECT product,event,price,max(capacity) AS group_cap FROM side_capacity GROUP BY ALL
            )
            SELECT f.*, c.multiplicity, b.group_cap FROM legs f
            LEFT JOIN canonical c USING (product,event,price,side,mw,offer,source)
            LEFT JOIN max_capacity b USING (product,event,price)
            """, [liquidity_fraction]).df()
    check(sources.occurrence.between(1, sources.multiplicity), "Fill not present at that historical occurrence")
    indexes = ["product", "event", "price"]
    budgets = sources.groupby(indexes).group_cap.first()
    filled_groups = legs.assign(volume=fills.signed_mwh.abs(), capacity=fills.group_capacity_mwh).groupby(indexes)
    close(filled_groups.capacity.min(), budgets, "Wrong mirror-group budget")
    close(filled_groups.capacity.max(), budgets, "Inconsistent mirror-group budget")
    check(filled_groups.volume.sum().le(budgets + 1e-8), "Mirror-group budget exceeded")
    original = np.floor(np.rint(legs.mw * 10) * liquidity_fraction) * LOT_MWH
    close(fills.row_capacity_mwh, original, "Wrong historical XBID row capacity")
    check(fills.signed_mwh.abs().le(original + 1e-8), "Simulated fill exceeds original row budget")
    close(fills.cashflow_eur, fills.signed_mwh * fills.price_eur_per_mwh, "XBID gross cash mismatch")


def check_requests(requests, fills, decisions, dispatch, auctions, config, overlay=None):
    """Rebuild every pre-decision signed position and tie order intentions to executions."""
    cuts = utc(decisions.cutoff_utc)
    check(not cuts.duplicated().any(), "Duplicate advisory decisions")
    check(pd.Index(cuts).sort_values().equals(pd.Index(utc(dispatch.start)).sort_values()),
          "Expected one XBID decision record per delivery quarter")
    if "open_products" in decisions:
        counts = requests.groupby(utc(requests.cutoff_utc)).size().reindex(cuts, fill_value=0)
        close(counts, decisions.open_products.where(decisions.has_plan.eq(True), 0),
              "Wrong request count for solved open XBID products")
    if requests.empty:
        check(fills.empty, "Fills exist without requests")
        return
    check(~requests.duplicated(KEY), "Duplicate cutoff and product in XBID requests")
    requests = requests.copy()
    requests["cutoff_utc"] = utc(requests.cutoff_utc)
    starts = utc(requests.delivery_start_utc)
    product_start = dict(zip(dispatch.interval_id, utc(dispatch.start)))
    check(requests.interval_id.isin(product_start) & starts.eq(requests.interval_id.map(product_start)),
          "Request and delivery product disagree")
    phase_start(requests.cutoff_utc, starts)
    horizon = pd.Timedelta(minutes=config["xbid"]["horizon_minutes"])
    check(starts.le(requests.cutoff_utc + horizon), "XBID request beyond the forecast horizon")
    valid = decisions.loc[decisions.has_plan.eq(True), "cutoff_utc"]
    check(requests.cutoff_utc.isin(utc(valid)), "Requested product without an advisory solution")
    planned = decisions.loc[decisions.has_plan.eq(True)]
    if "pv_forecast_available_at_utc" in planned:
        check(utc(planned.pv_forecast_available_at_utc).le(utc(planned.cutoff_utc)),
              "Advisory solve saw a weather issue before its release")
    requests = requests.sort_values(KEY).set_index(KEY)
    if fills.empty:
        matched = pd.Series(0., index=requests.index)
    else:
        by_request = fills.assign(cutoff_utc=utc(fills.cutoff_utc)).groupby(KEY).signed_mwh.sum()
        check(by_request.index.isin(requests.index), "Fill without original product request")
        matched = by_request.reindex(requests.index, fill_value=0.)
    close(requests.filled_mwh, matched, "Per-request matched energy mismatch")
    check((requests.requested_mwh * matched).ge(-1e-10), "Fill opposes requested correction")
    check(matched.abs().le(requests.available_mwh + 1e-8), "Fill exceeds available volume")
    check(matched.abs().le(requests.requested_mwh.abs() + 1e-8), "Fill exceeds requested volume")
    req_products = requests.index.get_level_values("interval_id")
    cuts = requests.index.get_level_values("cutoff_utc")
    binding = matched.groupby(level="interval_id").cumsum() - matched
    for _, venue in auctions.groupby("auction"):
        rows = venue.set_index("interval_id").reindex(req_products)
        # Submitted auction quantities are binding before publication; later submissions are invisible.
        binding += rows.quantity_mwh.where(utc(rows.submission_time).array <= cuts, 0.).to_numpy()
    close(requests.binding_position_mwh, binding, "Pre-decision position contains an unmatched order")
    planning = binding
    if "provisional_ida3_mwh" in requests:
        planning = binding + requests.provisional_ida3_mwh
        close(requests.planning_position_mwh, planning, "Incorrect provisional planning position")
        if overlay is not None:
            forecast = overlay.reindex(requests.index)
            close(requests.provisional_ida3_mwh, forecast.provisional_ida3_mwh.fillna(0),
                  "Unverified provisional IDA3 appeared in tradable residual")
            active = forecast.provisional_ida3_mwh.notna()
            check(requests.provisional_ida3_source_auction.eq("IDA2").eq(active),
                  "XBID request has wrong provisional source")
            check(requests.provisional_ida3_source_cutoff_utc.isna().eq(~active),
                  "XBID request has wrong provisional source cutoff")
            check(utc(requests.loc[active, "provisional_ida3_source_cutoff_utc"]).eq(
                utc(forecast.loc[active, "provisional_ida3_source_cutoff_utc"])), "Incorrect provisional IDA2 issue")
    elif overlay is not None:
        raise ValueError("All-auction XBID requests lack provisional planning evidence")
    headroom = np.maximum(0., 0.25 * config["plant"]["poi_export_mw"] - requests.planned_grid_mwh)
    close(requests.poi_headroom_mwh, headroom, "Incorrect planned export headroom")
    close(requests.residual_mwh, requests.planned_grid_mwh - planning, "Incorrect forecast residual")
    if config["xbid"].get("adviser_policy") == "tracker_lot_milp":
        check(requests.adviser_policy.eq("tracker_lot_milp"), "Mismatched tracker request policy")
        lots = requests.optimized_signed_lots
        for field in ("available_buy_lots", "available_sell_lots", "optimized_signed_lots"):
            close(requests[field], np.rint(requests[field]), "Noninteger tracker lots")
        check(requests.available_buy_lots.ge(0) & requests.available_sell_lots.ge(0)
              & lots.between(-requests.available_buy_lots, requests.available_sell_lots),
              "Optimized order exceeds historical directional capacity")
        close(requests.requested_mwh, LOT_MWH * lots, "Booked request differs from optimized lot quantity")
        close(requests.planned_imbalance_after_trade_mwh, requests.residual_mwh - requests.requested_mwh,
              "Forecast imbalance differs from post-trade position")
        check((binding + requests.requested_mwh).between(-0.25*config["plant"]["poi_import_mw"]-1e-8,
                                                         0.25*config["plant"]["poi_export_mw"]+1e-8),
              "Tracker lots would breach the binding POI limit")
        close(requests.requested_mwh, matched, "Tracker orders against available historical lots must fill")
        return
    recoverable = np.minimum(headroom, requests.planned_curtailment_mwh)
    close(requests.recoverable_curtailment_mwh, recoverable, "Wrong recoverable curtailment")
    desired = requests.residual_mwh + recoverable
    close(requests.desired_mwh, desired, "Desired correction differs from residual and recoverable curtailment")
    if "binding_limited_desired_mwh" in requests:
        desired = np.clip(desired, -config["plant"]["poi_import_mw"] * 0.25 - binding,
                          config["plant"]["poi_export_mw"] * 0.25 - binding)
        close(requests.binding_limited_desired_mwh, desired, "Filling the order would violate the binding POI limit")
    rounded = np.sign(desired) * np.floor(np.abs(desired) / LOT_MWH + 1e-10) * LOT_MWH
    close(requests.requested_mwh, rounded, "Request fails market-lot rounding")


def check_ida3_evidence(plans, auctions, decisions, requests, recorded, horizon_minutes=120):
    """Rebuild every eligible provisional quantity in the actual solved horizon, across midnight."""
    solved = decisions.loc[decisions.horizon_start_utc.notna()].copy()
    check(~solved.cutoff_utc.duplicated(), "Repeated provisional advisory decision")
    solved["cutoff_utc"] = utc(solved.cutoff_utc)
    solved["start"] = utc(solved.horizon_start_utc)
    solved["end"] = utc(solved.horizon_end_utc)
    submissions = auctions.assign(submitted=utc(auctions.submission_time)).pivot(
        index="interval_id", columns="auction", values="submitted").reindex(columns=["IDA2","IDA3"]).dropna()
    ida2 = plans.loc[plans.auction.eq("IDA2")].set_index("interval_id").reindex(submissions.index)
    check(ida2.optimizer_cutoff_utc.notna() & utc(ida2.optimizer_cutoff_utc).eq(submissions.IDA2),
          "Eligible provisional product missing its IDA2 snapshot")
    # An entirely cancelled IDA3 date range emits no planned-trade column for that auction.
    if "planned_trade_IDA3_mwh" not in ida2:
        check(submissions.empty, "Eligible IDA2 snapshot lacks its IDA3 forecast")
        ida2["planned_trade_IDA3_mwh"] = pd.Series(dtype=float)
    source = submissions.assign(provisional_ida3_source_cutoff_utc=utc(ida2.optimizer_cutoff_utc),
                                provisional_ida3_mwh=ida2.planned_trade_IDA3_mwh).reset_index()
    source["delivery"] = utc(source.interval_id)
    expected = []
    for _, book in source.groupby(["IDA2","IDA3"]):
        first = book.iloc[0]
        valid = solved.loc[solved.cutoff_utc.ge(first.IDA2) & solved.cutoff_utc.lt(first.IDA3)]
        candidates = valid[["cutoff_utc","start","end"]].merge(book, how="cross")
        within = candidates.delivery.ge(candidates.start) & candidates.delivery.lt(candidates.end)
        expected.append(candidates.loc[within, [*KEY, "provisional_ida3_mwh","provisional_ida3_source_cutoff_utc"]])
    cols = [*KEY, "provisional_ida3_mwh","provisional_ida3_source_cutoff_utc"]
    fills = recorded.copy()
    fills["cutoff_utc"] = utc(fills.cutoff_utc)
    actual = fills.set_index(KEY).sort_index()
    theory = pd.concat(expected, ignore_index=True) if expected else fills.iloc[:0][cols]
    theory = theory.set_index(KEY).sort_index()
    check(actual.index.is_unique and len(actual) == len(theory) and actual.index.isin(theory.index).all(),
          "Incorrect set of provisional IDA3 advisory products")
    close(actual.provisional_ida3_mwh, theory.provisional_ida3_mwh, "Incorrect incremental IDA3 forecast")
    check(actual.provisional_ida3_source_auction.eq("IDA2"), "Provisional volume lacks IDA2 provenance")
    check(np.array_equal(utc(actual.provisional_ida3_source_cutoff_utc), utc(theory.provisional_ida3_source_cutoff_utc)),
          "Provisional decision used the wrong IDA2 snapshot")
    check(np.array_equal(utc(actual.delivery_start_utc), utc(actual.index.get_level_values("interval_id"))),
          "Provisional delivery timestamp differs from product")
    value = theory.provisional_ida3_mwh
    groups = value.groupby(level="cutoff_utc")
    gross = value.abs().groupby(level="cutoff_utc").sum()
    if len(solved):
        ds = solved.set_index("cutoff_utc")
        for name, agg in (("provisional_ida3_products", groups.size()),
                          ("provisional_ida3_signed_mwh", groups.sum()), ("provisional_ida3_gross_mwh", gross)):
            close(ds[name], agg.reindex(ds.index, fill_value=0), "Incorrect advisory evidence " + name)
        if "provisional_ida3_source_cutoffs_utc" in ds:
            recorded_cutoffs = ds.provisional_ida3_source_cutoffs_utc.fillna("")
            source_cutoffs = theory.groupby(level="cutoff_utc").provisional_ida3_source_cutoff_utc.agg(
                lambda stamps: ",".join(t.isoformat() for t in sorted(set(stamps)))).astype("string")
            check(recorded_cutoffs.eq(source_cutoffs.reindex(ds.index, fill_value="")),
                  "Decision used the wrong provisional source gate time")
    cuts = value.index.get_level_values("cutoff_utc").to_series(index=value.index)
    starts = utc(value.index.get_level_values("interval_id")).to_series(index=value.index)
    active_session, _ = open_session(cuts, starts)
    direct = value.loc[active_session & starts.le(cuts + pd.Timedelta(minutes=horizon_minutes))]
    if "has_plan" in solved:
        successful = solved.loc[solved.has_plan.eq(True), "cutoff_utc"]
        direct_orders = direct.loc[direct.index.get_level_values("cutoff_utc").isin(successful)]
        req_keys = requests.assign(cutoff_utc=utc(requests.cutoff_utc)).set_index(KEY).index
        check(direct_orders.index.isin(req_keys).all(), "Missing tradable product after provisional advisory solve")
    if len(solved):
        for name, agg in (("tradable_provisional_ida3_products", direct.groupby(level="cutoff_utc").size()),
                          ("tradable_provisional_ida3_signed_mwh", direct.groupby(level="cutoff_utc").sum()),
                          ("tradable_provisional_ida3_gross_mwh", direct.abs().groupby(level="cutoff_utc").sum())):
            close(ds[name], agg.reindex(ds.index, fill_value=0), "Incorrect tradable provisional evidence " + name)
    metrics = {"active_decisions":len(gross), "active_decisions_with_nonzero_volume":int(gross.gt(1e-8).sum()),
               "eligible_decision_product_pairs":len(theory),"distinct_eligible_delivery_products":int(
                   theory.index.get_level_values("interval_id").nunique()),
               "gross_mwh_across_decision_product_pairs":float(value.abs().sum()),
               "maximum_gross_mwh_per_decision":float(gross.max()) if len(gross) else 0.,
               "maximum_absolute_mwh_per_product":float(value.abs().max()) if len(value) else 0.,
               "eligible_tradable_pairs":len(direct),"gross_mwh_on_tradable_pairs":float(direct.abs().sum())}
    return theory, metrics


def check_advisory_inventory(decisions, dispatch, config):
    """Reconstruct the solved grid, the eligible SOC boundary and its planning-only cost."""
    settings = config["xbid"]
    policy = settings.get("planning_horizon_policy", "legacy_remainder_of_day")
    target = settings.get("terminal_soc_policy", "legacy_horizon_end")
    if "planning_horizon_policy" not in decisions:
        check("planning_horizon_policy" not in settings and "terminal_soc_policy" not in settings,
              "Missing XBID horizon and inventory evidence for the configured policy")
        return None  # Archived decisions predate per-boundary SOC diagnostics.
    check(decisions.planning_horizon_policy.eq(policy) & decisions.terminal_soc_policy.eq(target),
          "Recorded XBID horizon or terminal SOC policy differs from configuration")
    step = pd.Timedelta(minutes=15)
    window = pd.Timedelta(minutes=settings["horizon_minutes"])
    cuts = utc(decisions.cutoff_utc)
    midnight = (cuts.dt.tz_convert(ZONE).dt.normalize() + pd.DateOffset(days=1)).dt.tz_convert("UTC")
    in_window = midnight.le(cuts + window)
    check(utc(decisions.next_midnight_utc).eq(midnight) & decisions.midnight_in_trading_window.eq(in_window),
          "Incorrect local midnight or trading-window eligibility")
    delivery_end = utc(dispatch.end).max()
    open_count = pd.Series(0, index=cuts.index)
    last_open_end = cuts.copy()
    for lead in range(1, int(window // step) + 1):
        product = cuts + lead * step
        active, _ = open_session(cuts, product)
        active &= product.lt(delivery_end)
        open_count += active.astype(int)
        last_open_end = last_open_end.where(~active, product + step)
    check(decisions.open_products.eq(open_count), "Incorrect number of open XBID products")
    attempted = open_count.gt(0)
    has_plan = decisions.has_plan.eq(True)
    check(~has_plan | attempted, "Advisory solution with no open products")
    start = cuts + step
    if policy == "trading_window":
        end = (cuts + (int(window // step) + 1) * step).clip(upper=delivery_end)
    elif policy == "legacy_remainder_of_day":
        end = midnight.where(midnight.ge(last_open_end), last_open_end).clip(upper=delivery_end)
    else:
        raise ValueError(f"Unknown advisory horizon policy {policy}")
    check(utc(decisions.horizon_start_utc).eq(start.where(attempted)) | (~attempted & decisions.horizon_start_utc.isna()),
          "Advisory horizon starts outside the locked quarter boundary")
    check(utc(decisions.horizon_end_utc).eq(end.where(attempted)) | (~attempted & decisions.horizon_end_utc.isna()),
          "Advisory horizon end differs from the configured physical window")
    close(decisions.horizon_intervals, ((end - start) / step).where(attempted, 0), "Incorrect number of MPC quarters")
    mpc = MpcSettings.from_config(config)
    if target == "midnight_in_trading_window":
        applied = attempted & in_window & midnight.between(start, end)
        boundary = midnight
    elif target == "legacy_horizon_end":
        applied = attempted & (mpc.terminal_inventory_mode == "soft_target")
        boundary = end
    else:
        raise ValueError(f"Unknown advisory SOC policy {target}")
    check(decisions.soft_target_applied.eq(applied), "Incorrect advisory soft-target activation")
    fields = ["soft_target_boundary_index", "soft_target_boundary_utc", "soft_target_energy_mwh"]
    check(decisions.loc[~applied, fields].isna().all().all(), "Inactive SOC target has boundary evidence")
    check(utc(decisions.loc[applied, "soft_target_boundary_utc"]).eq(boundary[applied]),
          "Advisory soft SOC target applied at the wrong time")
    close(decisions.loc[applied, "soft_target_boundary_index"], ((boundary - start) / step)[applied],
          "Advisory soft SOC target has the wrong boundary index")
    target_mwh = config["battery"]["capacity_mwh"] * mpc.terminal_soc_target_percent / 100
    close(decisions.loc[applied, "soft_target_energy_mwh"], target_mwh, "Incorrect SOC target energy")
    valued = applied & has_plan
    predicted = decisions.soft_target_forecast_energy_mwh
    check(predicted[~valued].isna(), "Forecast SOC recorded without a solved active target")
    check(decisions.loc[~has_plan, "soft_target_cost_eur"].isna(), "Unsolved advisory recorded a target cost")
    close(decisions.loc[has_plan & ~applied, "soft_target_cost_eur"], 0, "Inactive SOC target charged a cost")
    penalty = mpc.terminal_inventory_penalty_eur_per_mwh
    close(decisions.loc[valued, "soft_target_cost_eur"], penalty * (predicted[valued] - target_mwh).abs(),
          "Advisory SOC cost differs from the forecast boundary deviation")
    fixed = valued & boundary.eq(start)
    close(predicted[fixed], decisions.loc[fixed, "projected_energy_mwh"], "Wrong inventory at the locked boundary")
    return dict(planning_horizon_policy=policy, terminal_soc_policy=target, horizon_minutes=settings["horizon_minutes"],
                attempted=int(attempted.sum()), solved=int(has_plan.sum()), solved_with_target=int(valued.sum()),
                solved_with_target_at_locked_boundary=int(fixed.sum()), target_energy_mwh=target_mwh,
                terminal_inventory_penalty_eur_per_mwh=penalty)


def check_physics(d, config, battery_parameters=None):
    """Check plant and battery identities independently against each realized quarter-hour."""
    battery = config["battery"]
    if battery_parameters is None:
        battery_parameters = battery_parameters_from_config(battery)
    plant = config["plant"]
    tol = max(1e-6, config["execution"].get("validation_physical_absolute_tolerance", 1e-6))
    starts, ends = utc(d.start), utc(d.end)
    window = config["continuous_optimization"]
    start = pd.Timestamp(window["start_date"], tz=ZONE)
    end = pd.Timestamp(window["end_date"], tz=ZONE) + pd.DateOffset(days=1)
    expected_grid = pd.date_range(start, end, freq="15min", inclusive="left").tz_convert("UTC")
    check(pd.Index(starts).equals(expected_grid), "Missing or duplicated delivery quarter")
    check(starts.dt.tz_convert(ZONE).dt.strftime("%Y-%m-%d").eq(d.delivery_day.astype(str)), "Delivery date mismatch")
    check(((ends - starts) == pd.Timedelta(minutes=15)), "Wrong interval length")
    close(d.duration_hours, 0.25, "Wrong settlement duration")
    check(~d.interval_id.duplicated(), "Non-unique delivery products")
    check(utc(d.interval_id).eq(starts), "Dispatch product differs from delivery start")
    charge, discharge = d.charge_mw, d.discharge_mw
    check(charge.between(-tol, battery["max_power_mw"] + tol)
          & discharge.between(-tol, battery["max_power_mw"] + tol), "Battery outside power limits")
    check(np.minimum(charge, discharge) <= tol, "Simultaneous charging and discharging")
    check(d.curtailment_mw.ge(-tol) & d.curtailment_mw.le(d.pv_ac_mw + tol), "Curtailment outside available PV")
    close(d.pv_injection_mw, d.pv_ac_mw - d.curtailment_mw, "PV allocation mismatch", tol)
    close(d.grid_mw, d.pv_injection_mw + discharge - charge, "Physical POI balance mismatch", tol)
    check(d.grid_mw.between(-plant["poi_import_mw"] - tol, plant["poi_export_mw"] + tol), "POI limit exceeded")
    energy = d.energy_start_mwh * (1 - battery["self_discharge_per_hour"]) ** 0.25
    energy += (charge * battery_parameters.eta_charge - discharge / battery_parameters.eta_discharge) * 0.25
    energy_tol = max(tol, config["execution"].get("validation_battery_energy_balance_tolerance_mwh", tol))
    close(d.energy_end_mwh, energy, "Battery energy equation mismatch", energy_tol)
    close(d.energy_start_mwh.to_numpy()[1:], d.energy_end_mwh.to_numpy()[:-1], "Battery did not carry across decisions", energy_tol)
    cap = battery["capacity_mwh"]
    close(d.energy_start_mwh.iloc[0], cap * config["state"]["initial_soc_percent"] / 100, "Initial SoC mismatch", tol)
    check(np.r_[d.energy_start_mwh, d.energy_end_mwh].min() >= cap * battery["soc_min_percent"] / 100 - tol
          and np.r_[d.energy_start_mwh, d.energy_end_mwh].max() <= cap * battery["soc_max_percent"] / 100 + tol, "SoC boundary breached")
    close(d.throughput_mwh, 0.25 * (charge + discharge), "Battery throughput mismatch", tol)
    wear = degradation_settings_from_config(config).cost_eur_per_mwh_throughput
    close(d.degradation_eur, d.throughput_mwh * wear, "Wear cost mismatch")
    return wear


def venue_volumes(d, trades, column):
    return d.interval_id.map(trades.groupby("interval_id")[column].sum()).fillna(0.)


def check_fee_schedule(trades, settings):
    """Integrate the configured marginal tariff independently in transaction-month order."""
    mode = settings.get("mode", "none")
    if mode in {"none", "flat"}:
        fee = settings.get("flat_eur_per_mwh", 0) if mode == "flat" else 0
        close(trades.transaction_fee_eur, trades.quantity_mwh.abs() * fee, "Per-trade fee mismatch")
        return
    check(mode == "gme_real", "Unknown transaction-fee convention")
    rows = trades.assign(submitted=utc(trades.submission_time)).sort_values(["submitted", "trade_id"])
    months = rows.submitted.dt.tz_convert(settings["timezone"]).dt.strftime("%Y-%m")
    check(months.eq(rows.transaction_month), "Incorrect transaction month for fees")
    starting = settings.get("initial_state", {}).get("monthly_volume_mwh", {})
    for month, tx in rows.groupby(months):
        applicable = [tariff for tariff in settings["tariffs"]
                      if str(tariff["valid_from"])[:7] <= month <= str(tariff["valid_to"])[:7]]
        check(len(applicable) == 1, "Missing or ambiguous GME tariff")
        tariff = applicable[0]
        gross = tx.quantity_mwh.abs()
        after = starting.get(month, 0.) + gross.cumsum()
        before = after - gross
        close(before, tx.monthly_volume_before_mwh, "Incorrect starting fee volume")
        close(after, tx.monthly_volume_after_mwh, "Incorrect ending fee volume")
        check(tx.tariff_version.eq(tariff["version"]), "Incorrect transaction tariff")
        total = np.zeros(len(tx))
        low = 0.
        for high, rate in zip([*tariff["thresholds_mwh"], np.inf], tariff["marginal_eur_per_mwh"], strict=True):
            total += rate * np.maximum(0., np.minimum(after, high) - np.maximum(before, low))
            low = high
        close(tx.transaction_fee_eur, total, "Per-trade fee differs from marginal tariff")


def check_auction_plans(plans, solves, dispatch, battery, tol):
    """Compare future auction throughput with the budget available at its virtual boundary."""
    budget = 2 * battery["capacity_mwh"] * battery["daily_cycle_limit_efc"]
    past = dispatch.set_index(utc(dispatch.start))
    details = {(row["delivery_day"], row["current_auction"]): row for row in solves}
    groups = plans.groupby(["delivery_day","auction"])
    check(set(groups.groups) == set(details), "Missing auction plan in cycle audit")
    checked = []
    carried = 0
    for (day, auction), plan in groups:
        solve = details[(day, auction)]
        if solve.get("fallback_applied"):
            check(plan.plan_status.eq("previous_plan_after_infeasible_reoptimization"),
                  "Retained plan lacks fallback provenance")
            carried += 1
            continue
        boundary = utc(plan.interval_start_utc).min()
        day_start = pd.Timestamp(day, tz=ZONE).tz_convert("UTC")
        prefix = pd.DataFrame(solve["locked_prefix_projection"])
        arrived = boundary if prefix.empty else utc(prefix.start).min()
        observed = past.loc[(past.index >= day_start) & (past.index < arrived)]
        used = float(observed.throughput_mwh.sum())
        if not prefix.empty:
            in_day = prefix.loc[utc(prefix.start).between(day_start, boundary, inclusive="left")]
            hours = (utc(in_day.end) - utc(in_day.start)).dt.total_seconds() / 3600
            used += float(((in_day.charge_mw + in_day.discharge_mw) * hours).sum())
        duration = (utc(plan.interval_end_utc) - utc(plan.interval_start_utc)).dt.total_seconds() / 3600
        planned = float(((plan.charge_mw + plan.discharge_mw) * duration).sum())
        remaining = max(0., budget-used)
        check(planned <= remaining+tol, f"Auction cycle budget exceeded for {day} {auction}: {planned} > {remaining}")
        checked.append({"delivery_day":day, "auction":auction,"used_at_boundary_mwh":used,
                        "remaining_mwh":remaining,"planned_mwh":planned})
    return checked, carried


def check_market_prices(config, dispatch, auctions):
    """Compare the ledger to each cleared product and the actual NORD settlement series."""
    root = Path(config["_project_root"])
    market = config["gme_oracle_experiment"]
    check(market.get("zone", "NORD") == "NORD" and market.get("timezone", ZONE) == ZONE,
          "XBID audit supports NORD and Europe/Rome delivery dates")
    catalog = root / market["price_database"]
    settlement = root / config["settlement"]["database_path"]
    check(catalog == settlement, "Expected common pinned settlement and auction catalog")
    with duckdb.connect(str(catalog), read_only=True) as conn:
        raw = conn.execute("""
            SELECT dataset, product_start, value
            FROM current_api_records WHERE zone='NORD' AND unit='EUR/MWh'
            AND ((provider='gme' AND dataset IN ('day_ahead_prices','ida1_prices','ida2_prices','ida3_prices'))
                 OR (provider='terna' AND dataset='imbalance_prices'))
            AND product_start >= ? AND product_start < ?
            """, [utc(dispatch.start).iloc[0], utc(dispatch.end).iloc[-1]]).df()
    check(~raw.duplicated(["dataset","product_start"]), "Ambiguous pinned price")
    series = raw.pivot(index="product_start", columns="dataset", values="value")
    close(dispatch.imbalance_price_eur_mwh, series.imbalance_prices.reindex(utc(dispatch.start)),
          "Settlement differs from the pinned Terna data")
    for name in market["participating_auctions"]:
        selected = auctions.loc[auctions.auction.eq(name)]
        binding = pd.Series(selected.price_eur_per_mwh.to_numpy(), index=utc(selected.interval_id))
        dataset = market["auction_datasets"][name]["dataset"]
        expected = series[dataset].dropna() if dataset in series else pd.Series(dtype=float)
        if name == "DA" and len(expected):
            # Before the switch, one hourly native award price applies to four delivery quarters.
            hourly = expected.index < pd.Timestamp("2025-10-01", tz=ZONE)
            hours = expected.loc[hourly]
            check((hours.index.minute == 0), "Pre-switch DA series contains non-hourly native prices")
            if len(hours):
                expected = pd.concat([expected.loc[~hourly], *(hours.set_axis(hours.index + pd.Timedelta(minutes=m))
                                      for m in (0, 15, 30, 45))])
        check(binding.index.is_unique and len(binding) == len(expected), "Missing or duplicated binding " + name + " products")
        close(binding.sort_index(), expected.reindex(binding.sort_index().index),
              "Auction prices differ from the pinned GME products for " + name)


def check_chronos_prices(root, arm, config, auctions, provider=None, *, delivery_days=None):
    """Cross-check every attempted auction's information set with the pinned model database."""
    if provider is None:
        provider = json.loads((root / "json/input_provenance.json").read_text())["energy_price_forecasts"]
    catalog = Path(config["_project_root"]) / config["energy_price_forecast"]["chronos_database"]
    with catalog.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    check(provider["kind"] == "chronos2_gate_database" and provider["forecast_is_oracle"] is False
          and provider["point"] == "median_0.5" and digest == provider["sha256"],
          "Chronos archive differs from the pinned forecast provider")
    check(json.loads(catalog.with_suffix(".manifest.json").read_text())["sha256"] == digest,
          "Chronos checksum differs from archive manifest")
    with duckdb.connect(str(catalog), read_only=True) as db:
        metadata = json.loads(db.execute("SELECT document FROM metadata").fetchone()[0])
        check(metadata["model"] == "chronos2" and metadata["labels_included"] is False
              and metadata["status"] == "complete", "Forecast database contains an unexpected model or labels")
        curves = db.execute("""
            SELECT DISTINCT delivery_day::VARCHAR AS day, decision_gate AS gate, target_auction AS market,
                            decision_at_utc, request_sha256, run_identity
            FROM forecasts WHERE delivery_day BETWEEN ? AND ?
            """, [auctions.delivery_day.min(), auctions.delivery_day.max()]).df()
    curve_index = curves.set_index(["day","gate","market"])
    check(curve_index.index.is_unique, "Multiple Chronos request identities for one gate and delivery day")
    days = auctions.assign(submitted=utc(auctions.submission_time), published=utc(auctions.publication_time))
    sessions = days.groupby(["delivery_day","auction"]).agg(submitted=("submitted","first"), published=("published","first"))
    seen, da_requests, requests_by_gate = set(), {}, {}
    forecast_count, known_count = 0, 0
    attempts = json.loads((arm / "json/optimization_attempts.json").read_text())
    if delivery_days is not None:
        attempts = [entry for entry in attempts if entry["delivery_day"] in delivery_days]
    for attempt in attempts:
        day, gate = attempt["delivery_day"], attempt["current_auction"]
        seen.add((day, gate))
        cutoff = pd.Timestamp(attempt["cutoff_utc"])
        check(attempt["auction_price_information"] == "causal_point_forecast"
              and pd.Timestamp(attempt["price_forecast_cutoff_utc"]) == cutoff
              and sessions.at[(day,gate),"submitted"] == cutoff, "Auction forecast cutoff mismatch")
        targets = attempt["auction_price_forecasts"]
        check(set(targets) == set(sessions.loc[day].index), "Missing auction price evidence")
        for target, info in targets.items():
            published = sessions.at[(day,target), "published"]
            if published <= cutoff:
                check(target != gate and info["source"] == "published_actual_clearing_price",
                      "Published historical auction was misclassified")
                known_count += 1
                continue
            curve = curve_index.loc[(day,gate,target)]
            check(info["source"] == "chronos2_gate_database" and info["decision_gate"] == gate
                  and pd.Timestamp(info["forecast_decision_at_utc"]) == cutoff and curve.decision_at_utc == cutoff
                  and info["database_sha256"] == digest and info["request_sha256"] == curve.request_sha256
                  and info["run_identity"] == curve.run_identity, "Auction attempt differs from the gate-specific Chronos request")
            if target == gate == "DA":
                da_requests[day] = curve.request_sha256
            requests_by_gate[f"{day}/{gate}/{target}"] = curve.request_sha256
            forecast_count += 1
    check(seen == set(sessions.index), "Missing attempted auction decisions in Chronos audit")
    return {"provider":"chronos2_gate_database", "point":"median_0.5", "database_sha256":digest,
            "attempts":len(attempts), "verified_chronos_curves":forecast_count,
            "already_published_curves":known_count, "da_requests_by_delivery_day":da_requests,
            "requests_sha256":hashlib.sha256(json.dumps(requests_by_gate, sort_keys=True).encode()).hexdigest(),
            "unique_gate_target_requests":len(requests_by_gate)}


def audit_arm(root, label, *, forecast_provider=None):
    arm = root / "runs" / label
    config = json.loads((root / "arm_configs" / (label + ".json")).read_text())
    check(json.loads((arm / "json/manifest.json").read_text())["status"] == "complete", "Replay incomplete")
    csv = arm / "csv"
    # The multi-period audit verifies the original per-quarter PV and price array hashes.
    d = pd.read_csv(csv / "realized_dispatch.csv",
                    float_precision="round_trip" if forecast_provider is not None else None)
    trades = pd.read_csv(csv / "accepted_trades.csv", dtype={"trade_id": str})
    battery_parameters = battery_parameters_from_config(config["battery"])
    wear = check_physics(d, config, battery_parameters)
    check_fee_schedule(trades, config.get("transaction_fees", {}))
    check(~trades.trade_id.duplicated() & trades.interval_id.isin(d.interval_id), "Invalid or duplicate trade identity")
    close(trades.cashflow_eur, trades.quantity_mwh * trades.price_eur_per_mwh, "Trade cash differs from qty × price")
    auctions = trades.loc[trades.auction.ne("XBID")]
    xbid = trades.loc[trades.auction.eq("XBID")]
    check(auctions.auction.isin({"DA", "IDA1", "IDA2", "IDA3"} if label.startswith("all_auctions") else {"DA"}),
          "Unexpected auction for this arm")
    check(utc(auctions.submission_time).lt(utc(auctions.publication_time)) & utc(auctions.submission_time).lt(utc(auctions.interval_id)),
          "Auction publication or delivery preceded submission")
    check_market_prices(config, d, auctions)
    aq = venue_volumes(d, auctions, "quantity_mwh")
    xq = venue_volumes(d, xbid, "quantity_mwh")
    ac = venue_volumes(d, auctions, "cashflow_eur")
    xc = venue_volumes(d, xbid, "cashflow_eur")
    xf = venue_volumes(d, xbid, "transaction_fee_eur")
    fees = venue_volumes(d, trades, "transaction_fee_eur")
    close(d.net_position_mwh, aq + xq, "Net position differs from fills and auctions")
    close(d.grid_target_mw * 0.25, aq + xq, "Greedy controller failed to target binding position")
    close(d.auction_revenue_eur, ac, "Auction cash differs from auction ledger")
    close(d.transaction_fee_eur, fees, "Transaction fees differ from trade ledger")
    imbalance = d.grid_mw * 0.25 - aq - xq
    close(d.imbalance_mwh, imbalance, "Imbalance differs from physical export less commitments")
    settlement = imbalance.clip(lower=0) * d.imbalance_price_eur_mwh + imbalance.clip(upper=0) * d.get("imbalance_negative_price_eur_mwh", d.imbalance_price_eur_mwh)
    close(d.imbalance_cashflow_eur, settlement, "Settlement cash mismatch")
    close(d.import_fee_eur, (-d.grid_mw).clip(lower=0) * .25 * config["trading"]["grid_import_fee_eur_per_mwh"], "Import fee mismatch")
    net = ac + xc + settlement - fees - d.import_fee_eur - d.degradation_eur - d.imbalance_penalty_eur
    close(d.net_profit_eur, net, "Realized profit mismatch")
    enabled = "_xbid_" in label
    seed = int(label.rsplit("_",1)[1]) if enabled else None
    request_daily = pd.DataFrame()
    extra = {"chronos":check_chronos_prices(root, arm, config, auctions, forecast_provider),
             "wear_eur_per_mwh_ac_throughput":float(wear)}
    if forecast_provider is not None:
        extra["auction_products_by_day"] = {
            day: frame.groupby("auction").size().to_dict() for day, frame in auctions.groupby("delivery_day")
        }
    battery = config["battery"]
    if battery.get("daily_cycle_limit_efc") is not None:
        plans = pd.read_csv(csv / "expected_dispatch_plans.csv")
        solves = json.loads((arm / "json/solves.json").read_text())
        checked, retained = check_auction_plans(plans, solves, d, battery,
            max(1e-6, config["execution"].get("validation_physical_absolute_tolerance", 1e-6)))
        extra.update(auction_cycle_checks=checked, retained_auction_plans=retained)
    if enabled:
        check(config["xbid"]["seed"] == seed, "Unexpected seed in resolved configuration")
        requests = pd.read_csv(csv / "xbid_requests.csv")
        fills = pd.read_csv(csv / "xbid_fills.csv", dtype={"offer_id":str, "source_id":str, "trade_id":str},
                            float_precision="round_trip")
        decisions = pd.read_csv(csv / "xbid_decisions.csv", dtype={"failure_reason": "string"})
        inventory = check_advisory_inventory(decisions, d, config)
        if inventory is not None:
            extra["advisory_inventory"] = inventory
        preflight = json.loads((root / "preflight.json").read_text())
        pool = json.loads((arm / "json/xbid_market.json").read_text())
        check(pool["records_sha256"] == preflight["xbid_market"]["records_sha256"]
              and pool["seed"] == seed, "Historical liquidity fingerprint or seed differs from preflight")
        extra["xbid_records_sha256"] = pool["records_sha256"]
        solved = decisions.loc[decisions.has_plan.eq(True)]
        if len(solved):
            model = config["pv"]["forecast_replacement"]["models_by_farm"][str(config["farm_id"])]
            check(solved.pv_forecast_model.eq(model["name"]) & solved.pv_forecast_model.eq(preflight["model"]),
                  "Unexpected advisory PV model")
            available = utc(solved.pv_forecast_available_at_utc)
            issue = utc(solved.pv_forecast_vintage_utc)
            cutoff = utc(solved.cutoff_utc)
            lag = pd.Timedelta(hours=config["source"]["availability_lag_hours"])
            check(available.eq(issue + lag) & available.le(cutoff), "Ineligible advisory weather vintage")
            cadence = pd.Timedelta(hours=config["source"]["cycle_cadence_hours"])
            check(issue.eq((cutoff-lag).dt.floor(cadence)), "Adviser missed the latest released weather issue")
            check(solved.model_issue_context_hours.eq(48) & solved.model_issue_context_weather_sha256.str.fullmatch("[0-9a-f]{64}"),
                  "Incomplete advisory model issue context")
            extra.update(verified_advisory_forecasts=len(solved), forecast_model=model["name"])
            close(solved.current_binding_position_mwh,
                  solved.current_interval_id.map(d.set_index("interval_id").net_position_mwh),
                  "Advisory projection used a provisional commitment in the locked current quarter")
        close(d.auction_position_mwh, aq, "Auction position mismatch")
        close(d.xbid_position_mwh, xq, "XBID position mismatch")
        close(d.xbid_cashflow_eur, xc, "XBID cash differs from per-product trade ledger")
        close(d.xbid_fee_eur, xf, "XBID fees differ from per-product trade ledger")
        check(~fills.trade_id.duplicated() & fills.trade_id.isin(xbid.trade_id), "Unknown or duplicated simulated fill ID")
        check(len(fills) == len(xbid), "Fill and binding ledgers differ in size")
        booked = xbid.set_index("trade_id").reindex(fills.trade_id)
        check(np.array_equal(booked.interval_id, fills.interval_id), "Fill booked for wrong product")
        check(utc(fills.cutoff_utc).array.equals(utc(booked.submission_time).array)
              and utc(booked.submission_time).array.equals(utc(booked.publication_time).array),
              "XBID fill must become binding at its decision time")
        for source, expected in (("signed_mwh", "quantity_mwh"), ("price_eur_per_mwh", "price_eur_per_mwh"),
                                 ("cashflow_eur", "cashflow_eur"), ("transaction_fee_eur", "transaction_fee_eur")):
            close(fills[source], booked[expected], "XBID booking differs from matched leg")
        database = Path(config["_project_root"]) / config["xbid"]["database"]
        check_source_fills(fills, database)
        overlay = None
        if label.startswith("all_auctions_xbid_"):
            if battery.get("daily_cycle_limit_efc") is None:
                plans = pd.read_csv(csv / "expected_dispatch_plans.csv")
            overlay, extra["ida3_planning"] = check_ida3_evidence(plans, auctions, decisions, requests,
                pd.read_csv(csv / "xbid_provisional_ida3.csv"), config["xbid"]["horizon_minutes"])
        check_requests(requests, fills, decisions, d, auctions, config, overlay)
        valid = requests.loc[requests.requested_mwh.ne(0)].copy()
        valid["delivery_day"] = utc(valid.delivery_start_utc).dt.tz_convert(ZONE).dt.strftime("%Y-%m-%d")
        valid["requested_lots_mwh"] = valid.requested_mwh.abs()
        valid["full"] = valid.filled_mwh.abs().sub(valid.requested_lots_mwh).abs().le(1e-8)
        valid["partial"] = valid.filled_mwh.ne(0) & ~valid.full
        valid["unfilled"] = valid.filled_mwh.eq(0)
        request_daily = valid.groupby("delivery_day").agg(requested_mwh=("requested_lots_mwh", "sum"),
            requests=("requested_mwh", "size"), full_requests=("full","sum"),
            partial_requests=("partial","sum"), unfilled_requests=("unfilled","sum"))
        extra.update(advisory_decisions=len(decisions), historical_legs_used=len(fills),
                     advisory_statuses=decisions.status.value_counts().to_dict())
    else:
        check(xbid.empty, "XBID execution found in baseline")
    daily = pd.DataFrame(dict(delivery_day=d.delivery_day, pv_mwh=d.pv_ac_mw * 0.25,
        signed_imbalance_mwh=imbalance, surplus_mwh=imbalance.clip(lower=0), shortfall_mwh=(-imbalance).clip(lower=0),
        abs_imbalance_mwh=imbalance.abs(), curtailment_mwh=d.curtailment_mw * 0.25,
        charge_mwh=d.charge_mw * 0.25, discharge_mwh=d.discharge_mw * 0.25,
        throughput_mwh=d.throughput_mwh, wear_eur=d.degradation_eur, fees_eur=fees + d.import_fee_eur,
        auction_fees_eur=fees-xf, xbid_fees_eur=xf, import_fees_eur=d.import_fee_eur,
        auction_cash_eur=ac, xbid_cash_eur=xc, imbalance_cash_eur=settlement,
        imbalance_penalty_eur=d.imbalance_penalty_eur, net_profit_eur=net))
    for venue in ("DA","IDA1","IDA2","IDA3"):
        venue_trades = auctions.loc[auctions.auction.eq(venue)]
        daily[venue.lower()+"_cash_eur"] = venue_volumes(d, venue_trades, "cashflow_eur")
        daily[venue.lower()+"_sold_mwh"] = venue_volumes(d, venue_trades.loc[venue_trades.quantity_mwh.gt(0)], "quantity_mwh")
        daily[venue.lower()+"_bought_mwh"] = -venue_volumes(d, venue_trades.loc[venue_trades.quantity_mwh.lt(0)], "quantity_mwh")
    daily["auction_gross_mwh"] = d.interval_id.map(auctions.quantity_mwh.abs().groupby(auctions.interval_id).sum()).fillna(0.)
    daily["xbid_bought_mwh"] = venue_volumes(d, xbid.loc[xbid.quantity_mwh.lt(0)], "quantity_mwh").abs()
    daily["xbid_sold_mwh"] = venue_volumes(d, xbid.loc[xbid.quantity_mwh.gt(0)], "quantity_mwh")
    daily["xbid_buy_cash_eur"] = venue_volumes(d, xbid.loc[xbid.quantity_mwh.lt(0)], "cashflow_eur")
    daily["xbid_sell_cash_eur"] = venue_volumes(d, xbid.loc[xbid.quantity_mwh.gt(0)], "cashflow_eur")
    daily = daily.groupby("delivery_day").sum().join(request_daily)
    for name in ("requested_mwh","requests","full_requests","partial_requests","unfilled_requests"):
        daily[name] = daily[name].fillna(0) if name in daily else 0
    daily["filled_mwh"] = daily.xbid_bought_mwh + daily.xbid_sold_mwh
    daily["total_gross_traded_mwh"] = daily.auction_gross_mwh + daily.filled_mwh
    daily["unfilled_mwh"] = (daily.requested_mwh - daily.filled_mwh).clip(lower=0)
    daily["actual_efc"] = daily.throughput_mwh / (2 * battery["capacity_mwh"])
    daily["actual_internal_efc"] = (
        battery_parameters.eta_charge * daily.charge_mwh + daily.discharge_mwh / battery_parameters.eta_discharge
    ) / (2 * battery_parameters.capacity_mwh)
    daily["closing_soc_pct"] = 100 * d.groupby("delivery_day").energy_end_mwh.last() / battery["capacity_mwh"]
    close(daily.xbid_buy_cash_eur+daily.xbid_sell_cash_eur, daily.xbid_cash_eur, "XBID directional cash mismatch")
    published = pd.read_csv(csv / "daily_kpis.csv").set_index("delivery_day")
    check(daily.index.equals(published.index), "Mismatch in daily ledger reporting dates")
    for ours, theirs in (("net_profit_eur","net_profit_eur"),("auction_cash_eur","auction_revenue_eur"),
                         ("imbalance_cash_eur","imbalance_cashflow_eur"),("abs_imbalance_mwh","absolute_imbalance_mwh"),
                         ("pv_mwh","pv_realized_energy_mwh"),("curtailment_mwh","curtailment_mwh")):
        close(daily[ours], published[theirs], "Daily reconciliation failed for " + ours, 2e-5)
    extra.update(auction_trades=len(auctions), initial_soc_mwh=d.energy_start_mwh.iloc[0],
                 final_soc_mwh=d.energy_end_mwh.iloc[-1],
                 min_soc_mwh=d.energy_end_mwh.min(), max_soc_mwh=d.energy_end_mwh.max(),
                 days_exceeding_2_efc=int(daily.actual_efc.gt(2+1e-8).sum()))
    daily.insert(0, "arm", label)
    return daily.reset_index(), extra, d.set_index("interval_id")[["pv_ac_mw","imbalance_price_eur_mwh"]]


def plot_comparison(root, daily, baselines, seed_arms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import AutoDateLocator, DateFormatter

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6.8), layout="constrained")
    for ax, metric in zip(axes, ["abs_imbalance_mwh", "net_profit_eur"]):
        series = daily.pivot(index="delivery_day", columns="arm", values=metric)
        series.index = pd.to_datetime(series.index)
        if metric == "net_profit_eur":
            series = series.sub(series[baselines[0]], axis=0).cumsum()
        seed_paths = series.loc[:, seed_arms]
        ax.fill_between(series.index, seed_paths.min(axis=1), seed_paths.max(axis=1),
                        color="#00818b", alpha=.19, label="XBID seed range")
        ax.plot(series.index, seed_paths.median(axis=1), color="#007680", lw=1.9, label=f"{DISPLAY[baselines[0]]} + XBID median")
        if "da_only" in baselines:
            ax.plot(series.index, series.da_only, color="#444444", lw=1.25, ls=":", label="DA only")
        ax.plot(series.index, series.all_auctions, color="#aa4814", lw=1.5, label="DA + all IDAs")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dedede", lw=.7)
    axes[0].set_title("Daily absolute imbalance", loc="left")
    axes[0].set_ylabel("MWh")
    axes[1].set_title(f"Cumulative operating profit relative to {DISPLAY[baselines[0]]}", loc="left")
    axes[1].set_ylabel("EUR")
    axes[1].set_xlabel("Local delivery date")
    axes[1].xaxis.set_major_locator(AutoDateLocator(minticks=4, maxticks=8))
    axes[1].xaxis.set_major_formatter(DateFormatter("%d %b"))
    axes[0].legend(loc="upper left", ncol=2, frameon=False)
    fig.suptitle("Farm 910 · July 2026 · Simulated XBID corrections", fontsize=15)
    fig.savefig(root / "daily_comparison.png", dpi=165)
    plt.close(fig)


def verify_reused_control(root, matched):
    receipt_path = root / "reused_control.json"
    if not receipt_path.is_file():
        return None
    receipt = json.loads(receipt_path.read_text())
    check(receipt["arm"] == matched, "Reused trajectory must be the matched control")
    source_name = receipt["source_run"]
    check(source_name not in ("", ".", "..", root.name) and Path(source_name).name == source_name,
          "Invalid reused control source run")
    origin = root.parent / source_name
    original = json.loads((origin / "manifest.json").read_text())
    check(original["status"] == "complete" and matched in original["completed"] and
          original["git_revision"] == receipt["source_git_revision"], "Reused control source manifest mismatch")
    for directory in (root, origin):
        manifest = json.loads((directory / "manifest.json").read_text())
        preflight = json.loads((directory / "preflight.json").read_text())
        config = json.loads((directory / "arm_configs" / f"{matched}.json").read_text())
        check(preflight["input_fingerprint"] == manifest["identity"]["inputs"] == receipt["input_fingerprint"],
              "Reused control input fingerprint mismatch")
        check(file_sha256(directory / "prepared.pkl") == preflight["prepared_sha256"] == receipt["prepared_sha256"],
              "Reused control prepared inputs mismatch")
        check(_configuration_fingerprint(config) == receipt["config_fingerprint"], "Reused control resolved configuration mismatch")
        run = directory / "runs" / matched
        for filename in ("manifest.json", "replay_identity.json"):
            identity = json.loads((run / "json" / filename).read_text())
            check(all(identity[key] == receipt[key] for key in ("input_fingerprint", "config_fingerprint")),
                  "Reused control replay identity mismatch")
        files = {path.relative_to(run).as_posix():path for path in run.rglob("*") if path.is_file()}
        check(files.keys() == receipt["files_sha256"].keys(), "Reused control receipt has an incomplete file inventory")
        for name, path in files.items():
            check(file_sha256(path) == receipt["files_sha256"][name], "Reused control file checksum mismatch for " + name)
    return dict(receipt, verified_file_count=len(receipt["files_sha256"]))


def report(root):
    """Write July KPI tables after the matched ledgers and common inputs pass."""
    root = Path(root)
    configured = {path.stem for path in (root / "arm_configs").glob("*.json")}
    arms = ALL_AUCTION_ARMS if "all_auctions_xbid_43" in configured else ARMS
    check(configured == set(arms), "Incomplete or unknown comparison arm set")
    seed_arms = [arm for arm in arms if "_xbid_" in arm]
    baselines = [arm for arm in arms if arm not in seed_arms]
    matched = baselines[0]
    reused = verify_reused_control(root, matched)
    audit = {}
    days = []
    reference = None
    for arm in arms:
        frames, checks, realized = audit_arm(root, arm)
        if reference is None:
            reference = realized
        else:
            check(realized.index.equals(reference.index), "Compared arms have different delivery grids")
            close(realized, reference, "Compared arms have different realized PV or imbalance prices")
        audit[arm] = checks
        days.append(frames)
    da_forecasts = audit[matched]["chronos"]
    for arm in arms[1:]:
        close(audit[arm]["wear_eur_per_mwh_ac_throughput"], audit[matched]["wear_eur_per_mwh_ac_throughput"],
              "Compared arms used different AC throughput wear rates")
        check(audit[arm]["chronos"]["database_sha256"] == da_forecasts["database_sha256"]
              and audit[arm]["chronos"]["da_requests_by_delivery_day"] == da_forecasts["da_requests_by_delivery_day"],
              "Compared arms used different Chronos archives or DA requests")
    for arm in seed_arms:
        check(audit[arm]["chronos"]["requests_sha256"] == da_forecasts["requests_sha256"],
              "XBID and its matched control used different gate-target Chronos curves")
    policy_fields = ("planning_horizon_policy", "terminal_soc_policy", "horizon_minutes",
                     "target_energy_mwh", "terminal_inventory_penalty_eur_per_mwh")
    policies = {tuple(audit[arm].get("advisory_inventory", {}).get(field) for field in policy_fields)
                for arm in seed_arms}
    check(len(policies) == 1, "Compared XBID seeds used different advisory inventory policies")
    daily = pd.concat(days, ignore_index=True)
    numeric = daily.columns.difference(["arm", "delivery_day", "closing_soc_pct"])
    monthly = daily.groupby("arm", sort=False)[numeric].sum()
    by_arm = daily.groupby("arm", sort=False)
    monthly["max_daily_efc"] = by_arm.actual_efc.max()
    monthly["days_above_2_efc"] = daily.actual_efc.gt(2+1e-8).groupby(daily.arm).sum()
    monthly["terminal_soc_pct"] = by_arm.closing_soc_pct.last()
    monthly["abs_imbalance_pct_pv"] = 100 * monthly.abs_imbalance_mwh / monthly.pv_mwh
    monthly["curtailment_pct_pv"] = 100 * monthly.curtailment_mwh / monthly.pv_mwh
    monthly["fill_volume_pct"] = 100 * monthly.filled_mwh / monthly.requested_mwh.where(monthly.requested_mwh > 0)
    if "da_only" in baselines:
        monthly["delta_net_vs_da_eur"] = monthly.net_profit_eur - monthly.at["da_only","net_profit_eur"]
        monthly["delta_abs_imbalance_vs_da_mwh"] = monthly.abs_imbalance_mwh - monthly.at["da_only","abs_imbalance_mwh"]
    monthly["delta_net_vs_all_eur"] = monthly.net_profit_eur - monthly.at["all_auctions","net_profit_eur"]
    monthly["delta_abs_imbalance_vs_all_mwh"] = monthly.abs_imbalance_mwh - monthly.at["all_auctions","abs_imbalance_mwh"]
    monthly["delta_net_vs_matched_eur"] = monthly.net_profit_eur - monthly.at[matched, "net_profit_eur"]
    monthly["delta_abs_imbalance_vs_matched_mwh"] = monthly.abs_imbalance_mwh - monthly.at[matched, "abs_imbalance_mwh"]
    seeds = monthly.loc[seed_arms]
    paired = seeds.sub(monthly.loc[matched], axis="columns")
    paired.to_csv(root / "paired_monthly_deltas.csv")
    day_index = daily.set_index(["arm","delivery_day"])
    paired_days = pd.concat({arm:day_index.loc[arm].sub(day_index.loc[matched]) for arm in seed_arms},
                            names=["arm","delivery_day"])
    paired_days.to_csv(root / "paired_daily_deltas.csv")
    summary = seeds.agg(["min","median","max"]).T
    # Compare delivery-period totals across seeds. The three seeds share a single realized month.
    monthly.to_csv(root / "monthly_metrics.csv")
    daily.to_csv(root / "daily_metrics.csv", index=False)
    summary.to_csv(root / "seed_summary.csv", index_label="metric")
    detail = {"status":"passed","arms":audit,"delivery_days":int(daily.delivery_day.nunique()),
              "chronos_common_inputs":{"database_sha256":da_forecasts["database_sha256"],
                  "identical_da_requests":len(da_forecasts["da_requests_by_delivery_day"]), "arms":list(arms),
                  "matched_control":matched, "identical_gate_target_requests":da_forecasts["unique_gate_target_requests"],
                  "matched_request_set_sha256":da_forecasts["requests_sha256"]},
              "checks":["dispatch grid, common PV and settlement prices", "battery state, POI, AC throughput wear and interval settlement",
                        "nominal AC and efficiency-adjusted internal equivalent full cycles from resolved charge and discharge",
                        "per-transaction marginal fee integration from gross volume by local submission month",
                        "auction plan throughput against remaining daily cycle budget at each solved boundary",
                        "signed trades, fee and position reconciliation by quarter and day", "exact historical offer membership, phase timing, direction, lot sizing and single use",
                        "pre-decision binding positions, recoverable curtailment, signed requests and fills"]}
    if "advisory_inventory" in audit[seed_arms[0]]:
        detail["checks"].append("physical advisory horizon, local midnight, inventory boundary and forecast soft-target cost")
    if reused:
        detail["reused_control"] = reused
    (root / "independent_audit.json").write_text(json.dumps(detail, indent=2, allow_nan=False) + "\n")
    plot_comparison(root, daily, baselines, seed_arms)
    lines = ["# Farm 910 · July 2026 NORD intraday corrections", "",
        "The three XBID runs share realized PV, settlement prices, auction forecasts and historical liquidity records. The seed changes which eligible historical offer leg supplies each simulated fill.",
        "",
        "| Strategy | Operating profit (€) | Change vs matched control (€) | Absolute imbalance (MWh) | Change vs matched control (MWh) | Absolute imbalance (% PV) | Curtailment (MWh) | Curtailment (% PV) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    if reused:
        lines.insert(3, f"The matched control is the completed trajectory from `{reused['source_run']}` at revision `{reused['source_git_revision'][:12]}`. Both copies of its {reused['verified_file_count']} output files, the resolved control configuration and the prepared replay inputs matched their recorded SHA-256 fingerprints.")
    for label in arms:
        display = DISPLAY[label]
        r = monthly.loc[label]
        lines.append(f"| {display} | {r.net_profit_eur:,.2f} | {r.delta_net_vs_matched_eur:+,.2f} | {r.abs_imbalance_mwh:,.2f} | {r.delta_abs_imbalance_vs_matched_mwh:+,.2f} | {r.abs_imbalance_pct_pv:.2f}% | {r.curtailment_mwh:,.2f} | {r.curtailment_pct_pv:.2f}% |")
    median_profit = seeds.net_profit_eur.median()
    median_imbalance = seeds.abs_imbalance_mwh.median()
    lines.extend(["", f"**{DISPLAY[matched]} is the matched comparison for adding XBID.**"])
    for label in baselines:
        display = DISPLAY[label]
        baseline = monthly.loc[label]
        profit_change = median_profit-baseline.net_profit_eur
        energy_change = median_imbalance-baseline.abs_imbalance_mwh
        profit_pct = f" ({100*profit_change/abs(baseline.net_profit_eur):+.2f}%)" if baseline.net_profit_eur else ""
        energy_pct = f" ({100*energy_change/baseline.abs_imbalance_mwh:+.2f}%)" if baseline.abs_imbalance_mwh else ""
        signed_profit = ("+" if profit_change >= 0 else "−") + f"€{abs(profit_change):,.2f}"
        lines.append(f"Against {display}, the three-seed XBID median changed operating profit by {signed_profit}{profit_pct} and absolute imbalance by {energy_change:+,.2f} MWh{energy_pct}.")
    if "da_only" in baselines:
        lines.append("The all-auction comparison also changes access to IDA1, IDA2 and IDA3.")
    lines.extend(["", "Across the three XBID seeds, monthly operating profit had a median of "
        f"€{summary.at['net_profit_eur','median']:,.2f} (minimum €{summary.at['net_profit_eur','min']:,.2f}, maximum €{summary.at['net_profit_eur','max']:,.2f}). "
        f"Monthly absolute imbalance had a median of {summary.at['abs_imbalance_mwh','median']:,.2f} MWh (minimum {summary.at['abs_imbalance_mwh','min']:,.2f}, maximum {summary.at['abs_imbalance_mwh','max']:,.2f}).",
        "", "## Realized cash and physical dispatch", "",
        "| Strategy | Auction cash (€) | XBID cash (€) | Imbalance cash (€) | Fees (€) | Wear (€) | Surplus (MWh) | Shortfall (MWh) | Throughput (MWh) | Final battery (MWh) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for label in arms:
        display = DISPLAY[label]
        r = monthly.loc[label]
        lines.append(f"| {display} | {r.auction_cash_eur:,.2f} | {r.xbid_cash_eur:,.2f} | {r.imbalance_cash_eur:,.2f} | {r.fees_eur:,.2f} | {r.wear_eur:,.2f} | {r.surplus_mwh:,.2f} | {r.shortfall_mwh:,.2f} | {r.throughput_mwh:,.2f} | {audit[label]['final_soc_mwh']:.3f} |")
    lines.extend(["", "| Strategy | AC EFC for month | Internal EFC for month | Maximum daily AC EFC | Days above 2 AC EFC | Terminal SoC (%) |",
                  "|---|---:|---:|---:|---:|---:|"])
    for label in arms:
        display = DISPLAY[label]
        r = monthly.loc[label]
        lines.append(f"| {display} | {r.actual_efc:.3f} | {r.actual_internal_efc:.3f} | {r.max_daily_efc:.3f} | {int(r.days_above_2_efc)} | {r.terminal_soc_pct:.2f} |")
    lines.extend(["", "Both equivalent full cycle (EFC) measures divide throughput by twice the nominal battery capacity. The AC measure sums charge and discharge at the battery terminals. The internal measure multiplies AC charge by the charging efficiency and divides AC discharge by the discharging efficiency. The auction cycle limit uses AC EFC. Daily values follow the Europe/Rome delivery calendar.",
                  "", f"Every arm incurred €{audit[matched]['wear_eur_per_mwh_ac_throughput']:.4f} per MWh of AC charge plus discharge. The wear amount in the cash table uses actual dispatch."])
    if "advisory_inventory" in audit[seed_arms[0]]:
        lines.extend(["", "## Advisory horizon and battery inventory", "",
            "| Seed | Physical horizon policy | SOC valuation policy | Solved decisions | Solves with a soft target | Target at locked boundary | Target (MWh) | Target penalty (€/MWh) |",
            "|---:|---|---|---:|---:|---:|---:|---:|"])
        for label in seed_arms:
            inv = audit[label]["advisory_inventory"]
            lines.append(f"| {label.rsplit('_',1)[1]} | {inv['planning_horizon_policy'].replace('_',' ')} | {inv['terminal_soc_policy'].replace('_',' ')} | {inv['solved']:,} | {inv['solved_with_target']:,} | {inv['solved_with_target_at_locked_boundary']:,} | {inv['target_energy_mwh']:.3f} | {inv['terminal_inventory_penalty_eur_per_mwh']:.2f} |")
        lines.extend(["", "Each soft target values the forecast stored energy at the recorded boundary. A boundary at the end of the locked current quarter has a forecast energy fixed before future actions. The target penalty enters planning and is excluded from realized cash."])
    lines.extend(["", "## Simulated execution", "",
        "| Seed | Requested (MWh) | Sold (MWh) | Bought (MWh) | Unfilled (MWh) | Volume filled (%) | Full requests | Partial requests | Unfilled requests |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for label in seed_arms:
        r = monthly.loc[label]
        lines.append(f"| {label.rsplit('_',1)[1]} | {r.requested_mwh:,.3f} | {r.xbid_sold_mwh:,.3f} | {r.xbid_bought_mwh:,.3f} | {r.unfilled_mwh:,.3f} | {r.fill_volume_pct:.2f} | {int(r.full_requests):,} | {int(r.partial_requests):,} | {int(r.unfilled_requests):,} |")
    lines.extend(["", "| Seed | Gross sale cash (€) | Gross purchase cash (€) | Net XBID cash (€) | XBID fees (€) |",
                  "|---:|---:|---:|---:|---:|"])
    for label in seed_arms:
        r = monthly.loc[label]
        lines.append(f"| {label.rsplit('_',1)[1]} | {r.xbid_sell_cash_eur:+,.2f} | {r.xbid_buy_cash_eur:+,.2f} | {r.xbid_cash_eur:+,.2f} | {r.xbid_fees_eur:,.2f} |")
    if matched == "all_auctions":
        lines.extend(["", "## Effect of adding XBID to all four auctions", "",
            "Each entry below is a within-month difference from the all-auctions control.",
            "", "| Seed | Gross auction volume (MWh) | Gross total traded (MWh) | Imbalance cash (€) | Curtailment (MWh) | Battery throughput (MWh) | Actual EFC |",
            "|---:|---:|---:|---:|---:|---:|---:|"])
        for label in seed_arms:
            diff = paired.loc[label]
            lines.append(f"| {label.rsplit('_',1)[1]} | {diff.auction_gross_mwh:+,.3f} | {diff.total_gross_traded_mwh:+,.3f} | {diff.imbalance_cash_eur:+,.2f} | {diff.curtailment_mwh:+,.2f} | {diff.throughput_mwh:+,.2f} | {diff.actual_efc:+.3f} |")
        lines.extend(["", "## Provisional IDA3 commitments", "",
            "Before IDA3 submission, the adviser adds the incremental IDA3 quantity from the eligible IDA2 snapshot to its planning position for afternoon products. A binding position includes only submitted auctions and executed XBID fills.",
            "", "| Seed | Decisions with eligible forecast | Eligible product observations | Distinct products | Gross forecast across observations (MWh) | Maximum gross per decision (MWh) | Maximum per product (MWh) | Tradable observations with forecast |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for label in seed_arms:
            x = audit[label]["ida3_planning"]
            lines.append(f"| {label.rsplit('_',1)[1]} | {x['active_decisions']:,} | {x['eligible_decision_product_pairs']:,} | {x['distinct_eligible_delivery_products']:,} | {x['gross_mwh_across_decision_product_pairs']:,.2f} | {x['maximum_gross_mwh_per_decision']:,.2f} | {x['maximum_absolute_mwh_per_product']:,.3f} | {x['eligible_tradable_pairs']:,} |")
        if all(audit[k]["ida3_planning"]["eligible_decision_product_pairs"] == 0 for k in seed_arms):
            lines.extend(["", "No eligible provisional IDA3 product fell inside a solved physical horizon in these runs."])
        elif all(audit[k]["ida3_planning"]["eligible_tradable_pairs"] == 0 for k in seed_arms):
            lines.extend(["", "Every directly tradable product had zero provisional IDA3 volume at its order decision. The horizon table includes later products available to the battery planner."])
        lines.extend(["", "Gross forecast volume counts each horizon observation, including successive forecasts for the same product. Quantities in later delivery products can affect near-term battery planning through SoC. The paired result measures the combined change in trading and dispatch. This study has no separate XBID arm with the provisional IDA3 forecast disabled."])
    lines.extend(["", "Requested volume sums whole-lot requests at successive decisions. An unfilled residual can produce another request at the next decision. The execution proxy samples prior accepted opposite-side offers from the current session and preceding hour. Each selected leg is retired, including its unused tail. The source documents historical awards and does not establish contemporaneous executable depth.",
        "", "## Scope and provenance", "",
        "All arms use continuous greedy battery execution against their own binding positions. Daily auction plans apply the two-EFC cap and 40% midnight SoC minimum. The XBID adviser and physical controller can use additional cycling. Actual throughput wear is charged in every arm.",
        "", "The deterministic PV replacement and the Chronos-2 feature selections were produced retrospectively. Chronos inputs use assumed gate availability and the stored market revisions. Closed-loop auction orders can differ as battery states diverge.",
        "", f"The price audit matched every unpublished current and future auction curve used in the attempt logs to the Chronos-2 median request for that exact gate, delivery day and cutoff. All {len(arms)} arms used the same forecast archive and the same {len(da_forecasts['da_requests_by_delivery_day'])} DA price requests. Previously published auctions enter later gates at their observed clearing price.",
        "", "The seed range measures sensitivity to simulated counterparty selection for this single realized month. The audit reconstructs marginal fees trade by trade in submission-month order. For each successful auction solve it checks future-plan throughput against the remaining daily budget, including already realized throughput and the locked forecast projection to the planning boundary. An infeasible reoptimization can retain a previously audited plan. The audit records such fallbacks separately.",
        "", "[Daily comparison](daily_comparison.png) · [Monthly metrics](monthly_metrics.csv) · [Daily metrics](daily_metrics.csv) · [Seed ranges](seed_summary.csv) · [Daily paired differences](paired_daily_deltas.csv) · [Monthly paired differences](paired_monthly_deltas.csv) · [Independent audit](independent_audit.json)", ""])
    (root / "summary.md").write_text("\n".join(lines))
    return detail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    report(parser.parse_args().run_root)
