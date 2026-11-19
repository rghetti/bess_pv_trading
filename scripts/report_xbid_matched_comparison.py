"""Combine the two audited farm-910 July comparisons into a portable eight-strategy report."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import pickle
import re
import shutil
import sys

import numpy as np
import pandas as pd


CONTROLS = ("da_only", "all_auctions")
SEEDS = (43, 44, 45)
NAMES = {"da_only": "DA", "all_auctions": "DA + IDA1–3"}
SHORT = ("trading_window", "midnight_in_trading_window")
ALL_DAY = ("legacy_remainder_of_day", "legacy_horizon_end")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # The trusted replay pickles contain objects defined by this checkout.


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def seed_arms(control):
    prefix = "da" if control == "da_only" else "all_auctions"
    return [f"{prefix}_xbid_{s}" for s in SEEDS]


def read_study(root, control):
    monthly = pd.read_csv(root / "monthly_metrics.csv", index_col="arm")
    daily = pd.read_csv(root / "daily_metrics.csv").set_index(["arm", "delivery_day"]).sort_index()
    audit = read_json(root / "independent_audit.json")
    manifest = read_json(root / "manifest.json")
    preflight = read_json(root / "preflight.json")
    expected = set(seed_arms(control)) | {control, "all_auctions"}
    require(manifest["status"] == "complete" and audit["status"] == "passed", f"Incomplete comparison at {root}")
    for arms in (monthly.index, daily.index.get_level_values("arm"), manifest["cases"], manifest["completed"], audit["arms"]):
        require(set(arms) == expected, f"Unexpected strategies at {root}")
    require(audit["chronos_common_inputs"]["matched_control"] == control, "Wrong matched control")
    require(len(preflight["days"]) == 31 and audit["delivery_days"] == 31 and preflight["farm"] == 910,
            "Unexpected study coverage")
    for arm in expected:
        config = read_json(root / "arm_configs" / (arm + ".json"))
        battery = config["battery"]
        aging = config["degradation"]
        pack = aging["replacement_economics"]
        life = aging["throughput_lifetime"]
        require(aging["model"] == "throughput" and (life["cycle_life"], life["reference_depth_of_discharge"],
                life["end_of_life_capacity_fraction"]) == (6000, 1.0, 0.8), "Wrong reference lifetime")
        require((pack["cost_year"], pack["pack_price_usd_per_kwh"], pack["usd_per_eur"],
                 pack["additional_replacement_eur_per_kwh"], pack["salvage_fraction"]) == (2025, 70, 1.1637, 0, 0)
                and "stationary" in pack["price_scope"] and "bnef.com/" in pack["price_source"], "Wrong pack economics")
        require(battery["capacity_mwh"] == 5 and
                np.allclose([battery["combined_charge_efficiency"], battery["combined_discharge_efficiency"]], np.sqrt(.9)),
                "Wrong battery configuration")
        ac_lifetime = life["cycle_life"] * life["reference_depth_of_discharge"] * battery["capacity_mwh"] * (
            1 / battery["combined_charge_efficiency"] + battery["combined_discharge_efficiency"])
        pack_eur = battery["capacity_mwh"] * 1000 * pack["pack_price_usd_per_kwh"] / pack["usd_per_eur"]
        rate = pack_eur / ac_lifetime
        require(np.isclose(monthly.at[arm, "wear_eur"], rate * monthly.at[arm, "throughput_mwh"])
                and np.isclose(audit["arms"][arm]["wear_eur_per_mwh_ac_throughput"], rate),
                "Realized or audited wear differs from the resolved calibration")
        if arm in seed_arms(control):
            evidence = audit["arms"][arm]["advisory_inventory"]
            require(all(evidence[k] == config["xbid"][k] for k in
                        ("planning_horizon_policy", "terminal_soc_policy", "horizon_minutes")),
                    "Adviser policies differ from the resolved configuration")
    return monthly, daily, audit, manifest, preflight


def summary(out, monthly, audits, preflight, execution, policy, comparison_result, equal_weight=False):
    pv = monthly.pv_mwh.iloc[0]
    horizon_name = "All-day physical planning" if policy == ALL_DAY else "Two-hour physical planning"
    if equal_weight:
        horizon_name += " with equal interval weights"
    lines = [f"# Farm 910 · July 2026 · {horizon_name} with continuous trading in NORD", "",
        f"The curated July series contains {pv:,.2f} MWh of PV generation across 2,976 quarters. "
        "Each comparison adds simulated XBID corrections to the same auction strategy. "
        "DA uses the day-ahead auction. DA + IDA1–3 also participates in all three intraday auctions. "
        "Each strategy carries its own battery state and commitments through the month.", "",
        "| Auction strategy | Median XBID profit (€) | Change vs control (€) | Median absolute imbalance (MWh) | Change vs control (MWh) | Median curtailment (MWh) | Change vs control (MWh) |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    outcomes = []
    for control in CONTROLS:
        base = monthly.loc[control]
        middle = monthly.loc[seed_arms(control)].median(numeric_only=True)
        def change(name):
            delta = middle[name] - base[name]
            return f"{delta:+,.2f} ({100*delta/abs(base[name]):+.2f}%)" if base[name] else f"{delta:+,.2f}"
        lines.append(f"| {NAMES[control]} | {middle.net_profit_eur:,.2f} | {change('net_profit_eur')} | "
            f"{middle.abs_imbalance_mwh:,.2f} | {change('abs_imbalance_mwh')} | "
            f"{middle.curtailment_mwh:,.2f} | {change('curtailment_mwh')} |")
        dp = middle.net_profit_eur - base.net_profit_eur
        di = middle.abs_imbalance_mwh - base.abs_imbalance_mwh
        outcomes.append(f"With {NAMES[control]}, XBID {'raised' if dp >= 0 else 'lowered'} median operating profit by "
                        f"€{abs(dp):,.2f} and {'raised' if di >= 0 else 'lowered'} median absolute imbalance by {abs(di):,.2f} MWh.")
    lines[4:4] = [" ".join(outcomes), ""]
    if equal_weight:
        lines[4:4] = ["Every future 15-minute delivery interval carries the same €500/MWh penalty for absolute forecast imbalance in the adviser, including the first interval after the locked current quarter.", ""]
    lines.extend(["", "Medians are calculated separately for each metric over execution seeds 43, 44 and 45. "
        "Percentage changes in this table use the corresponding no-XBID control as denominator.",
        "", "## Monthly outcomes", "",
        "| Strategy | Profit after wear (€) | Imbalance settlement (€) | Absolute imbalance (MWh) | Imbalance / PV | Curtailment (MWh) | Curtailment / PV |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    labels = {}
    for arm, r in monthly.iterrows():
        control = r.matched_control
        labels[arm] = NAMES[control] + (f" + XBID {arm[-2:]}" if arm != control else "")
        lines.append(f"| {labels[arm]} | {r.net_profit_eur:,.2f} | {r.imbalance_cash_eur:+,.2f} | {r.abs_imbalance_mwh:,.2f} | "
            f"{r.abs_imbalance_pct_pv:.2f}% | {r.curtailment_mwh:,.2f} | {r.curtailment_pct_pv:.2f}% |")
    lines.extend(["", "Absolute imbalance sums the absolute difference between simulated grid delivery and the final signed position in each quarter. "
        "Operating profit includes gross auction and XBID cash, signed imbalance settlement, trading and import fees, any imbalance penalty and realized battery wear. The terminal battery inventory is shown separately.",
        "", "## Battery dispatch", "",
        "| Strategy | AC throughput (MWh) | Wear (€) | AC EFC | Internal EFC | Max daily AC EFC | Days above 2 AC EFC | Final SoC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for arm, r in monthly.iterrows():
        lines.append(f"| {labels[arm]} | {r.throughput_mwh:,.2f} | {r.wear_eur:,.2f} | {r.actual_efc:.3f} | "
                     f"{r.actual_internal_efc:.3f} | {r.max_daily_efc:.3f} | {int(r.days_above_2_efc)} | {r.terminal_soc_pct:.1f}% |")
    wear = audits[0]["arms"]["da_only"]["wear_eur_per_mwh_ac_throughput"]
    lines.extend(["", f"Realized wear costs €{wear:.6f} per MWh of AC charge plus discharge, based on 6,000 full nominal internal cycles for the 5 MWh battery. "
        "One internal equivalent full cycle (EFC) is (AC charge × charging efficiency + AC discharge / discharging efficiency) / 10 MWh. "
        "Both efficiencies equal √0.90. The auction limit divides total AC charge plus discharge by the same 10 MWh denominator.",
        "", "## Continuous execution", "",
        "| Auction strategy | Seed | Requested (MWh) | Sold (MWh) | Bought (MWh) | Unfilled (MWh) | Volume filled | Gross XBID cash (€) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for control in CONTROLS:
        for arm in seed_arms(control):
            r = monthly.loc[arm]
            lines.append(f"| {NAMES[control]} | {arm[-2:]} | {r.requested_mwh:,.3f} | {r.xbid_sold_mwh:,.3f} | "
                f"{r.xbid_bought_mwh:,.3f} | {r.unfilled_mwh:,.3f} | {r.fill_volume_pct:.2f}% | {r.xbid_cash_eur:+,.2f} |")
    repeats = execution["same_product_fills"]
    lines.extend(["", "Counterparty fills for the same delivery product at a single cutoff count as one executed correction. "
        "Later signed fills accumulate on that product. A later purchase can offset an earlier sale.",
        "", "| Auction strategy | Seed | Products with fills | Products filled at two or more cutoffs | Products both bought and sold across cutoffs |",
        "|---|---:|---:|---:|---:|"])
    for control in CONTROLS:
        for arm in seed_arms(control):
            counts = repeats[arm]
            lines.append(f"| {NAMES[control]} | {arm[-2:]} | {counts['products_filled']:,} | "
                         f"{counts['products_filled_at_multiple_cutoffs']:,} | {counts['products_with_both_fill_signs']:,} |")
    example = repeats["da_xbid_43"].get("example")
    if example:
        trades = ", then ".join(f"{'sold' if leg['mwh'] > 0 else 'bought'} {abs(leg['mwh']):.3f} MWh at {leg['cutoff_local']}"
                                for leg in example["corrections"])
        lines.extend(["", f"For the 2 July 08:45 delivery product, DA + XBID seed 43 began at {example['auction_mwh']:+.6f} MWh, "
            f"{trades} Italian time. The signed XBID total was {example['xbid_mwh']:+.3f} MWh, "
            f"giving a final commitment of {example['final_mwh']:+.6f} MWh."])
    pv_counts = preflight["pv_source_counts"]
    estimated = sum(n for kind, n in pv_counts.items() if kind.startswith("pvlib_"))
    lines.extend(["", "The adviser can trade quarter-hour delivery products starting within two hours of its decision. "
        "It requests a sale for forecast surplus or recoverable curtailed PV, and a purchase for forecast shortfall, after accounting for battery dispatch. "
        "Only filled orders change the binding position. The real-time battery controller tracks that position, and later auctions reoptimize from the resulting state. "
        "An unfilled quantity can be requested again at the next cutoff.", "",
        ("The physical plan starts after the locked current quarter and covers the rest of the local delivery day. If an open product within the two-hour trading window ends later, the physical plan extends through its delivery. A soft 50% inventory target is valued at the final boundary of each solved plan, including boundaries after midnight."
         if policy == ALL_DAY else
         "The physical plan starts after the locked current quarter and covers product starts within two hours. A soft 50% inventory target is valued at local midnight only when midnight falls inside that window."),
        "", "Auction plans have a 40% midnight minimum and a daily limit of two AC EFC. The advisory target is a planning cost and does not enter realized profit.",
        "", *inventory_notes(audits, execution["advisory_outcomes"]),
        "", *advisory_notes(execution["advisory_outcomes"]),
        "", *(comparison_result or []),
        "## Historical inputs and interpretation", "",
        f"Curated PV uses {pv_counts['metered_ac']:,} metered quarters, {pv_counts['monthly_night_zero']:,} nighttime zeros and {estimated:,} modeled quarters. "
        "Decisions use the latest released deterministic weather issue and reviewed farm PV model. Auction decisions use gate-specific Chronos-2 median forecasts. "
        "The PV model and feature selection were prepared retrospectively. Market inputs use stored revisions and assumed publication timing. GME supplies auction clearing prices and Terna supplies imbalance settlement. The four-auction paths follow the recorded July 13 IDA3 and July 16 IDA1 cancellations.",
        "", "The fill proxy draws accepted opposite-side award legs from the preceding hour of the open session for the same NORD product. "
        "A selected leg is retired after its first use, including any unused volume. Historical awards provide a reference for transaction prices and sizes. "
        "Live order availability, queue priority, bid–ask depth and price impact are unobserved. The three seeds describe sensitivity to this fill proxy in one realized month.",
        "", ("The original all-day July replay used the same horizon and terminal inventory rule with a higher wear coefficient and a higher first-interval imbalance weight."
             if equal_weight else "The original all-day July replay used the same horizon and terminal inventory rule with a higher wear coefficient."
             if policy == ALL_DAY else "The original all-day July replay used a higher wear coefficient. Comparing its outcomes to this two-hour study changes inventory valuation, look-ahead and wear pricing."),
        "", execution["description"] + " The provenance record gives the raw audit paths, source revisions and file hashes for both matched comparisons.",
        "", "[Monthly metrics](monthly_metrics.csv) · [Daily metrics](daily_metrics.csv) · [Monthly paired differences](paired_monthly_deltas.csv) · [Daily paired differences](paired_daily_deltas.csv) · [Seed ranges](seed_summary.csv)",
        "", "[DA daily comparison](da_comparison.png) · [Four-auction daily comparison](four_auction_comparison.png) · [Provenance](provenance.json) · [DA comparison audit](da_audit.json) · [Four-auction comparison audit](four_auction_audit.json)", ""])
    (out / "summary.md").write_text("\n".join(lines))


def inventory_notes(audits, outcomes):
    lines = ["| Auction strategy | Seed | Solved plans | Valued inventory targets | Horizon ends at next midnight | Horizon ends after next midnight |",
             "|---|---:|---:|---:|---:|---:|"]
    for control, audit in zip(CONTROLS, audits):
        for arm in seed_arms(control):
            inv = audit["arms"][arm]["advisory_inventory"]
            timing = outcomes[arm]
            lines.append(f"| {NAMES[control]} | {arm[-2:]} | {inv['solved']:,} | {inv['solved_with_target']:,} | "
                         f"{timing['ends_at_next_midnight']:,} | {timing['ends_after_next_midnight']:,} |")
    lines.extend(["", "IDA2 can supply an incremental IDA3 position forecast while IDA3 is still open for submission. "
        "The following counts cover attempted four-auction advisory horizons. A product can appear at several decisions. "
        "Only the subset inside the commercial window and open XBID session is directly tradable.",
        "", "| Seed | Decisions with IDA3 forecast | Product observations | Distinct delivery products | Maximum gross forecast in one decision (MWh) | Tradable observations |",
        "|---:|---:|---:|---:|---:|---:|"])
    for arm in seed_arms("all_auctions"):
        v = audits[1]["arms"][arm]["ida3_planning"]
        lines.append(f"| {arm[-2:]} | {v['active_decisions']:,} | {v['eligible_decision_product_pairs']:,} | "
                     f"{v['distinct_eligible_delivery_products']:,} | {v['maximum_gross_mwh_per_decision']:.3f} | {v['eligible_tradable_pairs']:,} |")
    return lines


def execution_history(root, manifest, initial_workers):
    final = manifest["workers"]
    history = {"final_workers":final, "solver_threads_per_worker":manifest["solver_threads"]}
    if initial_workers is None:
        history["description"] = f"The final run manifest records {final} workers with {manifest['solver_threads']} solver threads per worker."
        return history
    history["initial_workers"] = initial_workers
    for file in ("run.log", "run_eight_workers.log"):
        path = root / file
        content = path.read_bytes()
        completed = sorted(set(re.findall(r"\[([a-z0-9_]+)\] Continuous integrated: completed 2026-07-31",
                                          content.decode())))
        history[file] = {"sha256":hashlib.sha256(content).hexdigest(), "completed_july_in_log":completed}
    first = set(history["run.log"]["completed_july_in_log"])
    resumed = set(history["run_eight_workers.log"]["completed_july_in_log"])
    wanted = set(CONTROLS) | set(seed_arms("da_only")) | set(seed_arms("all_auctions"))
    require(first | resumed == wanted, "Incomplete arm coverage in the two worker logs")
    names = {arm:f"{NAMES[control]} + XBID {arm[-2:]}" for control in CONTROLS for arm in seed_arms(control)}
    names.update(NAMES)
    initially = ", ".join(names[arm] for arm in sorted(first)) or "no trajectories"
    history["description"] = (f"The initial {initial_workers}-worker pool reached the end of July for {initially}. "
        f"The remaining {len(wanted-first)} trajectories reached month-end after resuming with {final} workers. "
        "The final manifests retain the common simulation and input fingerprints.")
    return history


def advisory_outcomes(root, arm):
    files = root / "runs" / arm / "csv"
    d = pd.read_csv(files / "xbid_decisions.csv")
    rejected = d.loc[d.horizon_start_utc.notna() & ~d.has_plan.eq(True)]
    cuts = pd.to_datetime(rejected.cutoff_utc, utc=True)
    differences = []
    reasons = {}
    for _, row in rejected.iterrows():
        reason = row.get("failure_reason")
        if not isinstance(reason, str):
            reason = str(row.status)
        prefix = "MPC physical validation failed: "
        if reason.startswith(prefix):
            try:
                residuals = ast.literal_eval(reason[len(prefix):])
                if isinstance(residuals, dict) and "grid" in residuals:
                    differences.append(float(residuals["grid"]))
            except (ValueError, SyntaxError, TypeError):
                pass
            reason = "MPC physical validation failed"
        reasons[reason] = reasons.get(reason, 0) + 1
    for filename in ("xbid_requests.csv", "xbid_fills.csv"):
        orders = pd.read_csv(files / filename, usecols=["cutoff_utc"])
        require(~pd.to_datetime(orders.cutoff_utc, utc=True).isin(cuts).any(), "Rejected decision placed an order")
    dispatch = pd.read_csv(files / "realized_dispatch.csv", usecols=["start", "dispatch_policy"])
    dispatched = dispatch.loc[pd.to_datetime(dispatch.start, utc=True).isin(cuts)]
    require(len(dispatched) == len(cuts) and dispatched.dispatch_policy.eq("track_committed_grid").all(),
            "Greedy physical tracking missing at a rejected decision")
    closed = pd.to_datetime(d.loc[d.status.eq("no_open_products"), "cutoff_utc"], utc=True)
    solved = d.loc[d.has_plan.eq(True)]
    end = pd.to_datetime(solved.horizon_end_utc, utc=True)
    midnight = (pd.to_datetime(solved.cutoff_utc, utc=True).dt.tz_convert("Europe/Rome").dt.normalize()
                + pd.DateOffset(days=1)).dt.tz_convert("UTC")
    return {"optimal":int(d.status.eq("optimal").sum()), "other_plans":int((d.has_plan.eq(True) & ~d.status.eq("optimal")).sum()),
            "no_open_products":len(closed), "failure_reasons":reasons,
            "closed_cutoffs_utc":[t.isoformat() for t in closed], "rejected_cutoffs_utc":[t.isoformat() for t in cuts],
            "max_grid_residual_mw":max(differences) if differences else None,
            "ends_at_next_midnight":int(end.eq(midnight).sum()), "ends_after_next_midnight":int(end.gt(midnight).sum())}


def advisory_notes(outcomes):
    notes = []
    for control in CONTROLS:
        groups = {}
        for arm in seed_arms(control):
            key = json.dumps(outcomes[arm], sort_keys=True)
            groups.setdefault(key, []).append(arm[-2:])
        for key, seeds in groups.items():
            result = json.loads(key)
            label = NAMES[control] + " + XBID " + ", ".join(seeds)
            note = (f"{label} had {result['optimal']:,} optimal plans per seed and "
                    f"{result['no_open_products']} cutoffs with no open scored product.")
            closed = pd.to_datetime(result["closed_cutoffs_utc"], utc=True).tz_convert("Europe/Rome")
            if 0 < len(closed) <= 4 and len(set(closed.date)) == 1:
                note += f" Those cutoffs fell on {closed[0]:%d %B} at " + ", ".join(t.strftime("%H:%M") for t in closed) + " Italian time."
            if result["other_plans"]:
                note += f" A further {result['other_plans']} decisions per seed returned a usable plan."
            cuts = pd.to_datetime(result["rejected_cutoffs_utc"], utc=True).tz_convert("Europe/Rome")
            if len(cuts):
                reasons = ", ".join(f"“{reason}” ({n})" for reason, n in result["failure_reasons"].items())
                note += (f" {len(cuts)} decisions per seed returned no plan between {cuts.min():%d %B %H:%M} "
                         f"and {cuts.max():%d %B %H:%M} Italian time. The log recorded {reasons}.")
                if result["max_grid_residual_mw"] is not None:
                    note += f" The maximum recorded grid-power discrepancy was {result['max_grid_residual_mw']:.5g} MW."
                note += " Those decisions submitted no XBID requests or fills, and greedy dispatch continued against the binding positions."
            notes.extend([note, ""])
    return notes[:-1]


def same_product_fills(root, arm):
    csv = root / "runs" / arm / "csv"
    legs = pd.read_csv(csv / "xbid_fills.csv", usecols=["interval_id", "cutoff_utc", "signed_mwh"])
    by_cutoff = legs.groupby(["interval_id","cutoff_utc"]).signed_mwh.sum()
    products = by_cutoff.groupby(level="interval_id").agg(["size","min","max"])
    result = {"products_filled":len(products), "products_filled_at_multiple_cutoffs":int(products["size"].ge(2).sum()),
              "products_with_both_fill_signs":int((products["min"].lt(0) & products["max"].gt(0)).sum())}
    delivery = pd.Timestamp("2026-07-02 08:45", tz="Europe/Rome").tz_convert("UTC").isoformat()
    if arm == "da_xbid_43" and delivery in products.index and products.at[delivery,"size"] >= 2:
        corrections = by_cutoff.loc[delivery].sort_index()
        totals = pd.read_csv(csv / "realized_dispatch.csv", usecols=["interval_id","auction_position_mwh",
                             "xbid_position_mwh","net_position_mwh"]).set_index("interval_id").loc[delivery]
        require(np.isclose(corrections.sum(), totals.xbid_position_mwh) and
                np.isclose(totals.auction_position_mwh + corrections.sum(), totals.net_position_mwh),
                "Example product commitments do not reconcile")
        result["example"] = {"delivery_utc":delivery, "auction_mwh":float(totals.auction_position_mwh),
                             "xbid_mwh":float(totals.xbid_position_mwh), "final_mwh":float(totals.net_position_mwh),
                             "corrections":[{"cutoff_local":pd.Timestamp(t).tz_convert("Europe/Rome").strftime("%H:%M"),
                                             "mwh":float(value)} for t,value in corrections.items()]}
    return result


def compare_forecast_inputs(current_root, previous_root, current_preflight, previous_preflight):
    bundles = []
    for root, receipt in ((current_root,current_preflight), (previous_root,previous_preflight)):
        with (root / "prepared.pkl").open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == receipt["prepared_sha256"],
                    "Prepared replay data differs from its preflight receipt")
            stream.seek(0)
            prepared = pickle.load(stream)
        require(prepared["input_fingerprint"] == receipt["input_fingerprint"], "Wrong inputs inside prepared replay")
        provenance = dict(prepared["provenance"])
        provenance.pop("weather_forecasts")
        bundles.append((prepared["forecast_provider"]._bundles, provenance))
    (current, shared), (previous, previous_shared) = bundles
    require(shared == previous_shared, "Non-weather input provenance differs across horizons")
    require(current.keys() == previous.keys(), "Different forecast information cutoffs")
    common = current_only = previous_only = 0
    for cutoff, this in current.items():
        before = previous[cutoff]
        require(this.forecast_vintage == before.forecast_vintage and this.available_at == before.available_at,
                "Different PV or weather forecast vintage or release time at " + cutoff)
        overlap = before.values.index.intersection(this.values.index)
        require(this.values.loc[overlap].equals(before.values.loc[overlap]), "Forecast inputs differ at " + cutoff)
        common += len(overlap)
        current_only += len(this.values) - len(overlap)
        previous_only += len(before.values) - len(overlap)
    return {"cutoffs":len(current), "identical_shared_delivery_rows":common, "only_all_day_rows":current_only,
            "only_two_hour_rows":previous_only, "all_day_input_fingerprint":current_preflight["input_fingerprint"],
            "two_hour_input_fingerprint":previous_preflight["input_fingerprint"]}


def compare_reference(reference, roots, monthly, daily, audits, preflights, weighting):
    """Compare the same seed and auction access with the audited reference policy."""
    saved = read_json(reference / "provenance.json")
    previous = pd.read_csv(reference / "monthly_metrics.csv", index_col="arm")
    previous_days = pd.read_csv(reference / "daily_metrics.csv").set_index(["arm", "delivery_day"])
    pd.testing.assert_series_equal(monthly.matched_control.sort_index(), previous.matched_control.sort_index())
    pd.testing.assert_series_equal(daily.matched_control.sort_index(), previous_days.matched_control.sort_index())
    checked_configs = []
    control_differences = {}
    control_dispatch_hashes = {}
    previous_root = roots[0].parent / saved["da_only"]["source_run"]
    if weighting:
        prior_preflight = saved["da_only"]["preflight"]
        require(prior_preflight["input_fingerprint"] == preflights[0]["input_fingerprint"],
                "Changing interval weights also changed the frozen input records")
        fingerprints = []
        for raw in (roots[0], previous_root):
            with (raw / "json/input_provenance.json").open("rb") as stream:
                fingerprints.append(hashlib.file_digest(stream, "sha256").hexdigest())
        require(fingerprints[0] == fingerprints[1], "Prepared input and forecast provenance differs from K25")
        overlap = {"shared_input_fingerprint":prior_preflight["input_fingerprint"], "input_provenance_sha256":fingerprints[0]}
        previous_name, current_name = "K25", "Equal weight"
        file_prefix, direction = "cross_weight", "equal_weight_minus_k25"
        description = ("The all-day horizon, 50% soft inventory target at its endpoint, 6,000-cycle wear calibration, "
            "two-hour trading window and frozen inputs are shared. The equal-weight adviser values absolute forecast imbalance "
            "at €500/MWh in every future delivery interval. K25 charges €12,500/MWh in the first modeled interval, immediately "
            "after the locked current quarter, and €500/MWh in every later interval. These penalties guide planning and do not enter realized cash.")
    else:
        overlap = compare_forecast_inputs(roots[0], previous_root, preflights[0], saved["da_only"]["preflight"])
        previous_name, current_name = "Two-hour", "All-day"
        file_prefix, direction = "cross_horizon", "all_day_minus_two_hour"
        description = ("Both runs use the same 6,000-cycle wear calibration, commercial trading window, PV and market inputs. "
            "The all-day adviser extends physical look-ahead and moves the soft inventory target to each plan’s final boundary. "
            f"The two forecasts used the same weather issues at all {overlap['cutoffs']:,} cutoffs. All weather and PV values matched "
            f"on {overlap['identical_shared_delivery_rows']:,} shared cutoff–delivery rows. The all-day preparation included "
            f"{overlap['only_all_day_rows']:,} additional forecast rows.")
    for control, root, audit, pre, prefix in zip(CONTROLS, roots, audits, preflights, ("da","four_auction")):
        old = saved[control]
        old_audit = read_json(reference / f"{prefix}_audit.json")
        require(old["manifest"]["status"] == "complete" and old_audit["status"] == "passed", "Incomplete reference study")
        for key in ("xbid_fingerprint", "pv_source_counts", "days", "model", "cancellations"):
            require(old["preflight"][key] == pre[key], "Reference input difference in " + key)
        require(old_audit["chronos_common_inputs"] == audit["chronos_common_inputs"], "Reference Chronos forecast inputs differ")
        dispatch_fields = ["start", "net_profit_eur", "imbalance_mwh", "curtailment_mw", "degradation_eur",
                           "pv_ac_mw", "energy_end_mwh"]
        ledger = Path("runs") / control / "csv/realized_dispatch.csv"
        left, right = (pd.read_csv(folder / ledger, usecols=dispatch_fields).set_index("start")
                       for folder in (root, root.parent / old["source_run"]))
        require(left.index.equals(right.index), "Different quarter-hour control grids")
        control_differences[control] = (left-right).abs().max().to_dict()
        if weighting:
            checksums = {}
            for name, folder in ((current_name,root), (previous_name,root.parent / old["source_run"])):
                with (folder / ledger).open("rb") as stream:
                    checksums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            control_dispatch_hashes[control] = checksums
        for arm in [control, *seed_arms(control)]:
            cfg = read_json(root / "arm_configs" / f"{arm}.json")
            require(cfg["battery"] == old["battery"] and cfg["degradation"] == old["degradation"],
                    "Different battery or degradation inputs")
            if arm != control:
                inv = old_audit["arms"][arm]["advisory_inventory"]
                require((inv["planning_horizon_policy"], inv["terminal_soc_policy"]) == (ALL_DAY if weighting else SHORT)
                        and inv["horizon_minutes"] == 120, "Wrong horizon in the reference study")
            raw = root.parent / old["source_run"] / "arm_configs" / f"{arm}.json"
            require(hashlib.sha256(raw.read_bytes()).hexdigest() == old["report_sha256"][f"arm_configs/{arm}.json"],
                    "Reference configuration differs from its audited snapshot")
            prior = read_json(raw)
            for settings, expected_weight in ((prior, 25), (cfg, 1)):
                settings["continuous_optimization"].pop("run_id")
                if weighting:
                    mpc = settings["realtime_mpc"]
                    require(mpc["planning_objective"] == "imbalance_and_costs" and
                            mpc["planning_imbalance_penalty_eur_per_mwh"] == 500, "Wrong imbalance planning objective")
                    priority, factor = mpc.pop("first_interval_priority"), mpc.pop("first_interval_weight")
                    allowed = ("weighted",) if expected_weight == 25 else ("none", "weighted")
                    require(priority in allowed and factor == expected_weight, "Unexpected first-interval weighting in " + arm)
                else:
                    settings["xbid"].pop("planning_horizon_policy")
                    settings["xbid"].pop("terminal_soc_policy")
            require(prior == cfg, "Unexpected configuration difference for " + arm)
            checked_configs.append(arm)
    delta = monthly.drop(columns="matched_control").sub(previous.drop(columns="matched_control"))
    delta_days = daily.drop(columns="matched_control").sub(previous_days.drop(columns="matched_control"))
    require(np.allclose(delta.pv_mwh, 0) and np.allclose(delta_days.pv_mwh, 0), "Realized PV differs from the reference")
    delta["matched_control"] = monthly.matched_control
    delta_days["matched_control"] = daily.matched_control
    title = "Equal interval weights compared with K25" if weighting else "Same-wear comparison with the two-hour physical plan"
    lines = ["## " + title, "", description,
        "", f"| Auction strategy with XBID | {previous_name} median profit (€) | {current_name} median profit (€) | Profit change (€) | {previous_name} median absolute imbalance (MWh) | {current_name} median absolute imbalance (MWh) | Imbalance change (MWh) | Curtailment change (MWh) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for control in CONTROLS:
        names = seed_arms(control)
        before = previous.loc[names].median(numeric_only=True)
        after = monthly.loc[names].median(numeric_only=True)
        val = after-before
        lines.append(f"| {NAMES[control]} | {before.net_profit_eur:,.2f} | {after.net_profit_eur:,.2f} | {val.net_profit_eur:+,.2f} | "
                     f"{before.abs_imbalance_mwh:,.2f} | {after.abs_imbalance_mwh:,.2f} | {val.abs_imbalance_mwh:+,.2f} | {val.curtailment_mwh:+,.2f} |")
    if weighting:
        lines.extend(["", "Equal weight minus K25 for each execution seed is shown below.", "",
            "| Auction strategy with XBID | Seed | Profit change (€) | Absolute imbalance change (MWh) | Curtailment change (MWh) | Throughput change (MWh) |",
            "|---|---:|---:|---:|---:|---:|"])
        for control in CONTROLS:
            for arm in seed_arms(control):
                r = delta.loc[arm]
                lines.append(f"| {NAMES[control]} | {arm[-2:]} | {r.net_profit_eur:+,.2f} | {r.abs_imbalance_mwh:+,.3f} | "
                             f"{r.curtailment_mwh:+,.3f} | {r.throughput_mwh:+,.3f} |")
    control_changes = delta.loc[list(CONTROLS), ["net_profit_eur","abs_imbalance_mwh","curtailment_mwh"]]
    if np.allclose(control_changes, 0, rtol=0, atol=1e-5):
        lines.extend(["", "The two auction-only controls reproduced the same profit, absolute imbalance and curtailment in both runs."])
    lines.extend(["", f"Table changes are differences between the two sets of three-seed medians. The CSVs give {current_name} minus {previous_name} by strategy and individual seed.",
        "", f"[Monthly paired reference differences]({file_prefix}_monthly_deltas.csv) · [Daily paired reference differences]({file_prefix}_daily_deltas.csv)", ""])
    files = ("monthly_metrics.csv", "daily_metrics.csv", "da_audit.json", "four_auction_audit.json", "provenance.json")
    proof = {"reference_report":reference.name, "reference_input_sha256":{p:hashlib.sha256((reference/p).read_bytes()).hexdigest() for p in files},
             "matched_resolved_arm_configs":checked_configs, "forecast_comparison":overlap,
             "maximum_absolute_control_interval_differences":control_differences, "direction":direction}
    if weighting:
        proof["imbalance_penalty_eur_per_mwh"] = {"equal_weight":{"first_future":500.0,"remaining":500.0},
                                                  "k25":{"first_future":12500.0,"remaining":500.0}}
        proof["control_dispatch_sha256"] = control_dispatch_hashes
    return delta, delta_days, lines, proof


def combine(da_root, all_root, out, initial_workers=None, compare_two_hour=None, compare_weighted=None):
    roots = (da_root, all_root)
    monthly, daily, audits, manifests, preflights = zip(*(read_study(root, ctrl) for root, ctrl in zip(roots, CONTROLS)))
    require(manifests[0]["identity"] == manifests[1]["identity"], "Inputs, shared configuration or simulation code differ")
    for field in ("days", "prepared_sha256", "input_fingerprint", "xbid_fingerprint", "pv_source_counts", "model"):
        require(preflights[0][field] == preflights[1][field], "Source difference in " + field)
    require(audits[0]["chronos_common_inputs"]["database_sha256"] == audits[1]["chronos_common_inputs"]["database_sha256"],
            "Chronos archives differ")
    require(audits[0]["arms"]["all_auctions"]["chronos"]["requests_sha256"] ==
            audits[1]["arms"]["all_auctions"]["chronos"]["requests_sha256"],
            "The four-auction controls used different price forecast requests")
    left, right = (frame.loc["all_auctions"].filter(regex=r"^(?!delta_)").sort_index() for frame in monthly)
    pd.testing.assert_series_equal(left, right, rtol=1e-9, atol=1e-7)
    left, right = (frame.loc["all_auctions"].sort_index(axis=1) for frame in daily)
    pd.testing.assert_frame_equal(left, right, rtol=1e-9, atol=1e-7)
    frames, days, shifts, daily_shifts, spreads = [], [], [], [], []
    policies = set()
    for control, month, day, audit in zip(CONTROLS, monthly, daily, audits):
        names = [control, *seed_arms(control)]
        values = month.loc[names].filter(regex=r"^(?!delta_)").copy()
        historical = day.loc[names]
        baseline = values.loc[control]
        paired = values.loc[names[1:]].sub(baseline)
        by_day = pd.concat({arm:historical.loc[arm].sub(historical.loc[control]) for arm in names[1:]},
                           names=["arm", "delivery_day"])
        for arm in names[1:]:
            inv = audit["arms"][arm]["advisory_inventory"]
            policies.add((inv["planning_horizon_policy"], inv["terminal_soc_policy"]))
            require(inv["horizon_minutes"] == 120, "Wrong commercial trading window")
        spread = values.loc[names[1:]].agg(["min", "median", "max"]).T.rename_axis("metric").reset_index()
        spreads.append(spread.assign(matched_control=control))
        frames.append(values.assign(matched_control=control))
        days.append(historical.assign(matched_control=control))
        shifts.append(paired.assign(matched_control=control))
        daily_shifts.append(by_day.assign(matched_control=control))
    require(len(policies) == 1 and policies <= {SHORT, ALL_DAY}, "Mixed or unknown physical adviser policies")
    policy = policies.pop()
    merged, merged_days = pd.concat(frames), pd.concat(days)
    require(merged.index.is_unique and merged.pv_mwh.max()-merged.pv_mwh.min() < 1e-6, "Strategies or PV differ")
    execution = execution_history(da_root, manifests[0], initial_workers)
    outcomes = {arm:advisory_outcomes(root, arm) for control, root in zip(CONTROLS, roots) for arm in seed_arms(control)}
    execution["advisory_outcomes"] = outcomes
    execution["same_product_fills"] = {arm:same_product_fills(root, arm) for control, root in zip(CONTROLS, roots)
                                       for arm in seed_arms(control)}
    cross = None
    reference = compare_weighted or compare_two_hour
    if reference is not None:
        require(policy == ALL_DAY, "Expected all-day configuration for this reference comparison")
        cross = compare_reference(reference, roots, merged, merged_days, audits, preflights, compare_weighted is not None)
    out.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out / "monthly_metrics.csv")
    merged_days.to_csv(out / "daily_metrics.csv")
    pd.concat(shifts).to_csv(out / "paired_monthly_deltas.csv")
    pd.concat(daily_shifts).to_csv(out / "paired_daily_deltas.csv")
    pd.concat(spreads).to_csv(out / "seed_summary.csv", index=False)
    source = {"execution_history":execution}
    if cross:
        prefix = "cross_weight" if compare_weighted is not None else "cross_horizon"
        cross[0].to_csv(out / f"{prefix}_monthly_deltas.csv")
        cross[1].to_csv(out / f"{prefix}_daily_deltas.csv")
        source["interval_weight_comparison" if compare_weighted is not None else "same_wear_horizon_comparison"] = cross[3]
    for root, control, prefix, manifest, pre in zip(roots, CONTROLS, ("da", "four_auction"), manifests, preflights):
        shutil.copyfile(root / "independent_audit.json", out / f"{prefix}_audit.json")
        shutil.copyfile(root / "daily_comparison.png", out / f"{prefix}_comparison.png")
        files = ("manifest.json", "preflight.json", "independent_audit.json", "monthly_metrics.csv", "daily_metrics.csv",
                 *(f"arm_configs/{arm}.json" for arm in manifest["cases"]))
        config = read_json(root / "arm_configs" / f"{control}.json")
        raw = root.resolve()
        source[control] = {"source_run":root.name, "raw_audit":str((raw.relative_to(REPO) if raw.is_relative_to(REPO) else raw) / "independent_audit.json"),
                           "manifest":manifest, "preflight":pre,
                           "battery":config["battery"], "degradation":config["degradation"],
                           "report_sha256":{p:hashlib.sha256((root / p).read_bytes()).hexdigest() for p in files}}
    (out / "provenance.json").write_text(json.dumps(source, indent=2) + "\n")
    summary(out, merged, audits, preflights[0], execution, policy, cross[2] if cross else None, compare_weighted is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("da_root", type=Path)
    parser.add_argument("all_auctions_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--initial-workers", type=int, help="Annotate and verify the recorded July worker-pool restart")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--compare-two-hour", type=Path, help="Portable two-hour/6,000-EFC reference for matched differences")
    reference.add_argument("--compare-weighted", type=Path, help="Portable all-day K25/6,000-EFC reference for matched differences")
    args = parser.parse_args()
    combine(args.da_root, args.all_auctions_root, args.output, args.initial_workers, args.compare_two_hour, args.compare_weighted)
