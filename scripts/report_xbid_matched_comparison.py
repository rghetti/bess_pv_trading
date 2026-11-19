"""Combine the two audited farm-910 July comparisons into a portable eight-strategy report."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd


CONTROLS = ("da_only", "all_auctions")
SEEDS = (43, 44, 45)
NAMES = {"da_only": "DA", "all_auctions": "DA + IDA1–3"}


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
    return monthly, daily, audit, manifest, preflight


def summary(out, monthly, audits, preflight, execution):
    pv = monthly.pv_mwh.iloc[0]
    lines = ["# Farm 910 · July 2026 · Continuous trading in NORD", "",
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
    inv = audits[0]["arms"]["da_xbid_43"]["advisory_inventory"]
    n_provisional = [audits[1]["arms"][a]["ida3_planning"]["eligible_decision_product_pairs"] for a in seed_arms("all_auctions")]
    pv_counts = preflight["pv_source_counts"]
    estimated = sum(n for kind, n in pv_counts.items() if kind.startswith("pvlib_"))
    lines.extend(["", "The adviser can trade quarter-hour delivery products starting within two hours of its decision. "
        "It requests a sale for forecast surplus or recoverable curtailed PV, and a purchase for forecast shortfall, after accounting for battery dispatch. "
        "Only filled orders change the binding position. The real-time battery controller tracks that position, and later auctions reoptimize from the resulting state. "
        "An unfilled quantity can be requested again at the next cutoff.", "",
        f"The physical plan also covers product starts within two hours. It projects the locked current quarter and values a 50% "
        f"inventory target at local midnight only when midnight lies within that window. In the DA seed-43 trajectory the target applied in "
        f"{inv['solved_with_target']:,} of {inv['solved']:,} advisory solves. The auction plans have a 40% midnight minimum and a two-AC-EFC daily limit.",
        "", *advisory_notes(execution["advisory_outcomes"]),
        "", ("The provisional IDA3 quantity from the earlier IDA2 plan entered none of the solved two-hour horizons in any four-auction XBID run."
             if not any(n_provisional) else "Eligible provisional IDA3 product observations in the solved four-auction horizons totaled "
             + ", ".join(f"{n:,}" for n in n_provisional) + " for seeds 43, 44 and 45."), "",
        "## Historical inputs and interpretation", "",
        f"Curated PV uses {pv_counts['metered_ac']:,} metered quarters, {pv_counts['monthly_night_zero']:,} nighttime zeros and {estimated:,} modeled quarters. "
        "Decisions use the latest released deterministic weather issue and reviewed farm PV model. Auction decisions use gate-specific Chronos-2 median forecasts. "
        "The PV model and feature selection were prepared retrospectively. Market inputs use stored revisions and assumed publication timing. GME supplies auction clearing prices and Terna supplies imbalance settlement. The four-auction paths follow the recorded July 13 IDA3 and July 16 IDA1 cancellations.",
        "", "The fill proxy draws accepted opposite-side award legs from the preceding hour of the open session for the same NORD product. "
        "A selected leg is retired after its first use, including any unused volume. Historical awards provide a reference for transaction prices and sizes. "
        "Live order availability, queue priority, bid–ask depth and price impact are unobserved. The three seeds describe sensitivity to this fill proxy in one realized month.",
        "", "The earlier July replay used an end-of-day advisory horizon and a higher wear coefficient. Comparing its outcomes to this study combines changes in inventory valuation, look-ahead and wear pricing.",
        "", execution["description"],
        "", "[Monthly metrics](monthly_metrics.csv) · [Daily metrics](daily_metrics.csv) · [Monthly paired differences](paired_monthly_deltas.csv) · [Daily paired differences](paired_daily_deltas.csv) · [Seed ranges](seed_summary.csv)",
        "", "[DA daily comparison](da_comparison.png) · [Four-auction daily comparison](four_auction_comparison.png) · [Provenance](provenance.json) · [DA comparison audit](da_audit.json) · [Four-auction comparison audit](four_auction_audit.json)", ""])
    (out / "summary.md").write_text("\n".join(lines))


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
    return {"optimal":int(d.status.eq("optimal").sum()), "other_plans":int((d.has_plan.eq(True) & ~d.status.eq("optimal")).sum()),
            "no_open_products":len(closed), "failure_reasons":reasons,
            "closed_cutoffs_utc":[t.isoformat() for t in closed], "rejected_cutoffs_utc":[t.isoformat() for t in cuts],
            "max_grid_residual_mw":max(differences) if differences else None}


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


def combine(da_root, all_root, out, initial_workers=None):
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
            require((inv["planning_horizon_policy"], inv["terminal_soc_policy"], inv["horizon_minutes"]) ==
                    ("trading_window", "midnight_in_trading_window", 120), "Wrong physical horizon or inventory policy")
        spread = values.loc[names[1:]].agg(["min", "median", "max"]).T.rename_axis("metric").reset_index()
        spreads.append(spread.assign(matched_control=control))
        frames.append(values.assign(matched_control=control))
        days.append(historical.assign(matched_control=control))
        shifts.append(paired.assign(matched_control=control))
        daily_shifts.append(by_day.assign(matched_control=control))
    merged = pd.concat(frames)
    require(merged.index.is_unique and merged.pv_mwh.max()-merged.pv_mwh.min() < 1e-6, "Strategies or PV differ")
    execution = execution_history(da_root, manifests[0], initial_workers)
    outcomes = {arm:advisory_outcomes(root, arm) for control, root in zip(CONTROLS, roots) for arm in seed_arms(control)}
    execution["advisory_outcomes"] = outcomes
    out.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out / "monthly_metrics.csv")
    pd.concat(days).to_csv(out / "daily_metrics.csv")
    pd.concat(shifts).to_csv(out / "paired_monthly_deltas.csv")
    pd.concat(daily_shifts).to_csv(out / "paired_daily_deltas.csv")
    pd.concat(spreads).to_csv(out / "seed_summary.csv", index=False)
    source = {"execution_history":execution}
    for root, control, prefix, manifest, pre in zip(roots, CONTROLS, ("da", "four_auction"), manifests, preflights):
        shutil.copyfile(root / "independent_audit.json", out / f"{prefix}_audit.json")
        shutil.copyfile(root / "daily_comparison.png", out / f"{prefix}_comparison.png")
        files = ("manifest.json", "preflight.json", "independent_audit.json", "monthly_metrics.csv", "daily_metrics.csv",
                 *(f"arm_configs/{arm}.json" for arm in manifest["cases"]))
        config = read_json(root / "arm_configs" / f"{control}.json")
        source[control] = {"source_run":root.name, "manifest":manifest, "preflight":pre,
                           "battery":config["battery"], "degradation":config["degradation"],
                           "report_sha256":{p:hashlib.sha256((root / p).read_bytes()).hexdigest() for p in files}}
    (out / "provenance.json").write_text(json.dumps(source, indent=2) + "\n")
    summary(out, merged, audits, preflights[0], execution)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("da_root", type=Path)
    parser.add_argument("all_auctions_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--initial-workers", type=int, help="Annotate and verify the recorded July worker-pool restart")
    args = parser.parse_args()
    combine(args.da_root, args.all_auctions_root, args.output, args.initial_workers)
