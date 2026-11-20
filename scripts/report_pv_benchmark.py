"""Rebuild realized cash from trades and physical output, then compare paired calendar days."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from bess_pv_trading.reporting.research_study import _calendar_blocks, _statistics
from bess_pv_trading.simulation.chronos_price_database import file_sha256
from bess_pv_trading.simulation.continuous import _atomic_json
from bess_pv_trading.simulation.continuous_inputs import ensemble_at_cutoff
from bess_pv_trading.simulation.literature_benchmark import ADVISERS, GATES, SOURCE
from scripts.report_xbid_participation import (check, check_auction_plans, check_chronos_prices,
    check_fee_schedule, check_market_prices, check_physics, check_source_fills, close, utc, venue_volumes)


def score_forecasts(destination, prepared, case):
    """Score only eligible auction delivery products at their original information cutoffs."""
    if case.name not in {SOURCE, "frozen_da_pv", "auction_ensemble_stochastic"}:
        return
    members = case.auction_pv == "ensemble_stochastic"
    if not members:
        columns = ["delivery_day", "auction", "forecast_role", "interval_start_utc", "pv_ac_forecast_mw",
                   "pv_forecast_vintage_utc", "pv_forecast_available_at_utc"]
        frame = pd.read_csv(destination / "csv/pv_forecast_inputs.csv", usecols=columns)
        point = frame.loc[frame.forecast_role.eq("target_delivery")].copy()
        point["start"] = utc(point.interval_start_utc)
        point = point.set_index(["delivery_day", "auction", "start"]).sort_index()
    rows = []
    for day, book in prepared["days_data"].items():
        for event in book["schedule"]:
            indices = list(event.eligible_intervals)
            starts = pd.DatetimeIndex(book["grid"].starts)[indices]
            actual = book["realized_pv"][indices]
            if members:
                paths, _, issue = ensemble_at_cutoff(book, prepared["provenance"]["pv_ensemble"][day], event.submission_at, starts)
                vintage, available = issue["forecast_vintage_utc"], issue["available_at_utc"]
            else:
                target = point.loc[(day, event.auction), :].loc[starts]
                paths = target.pv_ac_forecast_mw.to_numpy()[None, :]
                if target.pv_forecast_vintage_utc.nunique() != 1 or target.pv_forecast_available_at_utc.nunique() != 1:
                    raise ValueError("A scored auction curve must have one eligible issue")
                vintage, available = target.pv_forecast_vintage_utc.iloc[0], target.pv_forecast_available_at_utc.iloc[0]
            if not pd.Timestamp(vintage) <= pd.Timestamp(available) <= event.submission_at:
                raise ValueError("Forecast release exceeds auction cutoff")
            error = paths.mean(axis=0) - actual
            row = dict(day=day, gate=event.auction, cutoff_utc=event.submission_at.isoformat(),
                vintage_utc=vintage, available_at_utc=available, products=len(actual), mean_error_mw=error.mean(),
                mae_mw=np.abs(error).mean(), rmse_mw=np.sqrt((error**2).mean()), scenarios=len(paths))
            if members:
                # Empirical CRPS using sorted, equally weighted ensemble members.
                n = len(paths)
                coefficients = (2*np.arange(1, n+1)-n-1)[:, None] / n**2
                crps = np.abs(paths-actual).mean(axis=0) - (coefficients*np.sort(paths, axis=0)).sum(axis=0)
                lo, hi = np.quantile(paths, [0.1, 0.9], axis=0)
                row.update(crps_mw=crps.mean(), coverage_80=((actual>=lo)&(actual<=hi)).mean(),
                           width_80_mw=(hi-lo).mean())
            rows.append(row)
    pd.DataFrame(rows).to_csv(destination / "csv/gate_forecast_scores.csv", index=False)


def audit_trajectory(destination, config, case, prepared, *, output_csv=None):
    """Validate market clocks, cash, wear, source meters, auction budgets and actual continuity."""
    csv = destination / "csv"
    d = pd.read_csv(csv / "realized_dispatch.csv", float_precision="round_trip")
    trades = pd.read_csv(csv / "accepted_trades.csv", float_precision="round_trip")
    check_physics(d, config, prepared["plant"].battery)
    close(d.pv_ac_mw, prepared["full_realized_pv"], "Dispatch PV differs from selected realization")
    check_fee_schedule(trades, config.get("transaction_fees", {}))
    check(~trades.trade_id.duplicated() & trades.interval_id.isin(d.interval_id), "Invalid trade identity")
    close(trades.cashflow_eur, trades.quantity_mwh*trades.price_eur_per_mwh, "Trade cash mismatch")
    auctions = trades.loc[trades.auction.ne("XBID")]
    fills = trades.loc[trades.auction.eq("XBID")]
    check(auctions.auction.isin(case.gates), "Wrong participation profile")
    check(utc(auctions.submission_time).lt(utc(auctions.publication_time)), "Publication precedes submission")
    check_market_prices(config, d, auctions)
    aq, xq = (venue_volumes(d, frame, "quantity_mwh") for frame in (auctions, fills))
    ac, xc = (venue_volumes(d, frame, "cashflow_eur") for frame in (auctions, fills))
    fees = venue_volumes(d, trades, "transaction_fee_eur")
    imbalance = d.grid_mw*d.duration_hours-aq-xq
    close(d.net_position_mwh, aq+xq, "Position disagrees with immutable trades")
    close(d.imbalance_mwh, imbalance, "Physical imbalance disagrees with positions")
    settlement = (imbalance.clip(lower=0)*d.imbalance_price_eur_mwh
                  + imbalance.clip(upper=0)*d.get("imbalance_negative_price_eur_mwh", d.imbalance_price_eur_mwh))
    imports = (-d.grid_mw).clip(lower=0)*d.duration_hours*config["trading"]["grid_import_fee_eur_per_mwh"]
    close(d.imbalance_cashflow_eur, settlement, "Settlement mismatch")
    close(d.import_fee_eur, imports, "Import fees mismatch")
    close(d.transaction_fee_eur, fees, "Trading fees mismatch")
    close(d.imbalance_penalty_eur, np.zeros(len(d)), "Planning penalty entered realized cash")
    net = ac+xc+settlement-fees-imports-d.degradation_eur
    close(d.net_profit_eur, net, "Realized net cash mismatch")
    proof = {"status": "passed", "ledger_trades": len(trades)}
    attempts = json.loads((destination / "json/optimization_attempts.json").read_text())
    if not case.frozen_book:
        proof["price_information"] = check_chronos_prices(destination, destination, config, auctions,
            prepared["provenance"]["energy_price_forecasts"])
        _, carried = check_auction_plans(pd.read_csv(csv / "expected_dispatch_plans.csv"), attempts, d,
            config["battery"], config["execution"]["validation_physical_absolute_tolerance"])
        proof["auction_fallbacks"] = carried
    battery = prepared["plant"].battery
    daily = pd.DataFrame(dict(delivery_day=d.delivery_day, pv_mwh=d.pv_ac_mw*d.duration_hours,
        signed_imbalance_mwh=imbalance, abs_imbalance_mwh=abs(imbalance), surplus_mwh=imbalance.clip(lower=0),
        shortfall_mwh=(-imbalance).clip(lower=0), curtailment_mwh=d.curtailment_mw*d.duration_hours,
        charge_mwh=d.charge_mw*d.duration_hours, discharge_mwh=d.discharge_mw*d.duration_hours,
        throughput_mwh=d.throughput_mwh, actual_efc=d.throughput_mwh/(2*battery.capacity_mwh),
        wear_eur=d.degradation_eur, trading_fees_eur=fees, import_fees_eur=imports,
        auction_cash_eur=ac, xbid_cash_eur=xc, imbalance_cash_eur=settlement, net_profit_eur=net))
    for gate in GATES:
        venue = auctions.loc[auctions.auction.eq(gate)]
        daily[gate.lower()+"_cash_eur"] = venue_volumes(d, venue, "cashflow_eur")
        daily[gate.lower()+"_sold_mwh"] = venue_volumes(d, venue[venue.quantity_mwh>0], "quantity_mwh")
        daily[gate.lower()+"_bought_mwh"] = -venue_volumes(d, venue[venue.quantity_mwh<0], "quantity_mwh")
    if case.realized == "metered":
        sources = pd.Series("raw_metered_ac", index=d.index)
    else:
        labels = {row["interval_id"]: row["source"] for book in prepared["days_data"].values()
                  for row in book["pv_provenance"]["curated_realized_pv"]["interval_sources"]}
        sources = d.interval_id.map(labels)
        check(sources.notna(), "Missing reviewed PV source")
    synthetic = sources.str.contains("pvlib|synthetic", case=False)
    daily["synthetic_quarters"] = synthetic.astype(int)
    daily["total_quarters"] = 1
    daily["synthetic_pv_mwh"] = daily.pv_mwh.where(synthetic, 0.)
    daily["synthetic_curtailment_mwh"] = daily.curtailment_mwh.where(synthetic, 0.)
    daily["filled_mwh"] = venue_volumes(d, fills.assign(volume=fills.quantity_mwh.abs()), "volume")
    daily["xbid_sold_mwh"] = venue_volumes(d, fills[fills.quantity_mwh>0], "quantity_mwh")
    daily["xbid_bought_mwh"] = -venue_volumes(d, fills[fills.quantity_mwh<0], "quantity_mwh")
    daily = daily.groupby("delivery_day").sum()
    daily["requested_mwh"] = 0.
    if case.adviser != "off":
        proxy = pd.read_csv(csv / "xbid_fills.csv")
        check_source_fills(proxy, Path(config["_project_root"]) / config["xbid"]["database"], case.liquidity)
        check(set(proxy.trade_id) == set(fills.trade_id), "XBID fills differ from binding ledger")
        if len(proxy):
            rows = proxy.set_index("trade_id").loc[fills.trade_id]
            for column, ledger_column in (("signed_mwh", "quantity_mwh"), ("price_eur_per_mwh", "price_eur_per_mwh"),
                                          ("transaction_fee_eur", "transaction_fee_eur")):
                close(rows[column], fills[ledger_column], "XBID source and financial ledger disagree")
        orders = pd.read_csv(csv / "xbid_requests.csv")
        if len(orders):
            elapsed = utc(orders.delivery_start_utc)-utc(orders.cutoff_utc)
            check(elapsed.gt(pd.Timedelta(0)) & elapsed.le(pd.Timedelta(minutes=config["xbid"]["horizon_minutes"])),
                  "XBID request outside trading window")
            check(orders.filled_mwh.abs().le(orders.available_mwh+1e-8) &
                  orders.filled_mwh.abs().le(orders.requested_mwh.abs()+1e-8), "Unbacked XBID fill")
            if case.adviser in {"forecast_only", "forecast_soc"}:
                duration = .25
                adjustment = np.zeros(len(orders))
                if case.adviser == "forecast_soc":
                    reference = battery.capacity_mwh*config["realtime_mpc"]["terminal_soc_target_percent"]/100
                    close(orders.reference_soc_mwh, reference, "Incorrect SOC reference")
                    excess = orders.projected_start_mwh*(1 - battery.self_discharge_per_hour)**duration - np.clip(
                        reference, battery.energy_min_mwh, battery.maximum_energy)
                    limit = battery.max_power_mw*duration
                    adjustment = np.clip(np.where(excess>=0, excess*battery.eta_discharge, excess/battery.eta_charge), -limit, limit)
                close(orders.soc_adjustment_mwh, adjustment, "Incorrect SOC correction")
                lo, hi = -prepared["plant"].poi_import_mw*duration, prepared["plant"].poi_export_mw*duration
                close(orders.planned_grid_mwh, np.clip(orders.forecast_pv_mw*duration+adjustment, lo, hi), "Incorrect declared energy")
                from bess_pv_trading.simulation.xbid_market import quantize_mwh
                desired = orders.planned_grid_mwh-orders.planning_position_mwh
                bounded = desired.clip(lo-orders.binding_position_mwh, hi-orders.binding_position_mwh)
                close(orders.requested_mwh, bounded.map(quantize_mwh), "Rule requested the wrong signed lots")
            matched = proxy.groupby(["cutoff_utc","interval_id"]).signed_mwh.sum()
            key = pd.MultiIndex.from_frame(orders[["cutoff_utc","interval_id"]])
            check(key.is_unique and matched.index.isin(key).all(), "XBID fill/request linkage mismatch")
            close(orders.filled_mwh, matched.reindex(key, fill_value=0.).values, "XBID request did not book its fills")
            days = utc(orders.delivery_start_utc).dt.tz_convert("Europe/Rome").dt.strftime("%Y-%m-%d")
            daily["requested_mwh"] = orders.requested_mwh.abs().groupby(days).sum().reindex(daily.index, fill_value=0)
    else:
        check(fills.empty, "XBID trades in an auction-only case")
    by_day = d.groupby("delivery_day")
    daily["energy_start_mwh"] = by_day.energy_start_mwh.first()
    daily["energy_end_mwh"] = by_day.energy_end_mwh.last()
    # Common observed DA mark values only the change in stored deliverable energy.
    marks = auctions.loc[auctions.auction.eq("DA")].groupby("delivery_day").price_eur_per_mwh.mean()
    daily["inventory_change_mwh"] = daily.energy_end_mwh-daily.energy_start_mwh
    daily["da_mark_eur_per_mwh"] = marks
    daily["mpc_fallbacks"] = by_day.mpc_fallback.sum() if "mpc_fallback" in d else 0
    daily["auction_fallbacks"] = pd.Series([r["delivery_day"] for r in attempts if r.get("fallback_applied")],
        dtype="str").value_counts().reindex(daily.index, fill_value=0)
    # Report computational effort for actual decisions separately from realized cash.
    mpc_log = destination / "json/mpc_solves.json"
    mpc_solves = json.loads(mpc_log.read_text()) if mpc_log.is_file() else []
    for label, records in (("auction", attempts), ("mpc", mpc_solves)):
        daily[label+"_solves"] = 0
        daily[label+"_solver_seconds"] = 0.
        if records:
            log = pd.DataFrame(records)
            daily[label+"_solves"] = log.groupby("delivery_day").size().reindex(daily.index, fill_value=0)
            runtime = "runtime_seconds" if "runtime_seconds" in log else "solver_runtime_seconds"
            if runtime in log:
                daily[label+"_solver_seconds"] = log.groupby("delivery_day")[runtime].sum().reindex(daily.index, fill_value=0)
    daily["ac_rating_mw"] = config["farms"][str(config["farm_id"])]["ac_capacity_kw"]/1000
    daily["eta_discharge"] = battery.eta_discharge
    daily.to_csv((output_csv or csv) / "benchmark_daily.csv")
    score_forecasts(destination, prepared, case)
    proof.update(pv_source_counts=sources.value_counts().to_dict(), days=len(daily),
                 total_profit_eur=float(net.sum()), final_energy_mwh=float(d.energy_end_mwh.iloc[-1]))
    return proof


def reconcile_pilot(folder, cases, reference_path, tolerances, protocol):
    """Require the same July days and policies and check each archived daily outcome."""
    expected = pd.read_csv(reference_path).set_index(["arm", "delivery_day"])
    actual = pd.concat({c.name: pd.read_csv(folder / "runs" / c.name / "csv/benchmark_daily.csv").set_index("delivery_day")
                        for c in cases}, names=["arm"])
    if not actual.index.is_unique or set(actual.index) != set(expected.index):
        raise ValueError("July reproduction has different policy/day pairs")
    errors = (actual[list(tolerances)] - expected[list(tolerances)]).abs()
    errors.to_csv(folder.parent / "archive_daily_absolute_errors.csv")
    maxima = errors.max()
    passed = np.isfinite(errors).all().all() and (maxima <= pd.Series(tolerances)).all()
    _atomic_json(folder.parent / "archive_reconciliation.json", dict(status="passed" if passed else "failed",
        protocol=protocol, reference_sha256=file_sha256(reference_path), policy_days=len(actual),
        maximum_daily_errors=maxima.to_dict(), tolerances=tolerances))
    if not passed:
        raise ValueError("July reproduction exceeds the declared tolerance. Inspect archive_daily_absolute_errors.csv")


def family(case):
    return case.name if case.seed is None else case.name.removesuffix(f"_{case.seed}")


def contrasts(cases):
    """Predeclared comparisons. Each edge changes one model or information component."""
    pairs = []
    profiles = {case.gates: case.name for case in cases if case.name.startswith("auction_da")}
    for profile, name in profiles.items():
        for gate in profile[1:]:
            pairs.append((name, profiles[tuple(g for g in profile if g != gate)]))
    pairs.extend((SOURCE, ref) for ref in ("forecast_nomination", "rsm1", "rsm2", "frozen_da_pv"))
    pairs.extend([("rsm2", "rsm1"), ("mpc_off", SOURCE),
        ("auction_ensemble_stochastic", "auction_ensemble_mean"), ("fixed_ensemble_members", "fixed_ensemble_mean"),
        ("fixed_rt1", SOURCE), ("fixed_rt2", SOURCE), ("fixed_rt2", "fixed_rt1"), ("fixed_mpc", SOURCE),
        ("fixed_mpc", "fixed_rt2"), ("fixed_ensemble_mean", "fixed_mpc"), ("auction_ensemble_mean", SOURCE),
        ("mpc_dispatch_residual", "tracker_forecast_soc"), ("metered_mpc_off", "mpc_off")])
    for control, off in (("tracker", SOURCE), ("mpc", "mpc_off")):
        for adviser in ADVISERS:
            pairs.append((f"{control}_{adviser}", off))
        pairs.extend([(f"{control}_forecast_soc", f"{control}_forecast_only"),
                      (f"{control}_dispatch_residual", f"{control}_forecast_soc")])
    available = {family(c) for c in cases}
    for adviser in ADVISERS:
        pairs.append((f"mpc_{adviser}", f"tracker_{adviser}"))
        if f"metered_mpc_{adviser}" in available:
            pairs.extend([(f"metered_mpc_{adviser}", "metered_mpc_off"),
                          (f"metered_mpc_{adviser}", f"mpc_{adviser}"),
                          (f"liquidity_mpc_{adviser}", f"mpc_{adviser}")])
    return list(dict.fromkeys(pairs))


def paired_reports(daily, cases, bootstrap):
    """Match seed and farm before resampling whole dates across the entire study."""
    summary, by_seed = [], []
    days = sorted(daily.delivery_day.unique())
    farms = sorted(daily.farm.unique())
    draws, segments = _calendar_blocks(days, bootstrap["block_days"], bootstrap["samples"], bootstrap["seed"])
    for treatment, reference in contrasts(cases):
        arms = [daily.loc[daily.family.eq(key)] for key in (treatment, reference)]
        if any(arm.empty for arm in arms):
            raise ValueError(f"Incomplete policies for {treatment} versus {reference}")
        seed_sets = [set(arm.seed) for arm in arms]
        stochastic = [s for s in seed_sets if s != {-1}]
        if len(stochastic) == 2 and stochastic[0] != stochastic[1]:
            raise ValueError("Paired comparisons require identical fill seeds")
        samples = []
        for seed in sorted(stochastic[0] if stochastic else {-1}):
            selected = [arm.loc[arm.seed.eq(-1 if seeds == {-1} else seed)].set_index(["delivery_day", "farm"])
                        for arm, seeds in zip(arms, seed_sets)]
            target, control = selected
            if not target.index.is_unique or set(target.index) != set(control.index) or len(target) != len(days)*len(farms):
                raise ValueError(f"Incomplete matched dates for {treatment}/{reference}/{seed}")
            metrics = ["net_profit_eur", "abs_imbalance_mwh", "curtailment_mwh", "wear_eur", "imbalance_cash_eur"]
            delta = target[metrics].subtract(control[metrics])
            delta["eur_per_mw_day"] = delta.net_profit_eur/target.ac_rating_mw
            samples.append(delta)
            for farm, group in delta.groupby(level="farm"):
                baseline = control.xs(farm, level="farm").sort_index()
                experimental = target.xs(farm, level="farm").sort_index()
                base_profit = baseline.net_profit_eur.sum()
                mark = baseline.da_mark_eur_per_mwh.iloc[-1]*baseline.eta_discharge.iloc[-1]
                inventory_difference = experimental.inventory_change_mwh.sum() - baseline.inventory_change_mwh.sum()
                by_seed.append(dict(treatment=treatment, reference=reference, seed=seed, farm=farm,
                    reference_profit_eur=base_profit, percentage_gain=100*group.net_profit_eur.sum()/base_profit if base_profit>0 else None,
                    delta_inventory_adjusted_profit_eur=group.net_profit_eur.sum() + inventory_difference*mark,
                    delta_profit_eur=group.net_profit_eur.sum(), winning_days=int((group.net_profit_eur>0).sum()),
                    delta_imbalance_mwh=group.abs_imbalance_mwh.sum(), delta_curtailment_mwh=group.curtailment_mwh.sum()))
        mean = pd.concat(samples).groupby(level=["delivery_day","farm"]).mean()
        for metric in mean.columns:
            wide = mean[metric].unstack("farm").loc[days, farms]
            # Fleet is the equal-farm average of independent price-taking replays.
            wide["farm_average"] = wide.mean(axis=1)
            for farm, stats in zip(wide.columns, _statistics(wide.to_numpy(), draws, bootstrap["confidence"], segments)):
                values = wide[farm]
                summary.append(dict(treatment=treatment, reference=reference, farm=farm, metric=metric,
                    fill_seeds=len(stochastic[0]) if stochastic else 0, winning_days=int((values>0).sum()),
                    p05_daily_delta=values.quantile(.05), worst_day_delta=values.min(), **stats))
    return pd.DataFrame(summary), pd.DataFrame(by_seed)


def report(root, settings, configs, cases):
    """Publish paired, farm-normalized and tail outcomes only after every trajectory has passed audit."""
    frames, scores = [], []
    manifest = json.loads((root / "preflight.json").read_text())
    if (manifest["trajectories_per_farm"] != json.loads(json.dumps([asdict(c) for c in cases]))
            or manifest["bootstrap"] != settings["bootstrap"]):
        raise ValueError("Requested reporting design differs from the pinned study")
    for farm in configs:
        for case in cases:
            dest = root / f"farm_{farm}/runs" / case.name
            audit = json.loads((dest / "json/benchmark_audit.json").read_text())
            path = dest / "csv/benchmark_daily.csv"
            if audit["status"] != "passed" or audit["daily_sha256"] != file_sha256(path):
                raise ValueError(f"Invalid audit for {farm}/{case.name}")
            df = pd.read_csv(path)
            if list(df.delivery_day) != manifest["days"]:
                raise ValueError(f"Wrong scored days for {farm}/{case.name}")
            frames.append(df.assign(farm=farm, case=case.name, family=family(case), seed=case.seed if case.seed is not None else -1))
            score = dest / "csv/gate_forecast_scores.csv"
            if score.exists():
                scores.append(pd.read_csv(score).assign(farm=farm, case=case.name))
    path = root / "report"
    path.mkdir(exist_ok=True)
    daily = pd.concat(frames, ignore_index=True)
    daily.to_csv(path / "daily.csv", index=False)
    if scores:
        pd.concat(scores, ignore_index=True).to_csv(path / "gate_forecast_scores.csv", index=False)
    keys = ["farm", "case", "family", "seed"]
    rows = []
    for group_key, group in daily.groupby(keys):
        profit = group.net_profit_eur
        rating = group.ac_rating_mw.iloc[0]
        inventory = group.energy_end_mwh.iloc[-1] - group.energy_start_mwh.iloc[0]
        marked = inventory*group.eta_discharge.iloc[-1]*group.da_mark_eur_per_mwh.iloc[-1]
        totals = group.select_dtypes("number").drop(columns=["farm","seed","ac_rating_mw","eta_discharge",
            "energy_start_mwh","energy_end_mwh","da_mark_eur_per_mwh"]).sum().to_dict()
        rows.append(dict(zip(keys, group_key), **totals, days=len(group),
            eur_per_mw_day=profit.mean()/rating, eur_per_mwh_pv=profit.sum()/group.pv_mwh.sum() if group.pv_mwh.sum() else None, p05_daily_profit_eur=profit.quantile(.05),
            worst_5pct_mean_daily_profit_eur=profit.nsmallest(max(1, int(np.ceil(.05*len(profit))))).mean(),
            worst_daily_profit_eur=profit.min(), terminal_energy_mwh=group.energy_end_mwh.iloc[-1],
            terminal_inventory_mark_eur=marked, inventory_adjusted_profit_eur=profit.sum()+marked,
            abs_imbalance_pct_pv=100*group.abs_imbalance_mwh.sum()/group.pv_mwh.sum() if group.pv_mwh.sum() else None,
            curtailment_pct_pv=100*group.curtailment_mwh.sum()/group.pv_mwh.sum() if group.pv_mwh.sum() else None,
            fill_pct=100*group.filled_mwh.sum()/group.requested_mwh.sum() if group.requested_mwh.sum() else None))
    totals = pd.DataFrame(rows)
    totals.to_csv(path / "per_seed_and_farm.csv", index=False)
    means = totals.groupby(["farm","family"])[["net_profit_eur","eur_per_mw_day","abs_imbalance_pct_pv",
        "curtailment_pct_pv","worst_5pct_mean_daily_profit_eur","inventory_adjusted_profit_eur"]].mean()
    means.to_csv(path / "policy_means.csv")
    daily["month"] = daily.delivery_day.str[:7]
    daily.groupby(keys+["month"])[["net_profit_eur","abs_imbalance_mwh","curtailment_mwh","wear_eur",
        "auction_cash_eur","xbid_cash_eur","imbalance_cash_eur","trading_fees_eur","import_fees_eur"]].sum().to_csv(path / "monthly.csv")
    paired, seed_deltas = paired_reports(daily, cases, settings["bootstrap"])
    paired.to_csv(path / "paired_comparisons.csv", index=False)
    seed_deltas.to_csv(path / "paired_seed_deltas.csv", index=False)
    import matplotlib.pyplot as plt
    main = paired.loc[paired.farm.eq("farm_average") & paired.metric.eq("eur_per_mw_day") &
        paired.treatment.isin([SOURCE, "fixed_mpc", "mpc_dispatch_residual", "auction_ensemble_stochastic",
                               "fixed_ensemble_members"])]
    if len(main):
        fig, ax = plt.subplots(figsize=(9, max(3, .36*len(main))))
        ys = np.arange(len(main))
        ax.hlines(ys, main.ci_lower.to_numpy(float), main.ci_upper.to_numpy(float), color="#267086")
        ax.scatter(main.mean_daily_difference, ys, color="#173d49")
        ax.set_yticks(ys, main.treatment+" vs "+main.reference)
        ax.axvline(0, color="grey", linewidth=.8)
        ax.set_xlabel("Paired difference in realized net profit (€/MW AC/day)")
        fig.tight_layout()
        fig.savefig(path / "paired_profit.png", dpi=180)
        plt.close(fig)
    _atomic_json(path / "audit.json", dict(status="passed", identity=manifest["identity"],
        trajectories=len(frames), independent_dates=len(manifest["days"]), bootstrap=settings["bootstrap"]))
