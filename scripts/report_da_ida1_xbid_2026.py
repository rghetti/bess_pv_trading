"""Compare completed farm replays and separate archival quantity-bid references."""
from __future__ import annotations

from hashlib import file_digest
from itertools import product
import json
import math
from pathlib import Path

import pandas as pd


FARMS = (1, 345, 901, 910)
POLICIES = {
    "auction_only": "DA/IDA1 steps, no XBID",
    "k25": "DA/IDA1 steps + K25",
    "rolling_intrinsic": "DA/IDA1 steps + rolling intrinsic DP",
    "pv_reservation": "DA/IDA1 steps + PV reservation prices",
}
ARCHIVE_ARMS = {"original_auction_only": "all_auctions", "original_k25": "all_auctions_xbid_43"}
LABELS = {**POLICIES, "original_auction_only": "Archived quantities, no XBID",
          "original_k25": "Archived quantities + K25"}
PAIRS = (
    ("k25", "auction_only"),
    ("rolling_intrinsic", "auction_only"),
    ("rolling_intrinsic", "k25"),
    ("pv_reservation", "auction_only"),
    ("pv_reservation", "k25"),
)
ARCHIVE_PAIRS = (("original_k25", "original_auction_only"), ("auction_only", "original_auction_only"),
                 ("k25", "original_k25"), ("rolling_intrinsic", "original_k25"),
                 ("pv_reservation", "original_k25"))
SUM_FIELDS = (
    "net_profit_eur", "auction_revenue_eur", "xbid_cashflow_eur", "imbalance_cashflow_eur",
    "transaction_fee_eur", "xbid_fee_eur", "import_fee_eur", "degradation_eur", "imbalance_penalty_eur",
    "absolute_imbalance_mwh", "signed_imbalance_mwh", "positive_imbalance_mwh", "negative_imbalance_mwh",
    "pv_realized_energy_mwh", "curtailment_mwh", "charge_mwh", "discharge_mwh", "throughput_mwh",
    "grid_import_mwh", "grid_export_mwh", "fallback_count", "validation_warning_count",
    "requested_xbid_mwh", "filled_xbid_mwh",
)
PAIR_FIELDS = (*SUM_FIELDS, "worst_decile_mean_daily_eur", "end_soc_pct", "end_energy_mwh")


def _ratio(numerator, denominator):
    return 100 * numerator / denominator if abs(denominator) > 1e-9 else math.nan


def _sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pin_reference_archives(reference_root, farms):
    """Validate archived quantity runs and pin the files read by the report."""
    root = Path(reference_root).resolve()
    manifest_path = root / "manifest.json"
    audit_path = root / "report/audit.json"
    manifest, audit = _json(manifest_path), _json(audit_path)
    if (manifest.get("status") != "complete" or audit.get("status") != "passed"
            or manifest["identity"] != audit["batch_identity"]
            or manifest["git_revision"] != audit["run_revision"]
            or any(manifest[name] != audit[name] for name in ("start_date", "end_date", "farms"))):
        raise ValueError("Archived quantity batch and audit identities differ")
    days = pd.date_range(manifest["start_date"], manifest["end_date"]).strftime("%Y-%m-%d").tolist()
    if manifest["days"] != days or audit["days_observed"] != len(days):
        raise ValueError("Archived quantity batch has invalid delivered dates")
    for farm in farms:
        if farm not in manifest["farms"]:
            raise ValueError(f"Missing archived farm {farm}")
    farms_pinned = {}
    for farm in farms:
        key = str(farm)
        audit_receipt = audit["farm_audits"][key]
        farm_audit_path = root / audit_receipt["path"]
        farm_audit = _json(farm_audit_path)
        identity = manifest["prepared_farms"][key]
        if (audit_receipt["sha256"] != _sha256(farm_audit_path) or farm_audit.get("status") != "passed"
                or farm_audit["farm"] != farm or farm_audit["dates"] != [days[0], days[-1]]
                or farm_audit["identity"] != identity):
            raise ValueError(f"Archived audit receipt does not match farm {farm}")
        arms = {}
        for policy, label in ARCHIVE_ARMS.items():
            case = root / f"farm_{farm}" / "runs" / label
            artifact_names = ["json/manifest.json", "json/study_config.json", "csv/daily_kpis.csv"]
            include_xbid = policy == "original_k25"
            if include_xbid:
                artifact_names.extend(["json/xbid_market.json", "csv/xbid_requests.csv"])
            run = _json(case / "json/manifest.json")
            config = _json(case / "json/study_config.json")
            if (f"farm_{farm}/{label}" not in manifest["completed"] or label not in farm_audit["arms"]
                    or run.get("status") != "complete" or run["days"] != days
                    or run["input_fingerprint"] != identity["input_fingerprint"]
                    or config["plant"]["farm_id"] != farm or config["xbid"]["enabled"] is not include_xbid
                    or config.get("auction_steps", {}).get("enabled", False)):
                raise ValueError(f"Invalid archived quantity run for farm {farm} / {policy}")
            if include_xbid:
                market = _json(case / "json/xbid_market.json")
                if (run["xbid_fingerprint"] != market["fingerprint"]
                        or market["records_sha256"] != farm_audit["arms"][label]["xbid_records_sha256"]
                        or not market["execution"].startswith("best price") or not market["linear_depth_decay"]):
                    raise ValueError(f"Archived K25 execution rule differs for farm {farm}")
            arms[policy] = {"path": str(case.relative_to(root)),
                            "input_fingerprint": run["input_fingerprint"],
                            "config_fingerprint": run["config_fingerprint"],
                            "files": {name: _sha256(case / name) for name in artifact_names}}
        farms_pinned[key] = {"farm_audit": audit_receipt, "input_identity": identity, "arms": arms}
    return {"root": str(root), "revision": manifest["git_revision"], "manifest_sha256": _sha256(manifest_path),
            "audit_sha256": _sha256(audit_path), "start_date": days[0], "end_date": days[-1],
            "days": len(days), "farms": farms_pinned}


def _read_daily(run, days):
    daily = pd.read_csv(run / "csv/daily_kpis.csv", index_col="delivery_day")
    if not daily.index.equals(days):
        raise ValueError(f"Unmatched chronological coverage for {run}")
    for column in ("xbid_cashflow_eur", "xbid_fee_eur"):
        if column not in daily:
            daily[column] = 0.0
    requests = run / "csv/xbid_requests.csv"
    daily[["requested_xbid_mwh", "filled_xbid_mwh"]] = 0.0
    if requests.exists():
        ledger = pd.read_csv(requests, usecols=["delivery_start_utc", "requested_mwh", "filled_mwh"])
        delivery_day = (
            pd.to_datetime(ledger.delivery_start_utc, utc=True, format="mixed")
            .dt.tz_convert("Europe/Rome").dt.strftime("%Y-%m-%d")
        )
        volumes = ledger[["requested_mwh", "filled_mwh"]].abs().groupby(delivery_day).sum()
        if not volumes.index.isin(days).all():
            raise ValueError(f"XBID request outside scored dates for {run}")
        daily[["requested_xbid_mwh", "filled_xbid_mwh"]] = volumes.reindex(days, fill_value=0).to_numpy()
    return daily


def _read_audited_daily(output, farm, policy, days, result):
    run = output / f"farm_{farm}" / "runs" / policy
    audit = _json(run / "audit.json")
    if audit.get("status") != "complete" or audit["days"] != len(days):
        raise ValueError(f"Incomplete ledger audit for farm {farm} / {policy}")
    daily = _read_daily(run, days)
    for observed, audited in (
        (daily.net_profit_eur.sum(), result["net_eur"]),
        (daily.net_profit_eur.sum(), audit["net_profit_eur"]),
        (daily.requested_xbid_mwh.sum(), result["requested_xbid_mwh"]),
        (daily.filled_xbid_mwh.sum(), result["XBID_gross_mwh"]),
    ):
        if not math.isclose(observed, audited, rel_tol=1e-9, abs_tol=1e-5):
            raise ValueError(f"Daily KPIs disagree with audited totals for farm {farm} / {policy}")
    return daily


def _totals(daily):
    totals = daily[list(SUM_FIELDS)].sum().to_dict()
    profits = daily.net_profit_eur
    totals.update(
        worst_decile_mean_daily_eur=profits.nsmallest(math.ceil(len(daily) / 10)).mean(),
        initial_energy_mwh=daily.initial_energy_mwh.iloc[0],
        end_soc_pct=daily.final_soc_percent.iloc[-1],
        end_energy_mwh=daily.final_energy_mwh.iloc[-1],
        curtailment_pct_pv=_ratio(totals["curtailment_mwh"], totals["pv_realized_energy_mwh"]),
        imbalance_pct_pv=_ratio(totals["absolute_imbalance_mwh"], totals["pv_realized_energy_mwh"]),
    )
    return totals


def _paired(farm, policy, reference, candidate, control, differences, scope):
    gain = candidate["net_profit_eur"] - control["net_profit_eur"]
    if not math.isclose(gain, differences.sum(), rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError("Period profit delta disagrees with summed paired daily deltas")
    return {
        "farm": farm, "policy": policy, "reference": reference, "delivery_days": len(differences),
        "comparison_scope": scope, "first_delivery_day": differences.index[0],
        "last_delivery_day": differences.index[-1],
        "policy_initial_energy_mwh": candidate["initial_energy_mwh"],
        "reference_initial_energy_mwh": control["initial_energy_mwh"],
        "policy_net_eur": candidate["net_profit_eur"], "reference_net_eur": control["net_profit_eur"],
        "gain_pct_of_reference_net": _ratio(gain, control["net_profit_eur"]),
        "days_ahead": int((differences > 1e-6).sum()),
        **{f"delta_{field}": candidate[field] - control[field] for field in PAIR_FIELDS},
    }


def _gain_percent(value):
    return f"{value:+.2f}%" if math.isfinite(value) else "—"


def _review(output, plan, totals, comparisons, monthly, reference, archived_comparisons):
    lines = [
        "# Italian NORD auction bidding and continuous trading", "",
        f"All {len(totals)} new trajectories passed the physical and settlement audits. Each covers **{plan['delivery_days']} "
        f"delivery days**, from **{plan['first_day']} through {plan['last_day']}**. Dates run sequentially through "
        f"each trajectory, carrying battery energy and market positions. The replay uses up to {plan['workers']} "
        f"workers and {plan['threads_per_solve']} Gurobi threads per solve.", "",
        "## Realized results", "",
        "| Farm | Policy | Net € | Worst 10% days mean € | Auction cash € | XBID cash € | Imbalance cash € | "
        "Wear € | Trading and import fees € |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (farm, policy), row in totals.items():
        fees = row["transaction_fee_eur"] + row["import_fee_eur"]
        lines.append(
            f"| {farm} | {POLICIES[policy]} | {row['net_profit_eur']:,.2f} | "
            f"{row['worst_decile_mean_daily_eur']:,.2f} | {row['auction_revenue_eur']:,.2f} | "
            f"{row['xbid_cashflow_eur']:,.2f} | {row['imbalance_cashflow_eur']:,.2f} | "
            f"{row['degradation_eur']:,.2f} | {fees:,.2f} |"
        )
    lines.extend([
        "",
        "The downside metric is the mean of the worst ceiling(10% × days) daily profits. Net profit is "
        "realized cash after fees and wear, with ending stored energy shown separately.", "",
        "| Farm | Policy | Absolute imbalance MWh (% of PV) | Curtailed MWh (% of PV) | Battery throughput MWh | "
        "XBID requested / filled MWh | Ending SOC |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for (farm, policy), row in totals.items():
        lines.append(
            f"| {farm} | {POLICIES[policy]} | {row['absolute_imbalance_mwh']:,.2f} ({row['imbalance_pct_pv']:.2f}%) "
            f"| {row['curtailment_mwh']:,.2f} ({row['curtailment_pct_pv']:.2f}%) | {row['throughput_mwh']:,.2f} | "
            f"{row['requested_xbid_mwh']:,.2f} / {row['filled_xbid_mwh']:,.2f} | {row['end_soc_pct']:.2f}% |"
        )
    lines.extend([
        "", "## Paired changes", "",
        "Profit change is policy minus reference. The percentage divides that change by the reference's "
        "realized net profit. Months and days pair by local delivery date. A positive downside change means "
        "the mean of the worst daily profits improved.", "",
        "| Farm | Policy | Reference | Change € | Reference € | Change % | Better days | Downside change € |",
        "|---:|---|---|---:|---:|---:|---:|---:|",
    ])
    for change in comparisons:
        lines.append(
            f"| {change['farm']} | {LABELS[change['policy']]} | {LABELS[change['reference']]} | "
            f"{change['delta_net_profit_eur']:+,.2f} | {change['reference_net_eur']:,.2f} | "
            f"{_gain_percent(change['gain_pct_of_reference_net'])} | {change['days_ahead']} | "
            f"{change['delta_worst_decile_mean_daily_eur']:+,.2f} |"
        )
    lines.extend([
        "", "## Monthly changes against K25 with stepped auctions", "",
        "| Farm | Challenger | Months ahead | Largest gain | Largest loss or smallest gain |",
        "|---:|---|---:|---|---|",
    ])
    groups = monthly.loc[monthly.reference.eq("k25") & monthly.policy.isin(("rolling_intrinsic", "pv_reservation"))]
    for (farm, policy), group in groups.groupby(["farm", "policy"], sort=False):
        gain = group.delta_net_profit_eur
        best, worst = group.loc[gain.idxmax()], group.loc[gain.idxmin()]
        lines.append(
            f"| {farm} | {POLICIES[policy]} | {(gain > 1e-6).sum()}/{len(gain)} | "
            f"{best.month} ({best.delta_net_profit_eur:+,.2f} €) | "
            f"{worst.month} ({worst.delta_net_profit_eur:+,.2f} €) |"
        )
    lines.extend(["", "## Archived quantity-bid comparison", "",
        "The reference runs started in October 2025. They carry inherited SOC into January, use 6,000-cycle "
        "wear economics, apply a two-equivalent-cycle daily cap to auction planning, schedule exact delivery "
        "in the auction planner and impose a 40% planned minimum SOC. These differences make the changes "
        "across studies descriptive. The comparisons above measure changes with matched inputs and constraints. "
        f"[Archived audit]({reference['root']}/report/audit.json) · [Archive fingerprints](original_reference.json)", "",
        "| Farm | Policy | Reference | Scored dates | Change € | Reference € | Change % | "
        "Imbalance change MWh | Curtailment change MWh | Downside change € |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for change in archived_comparisons:
        lines.append(
            f"| {change['farm']} | {LABELS[change['policy']]} | {LABELS[change['reference']]} | "
            f"{change['first_delivery_day']} to {change['last_delivery_day']} | "
            f"{change['delta_net_profit_eur']:+,.2f} | {change['reference_net_eur']:,.2f} | "
            f"{_gain_percent(change['gain_pct_of_reference_net'])} | "
            f"{change['delta_absolute_imbalance_mwh']:+,.2f} | {change['delta_curtailment_mwh']:+,.2f} | "
            f"{change['delta_worst_decile_mean_daily_eur']:+,.2f} |"
        )
    lines.extend([
        "", "## Inputs and market assumptions", "",
        "The original controls use quantity bids. The stepped runs use the same four markets with price–volume "
        "steps at DA and IDA1 and signed quantities at IDA2 and IDA3. The stepped solves use pathwise battery "
        "limits. DA and IDA1 use price paths from each gate's Chronos-2 quantiles. IDA2 and IDA3 use the "
        "Chronos-2 median. Actual published prices determine awards and cash. The allocation study is "
        "retrospective because the PV model and some price feature variants were selected after delivery. "
        "The source receipt pins the archives. [Source hashes](sources.json)", "",
        "Continuous executions take the best eligible opposing historical trade first. Age reduces visible "
        "whole-lot depth linearly over 60 minutes, and a selected leg is retired. The prints proxy available "
        "liquidity. Resting depth and queue priority are unobserved. Rolling intrinsic evaluates the prices "
        "and depth available in that proxy at the decision. The PV reservation benchmark values forecast "
        "revisions against available storage and the previously booked commercial position. "
        "[Rolling intrinsic study](https://doi.org/10.1016/j.apenergy.2026.128550) · "
        "[Renewable-storage bidding study](https://doi.org/10.1016/j.ijpe.2021.108155)", "",
    ])
    config_path = output / f"farm_{FARMS[0]}" / "runs" / "auction_only/json/study_config.json"
    config = json.loads(config_path.read_text())["continuous_optimization"]
    freeze = config.get("weather_archive_tail_freeze_from")
    if freeze and pd.Timestamp(freeze).date() <= pd.Timestamp(plan["last_day"]).date():
        lines.extend([
            f"From {freeze}, all arms retain the last complete weather issue available at "
            f"{config['weather_archive_tail_source_cutoff']}. This supplies the final two delivery dates within "
            "the archived weather input required by the frozen neural models.", "",
        ])
    lines.extend([
        "[Paired monthly figures and operating differences](paired_monthly.csv) · "
        "[Audited arm totals by market](audited_totals.csv) · [Study manifest](study.json)", "",
    ])
    return "\n".join(lines)


def write_report(output, plan, results, reference):
    """Write the complete comparison from independently audited replay ledgers."""
    output = Path(output)
    expected = list(product(FARMS, POLICIES))
    by_case = {(row["farm"], row["policy"]): row for row in results}
    if len(results) != len(expected) or set(by_case) != set(expected):
        raise ValueError("The annual comparison requires all 16 new audited farm-policy trajectories")
    days = pd.date_range(plan["first_day"], plan["last_day"]).strftime("%Y-%m-%d")
    if len(days) != plan["delivery_days"]:
        raise ValueError("Study delivery-day count differs from its stated range")
    daily = {case: _read_audited_daily(output, *case, days, by_case[case]) for case in expected}
    totals = {case: _totals(frame) for case, frame in daily.items()}
    root = Path(reference["root"])
    if pin_reference_archives(root, FARMS) != reference:
        raise ValueError("Archived reference files changed after preflight")
    archive_days = pd.date_range(reference["start_date"], reference["end_date"]).strftime("%Y-%m-%d")
    common_days = days.intersection(archive_days)
    if not len(common_days):
        raise ValueError("The archived quantity runs share no scored delivery days")
    overlap = {case: frame.loc[common_days] for case, frame in daily.items()}
    for farm in FARMS:
        for policy, archive in reference["farms"][str(farm)]["arms"].items():
            overlap[farm, policy] = _read_daily(root / archive["path"], archive_days).loc[common_days]
    comparisons, monthly = _comparisons(daily, PAIRS, "matched")
    archived_comparisons, archived_monthly = _comparisons(overlap, ARCHIVE_PAIRS, "archived_overlap")
    monthly = pd.DataFrame(monthly + archived_monthly)
    review = _review(output, plan, totals, comparisons, monthly, reference, archived_comparisons)
    report_path = output / "review.md"
    monthly_path = output / "paired_monthly.csv"
    for path, content in ((monthly_path, monthly.to_csv(index=False)), (report_path, review)):
        temporary = path.with_suffix(".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    return [report_path, monthly_path]


def _comparisons(daily, pairs, scope):
    totals = {case: _totals(frame) for case, frame in daily.items()}
    by_month = {case: {month: _totals(frame) for month, frame in data.groupby(data.index.str[:7])}
                for case, data in daily.items()}
    comparisons, monthly = [], []
    for farm in FARMS:
        for policy, reference in pairs:
            tested, baseline = (farm, policy), (farm, reference)
            differences = daily[tested].net_profit_eur - daily[baseline].net_profit_eur
            comparisons.append(_paired(farm, policy, reference, totals[tested], totals[baseline], differences, scope))
            for month, values in differences.groupby(differences.index.str[:7]):
                monthly.append({"month": month, **_paired(
                    farm, policy, reference, by_month[tested][month], by_month[baseline][month], values, scope)})
    return comparisons, monthly
