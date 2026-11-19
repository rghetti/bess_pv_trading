"""Audit complete matched NORD replays and summarize actual calendar years, months and study windows."""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_xbid_participation import ZONE, audit_arm, check, file_sha256, utc
from bess_pv_trading.simulation.continuous import _configuration_fingerprint


CONTROLS = ("da_only", "all_auctions")
GATES = ["DA", "IDA1", "IDA2", "IDA3"]
DELTA_METRICS = ("net_profit_eur", "auction_cash_eur", "xbid_cash_eur", "imbalance_cash_eur",
                 "fees_eur", "wear_eur", "abs_imbalance_mwh", "curtailment_mwh", "abs_imbalance_pct_pv",
                 "curtailment_pct_pv", "throughput_mwh", "actual_internal_efc")
SEED_METRICS = ("net_profit_eur", "abs_imbalance_mwh", "curtailment_mwh", "actual_internal_efc")


def load(path):
    with path.open() as stream:
        return json.load(stream)


def canonical_sha(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def matched_control(arm):
    return "all_auctions" if arm.startswith("all_auctions") else "da_only"


def verify_inputs(folder, farm, days, study, preflight):
    """Audit the actual pinned hardware, local calendar, reviewed PV, cutoff weather and price scope."""
    p = load(folder / "json/input_provenance.json")
    check(preflight["farm"] == study["farm_id"] == p["plant"]["farm_id"] == farm, "Wrong farm in prepared assets")
    check(preflight["days"] == days and sorted(p["days"]) == days and p["start_date"] == days[0]
          and p["end_date"] == days[-1] and p["delivery_timezone"] == ZONE, "Incomplete prepared delivery dates")
    check(canonical_sha(p) == preflight["input_fingerprint"], "Prepared provenance fingerprint mismatch")
    check(_configuration_fingerprint(study) == preflight["config_fingerprint"], "Prepared configuration fingerprint mismatch")
    cache = folder / "prepared.pkl"
    check(cache.stat().st_size == preflight["cache_bytes"] and file_sha256(cache) == preflight["prepared_sha256"],
          "Prepared asset cache checksum mismatch")
    for key in ("plant", "battery", "state", "pv", "source", "forecast", "degradation", "transaction_fees"):
        check(study[key] == p["asset_input_settings"][key], f"{farm}: prepared {key} settings mismatch")
    hardware = study["farms"][str(farm)]
    capacity, power = hardware["battery"]["capacity_mwh"], hardware["battery"]["max_power_mw"]
    check(study["battery"]["capacity_mwh"] == capacity == p["plant"]["battery"]["capacity_mwh"]
          and study["battery"]["max_power_mw"] == power == p["plant"]["battery"]["max_power_mw"],
          "Resolved battery does not match the farm hardware registry")
    check(study["plant"]["farm_id"] == farm and
          all(study["plant"][key] == p["plant"][key] for key in ("poi_import_mw", "poi_export_mw")),
          "Farm POI differs from prepared plant")
    check(study["gme_oracle_experiment"]["zone"] == p["settlement"]["zone"] == "NORD"
          and p["settlement"]["provider"] == "terna" and p["settlement"]["native_interval_minutes"] == 15,
          "Expected NORD quarter-hour settlement")
    params = study["battery"]
    check(params["daily_cycle_limit_scope"] == "auction_only" and params["daily_cycle_timezone"] == ZONE,
          "Unsupported auction cycle budget scope or clock")
    market = preflight["xbid_market"]
    check(market["first_delivery_day"] == days[0] and market["last_delivery_day"] == days[-1]
          and market["source_days"] == len(days), "Incomplete XBID archive coverage")
    model = study["pv"]["forecast_replacement"]["models_by_farm"][str(farm)]
    artifact = p["forecast_model_artifacts"]
    check(model["name"] == preflight["model"] == artifact["model"] and artifact["status"] == "pinned",
          "Wrong reviewed PV model")
    model_path = Path(study["_project_root"]) / model["artifact_path"]
    check(model_path.resolve() == Path(artifact["artifact"]).resolve(), "PV model artifact path differs")
    for filename, digest in artifact["checksums"].items():
        check(file_sha256(model_path.parent / filename) == digest, "PV model file checksum mismatch")
    check(artifact["checksums"], "Missing PV model checksums")
    cutoff_weather = {}
    for entry in p["weather_forecasts"]:
        cutoff = pd.Timestamp(entry["cutoff_utc"])
        evidence = entry["provenance"]
        check(evidence["reviewed_hpo_model"] == model["name"] and pd.Timestamp(entry["available_at_utc"]) <= cutoff
              and cutoff not in cutoff_weather, "Ambiguous or unavailable cutoff weather")
        cutoff_weather[cutoff] = (pd.Timestamp(entry["forecast_vintage_utc"]), pd.Timestamp(entry["available_at_utc"]),
                                  evidence["model_issue_context_weather_sha256"])
    check(len(cutoff_weather) == preflight["forecast_cutoffs"], "Prepared forecast count mismatch")
    sources, cancellations, gates, pv_hashes = Counter(), [], {}, {}
    for day, entry in p["days"].items():
        local_start = pd.Timestamp(day, tz=ZONE)
        quarters = int((local_start + pd.DateOffset(days=1) - local_start) / pd.Timedelta(minutes=15))
        pv = entry["pv_provenance"]
        counts = pv["curated_realized_pv"]["source_counts"]
        check(pv["initial_forecast_model"] == model["name"] and not pv["realized_power_missing_fallback_intervals"]
              and sum(counts.values()) == quarters, f"Unreconciled curated PV on {day}")
        sources.update(counts)
        cancelled = [row["auction"] for row in entry["skipped_auctions"]]
        check(all(row["reason"] == "documented_cancelled_auction" for row in entry["skipped_auctions"]),
              "Missing auction without documented cancellation")
        cancellations.extend(dict(day=day, **row) for row in entry["skipped_auctions"])
        active = entry["price_provenance"]
        check(set(active) == set(GATES) - set(cancelled), "Prepared market calendar incomplete")
        gates[day] = {}
        for gate, quotes in active.items():
            resolution = 60 if gate == "DA" and day < "2025-10-01" else 15
            n = 48 if gate == "IDA3" else quarters
            check(quotes["native_interval_minutes"] == resolution and quotes["eligible_products"] * resolution == n * 15,
                  f"Native {gate} coverage does not match the local calendar on {day}")
            gates[day][gate] = n
        pv_hashes[day] = entry["realized_pv_sha256"]
    check(dict(sources) == preflight["pv_source_counts"] and cancellations == preflight["cancellations"],
          "Curated source counts or cancellations differ from preflight")
    return dict(pv_hashes=pv_hashes, settlement_hash=p["settlement_values_sha256"], gates=gates,
                cutoff_weather=cutoff_weather, forecast_provider=p["energy_price_forecasts"],
                hardware=dict(capacity_mwh=capacity, max_power_mw=power, poi_export_mw=study["plant"]["poi_export_mw"],
                              poi_import_mw=study["plant"]["poi_import_mw"], battery_assumption=params.get("assumption_status"),
                              cycle_limit_efc=params["daily_cycle_limit_efc"]),
                model=artifact, sources=dict(sources), cancellations=cancellations)


def audit_farm(folder, farm, days, cases):
    study, preflight, manifest = (load(folder / filename) for filename in
                                  ("json/study_config.json", "preflight.json", "manifest.json"))
    check(manifest["farm"] == farm and manifest["days"] == days and set(manifest["cases"]) == set(cases)
          and set(manifest["completed"]) == set(cases), "Incomplete farm trajectories")
    for key in ("input_fingerprint", "prepared_sha256", "xbid_fingerprint"):
        check(manifest["identity"][key] == preflight[key], "Farm identity differs from preflight: " + key)
    check({p.stem for p in (folder / "arm_configs").glob("*.json")} == set(cases), "Missing or extra arm configuration")
    window = study["continuous_optimization"]
    check(window["start_date"] == days[0] and window["end_date"] == days[-1], "Farm dates differ from batch")
    seeds = study["xbid"]["seeds"]
    expected_cases = {*CONTROLS, *(f"{prefix}_xbid_{seed}" for prefix in ("da", "all_auctions") for seed in seeds)}
    check(set(cases) == expected_cases and len(seeds) == len(set(seeds)) == 3, "Incomplete matched seed sets")
    pinned = verify_inputs(folder, farm, days, study, preflight)
    audits, daily, curves = {}, [], {}
    reference = None
    for arm in cases:
        where = folder / "runs" / arm
        c = load(folder / "arm_configs" / (arm + ".json"))
        baseline = matched_control(arm)
        gates = GATES if baseline == "all_auctions" else ["DA"]
        target = deepcopy(study)
        target["gme_oracle_experiment"]["participating_auctions"] = gates
        target["xbid"].update(enabled=arm not in CONTROLS, seed=None if arm in CONTROLS else int(arm.rsplit("_", 1)[1]))
        check(_configuration_fingerprint(target) == _configuration_fingerprint(c), "Unmatched arm settings for " + arm)
        trajectory = load(where / "json/manifest.json")
        check(trajectory["days"] == days and trajectory["config_fingerprint"] == _configuration_fingerprint(c)
              and trajectory["input_fingerprint"] == preflight["input_fingerprint"], "Arm provenance mismatch: " + arm)
        frame, audit, actual = audit_arm(folder, arm, forecast_provider=pinned["forecast_provider"])
        expected = {day: {g: n for g, n in active.items() if g in gates} for day, active in pinned["gates"].items()}
        check(audit.pop("auction_products_by_day") == expected, "Binding auction product calendar differs from preflight")
        if reference is None:
            reference = actual
            for day, product in actual.groupby(utc(actual.index).tz_convert(ZONE).strftime("%Y-%m-%d")):
                check(canonical_sha(product.pv_ac_mw.tolist()) == pinned["pv_hashes"][day], "Realized PV source hash mismatch")
            check(canonical_sha(actual.imbalance_price_eur_mwh.tolist()) == pinned["settlement_hash"], "Settlement hash mismatch")
        else:
            check(actual.equals(reference), "Arms used different realized PV, settlement or product grid")
        chrono = audit["chronos"]
        curves[arm] = (chrono["database_sha256"], chrono["da_requests_by_delivery_day"], chrono["requests_sha256"])
        if arm not in CONTROLS:
            cols = ["cutoff_utc","has_plan","pv_forecast_vintage_utc","pv_forecast_available_at_utc",
                    "model_issue_context_weather_sha256"]
            ds = pd.read_csv(where / "csv/xbid_decisions.csv", usecols=cols).query("has_plan == True")
            for row in ds.itertuples(index=False):
                check(pinned["cutoff_weather"].get(pd.Timestamp(row.cutoff_utc)) ==
                      (pd.Timestamp(row.pv_forecast_vintage_utc), pd.Timestamp(row.pv_forecast_available_at_utc),
                       row.model_issue_context_weather_sha256), "Advisory forecast differs from pinned cutoff context")
            audit["matched_weather_contexts"] = len(ds)
        daily.append(frame)
        audits[arm] = audit
    for arm in cases:
        check(curves[arm][:2] == curves["da_only"][:2] and curves[arm] == curves[matched_control(arm)],
              "Matched comparison used different Chronos inputs")
    frame = pd.concat(daily, ignore_index=True)
    frame.insert(0, "farm", farm)
    settings = study["realtime_mpc"]
    check(settings["first_interval_priority"] in ("weighted", "none"), "Unsupported first-interval penalty mode")
    evidence = dict(status="passed", farm=farm, dates=[days[0],days[-1]], quarters=len(reference), days=len(days),
                    identity=manifest["identity"], asset=pinned["hardware"], pv_model=pinned["model"],
                    pv_sources=pinned["sources"], cancellations=pinned["cancellations"], arms=audits,
                    market_records_sha256=preflight["xbid_market"]["records_sha256"],
                    chronos_database_sha256=curves["da_only"][0], settlement_values_sha256=pinned["settlement_hash"],
                    adviser={k: settings[k] for k in ("first_interval_priority","first_interval_weight",
                            "planning_imbalance_penalty_eur_per_mwh","terminal_soc_target_percent")},
                    xbid={k: study["xbid"][k] for k in ("planning_horizon_policy","terminal_soc_policy","horizon_minutes")},
                    throughput_lifetime=study["degradation"]["throughput_lifetime"],
                    replacement_economics=study["degradation"]["replacement_economics"], seeds=seeds)
    return frame, evidence


def period_metrics(daily, kind):
    """Sum measured intervals and recompute ratios from totals. Coverage dates remain explicit."""
    label = {"month": daily.delivery_day.str[:7], "year": daily.delivery_day.str[:4],
             "window": pd.Series("study", index=daily.index)}[kind]
    keys = ["farm", "arm", "period"]
    groups = daily.assign(period=label).groupby(keys, sort=True)
    numeric = daily.select_dtypes("number").columns.difference(["farm", "closing_soc_pct"])
    totals = groups[numeric].sum()
    totals["first_day"] = groups.delivery_day.min()
    totals["last_day"] = groups.delivery_day.max()
    totals["days_observed"] = groups.delivery_day.nunique()
    totals["terminal_soc_pct"] = groups.closing_soc_pct.last()
    totals["max_daily_internal_efc"] = groups.actual_internal_efc.max()
    totals["max_daily_ac_efc"] = groups.actual_efc.max()
    pv = totals.pv_mwh.where(totals.pv_mwh.gt(0))
    totals["abs_imbalance_pct_pv"] = 100 * totals.abs_imbalance_mwh / pv
    totals["curtailment_pct_pv"] = 100 * totals.curtailment_mwh / pv
    totals["fill_pct"] = 100 * totals.filled_mwh / totals.requested_mwh.where(totals.requested_mwh.gt(0))
    totals = totals.reset_index()
    totals["matched_control"] = totals.arm.map(matched_control)
    totals["seed"] = totals.arm.str.extract(r"_xbid_(\d+)$", expand=False).astype("Int64")
    baseline = totals.loc[totals.arm.isin(CONTROLS)].set_index(["farm","arm","period"])
    ref = baseline.reindex(pd.MultiIndex.from_frame(totals[["farm","matched_control","period"]]))
    check((ref.days_observed.to_numpy() == totals.days_observed.to_numpy())
          & (ref.first_day.to_numpy() == totals.first_day.to_numpy()) & (ref.last_day.to_numpy() == totals.last_day.to_numpy()),
          "Unmatched period or incomplete baseline")
    for field in DELTA_METRICS:
        totals["delta_" + field] = totals[field] - ref[field].to_numpy()
    return totals


def report(root):
    root = Path(root)
    batch = load(root / "manifest.json")
    farms, cases = batch["farms"], batch["cases"]
    days = pd.date_range(batch["start_date"], batch["end_date"], freq="D").strftime("%Y-%m-%d").tolist()
    check(days and days == batch["days"] and days[0] >= "2025-01-01", "Unsupported or incomplete delivery calendar")
    check(farms and len(set(farms)) == len(farms) and len(cases) == len(set(cases)), "Duplicate or missing batch cases")
    check(set(batch["completed"]) == {f"farm_{farm}/{case}" for farm in farms for case in cases},
          "Batch manifest has an incomplete trajectory inventory")
    rows, evidence = [], {}
    for farm in farms:
        folder = root / f"farm_{farm}"
        preflight = load(folder / "preflight.json")
        check(all(preflight[key] == batch["prepared_farms"][str(farm)][key]
                  for key in ("input_fingerprint", "prepared_sha256", "xbid_fingerprint"))
              and batch["identity"]["configurations"][str(farm)] == preflight["config_fingerprint"],
              "Farm preparation differs from batch identity")
        frame, result = audit_farm(folder, farm, days, cases)
        rows.append(frame)
        evidence[farm] = result
    first = evidence[farms[0]]
    config = load(root / f"farm_{farms[0]}" / "json/study_config.json")
    market = Path(config["_project_root"]) / config["gme_oracle_experiment"]["price_database"]
    prices = batch["identity"]["price_sources"]
    check(file_sha256(market) == load(market.with_suffix(".manifest.json"))["snapshot_sha256"]
          == prices["auction_settlement_sha256"] and prices["chronos_sha256"] == first["chronos_database_sha256"],
          "Batch market or Chronos catalog fingerprint mismatch")
    for result in evidence.values():
        for key in ("market_records_sha256","chronos_database_sha256","settlement_values_sha256","adviser","xbid","seeds"):
            check(result[key] == first[key], f"Across-farm experimental input differs: {key}")
        for arm in cases:
            check(result["arms"][arm]["chronos"]["requests_sha256"] == first["arms"][arm]["chronos"]["requests_sha256"],
                  "Across-farm gate-specific Chronos inputs differ")
    out = root / "report"
    out.mkdir(exist_ok=True)
    daily = pd.concat(rows, ignore_index=True).sort_values(["farm", "arm", "delivery_day"])
    daily.to_csv(out / "daily_metrics.csv", index=False)
    summaries = []
    for kind, filename in (("month","monthly"), ("year","annual"), ("window","study_period")):
        tab = period_metrics(daily, kind)
        tab.to_csv(out / (filename + "_metrics.csv"), index=False)
        seeds = tab.loc[tab.seed.notna()].groupby(["farm", "period", "matched_control"])
        columns = [*SEED_METRICS, *("delta_" + m for m in SEED_METRICS)]
        summary = seeds[columns].agg(["min", "median", "max"])
        summary.columns = ["_".join(parts) for parts in summary.columns]
        summary["period_kind"] = kind
        summaries.append(summary.reset_index())
    ranges = pd.concat(summaries)
    ranges.to_csv(out / "seed_ranges.csv", index=False)
    refs = {}
    for farm, result in evidence.items():
        path = root / f"farm_{farm}" / "report" / "audit.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        refs[farm] = dict(path=path.relative_to(root).as_posix(), sha256=file_sha256(path))
    record = dict(status="passed", farms=farms, cases=cases, start_date=days[0], end_date=days[-1],
                  days_observed=len(days), batch_identity=batch["identity"], run_revision=batch.get("git_revision"),
                  farm_audits=refs)
    (out / "audit.json").write_text(json.dumps(record, indent=2) + "\n")
    settings = first["adviser"]
    penalty = settings["planning_imbalance_penalty_eur_per_mwh"]
    priority = settings["first_interval_priority"]
    weight = settings["first_interval_weight"]
    first_rate = penalty * (weight if priority == "weighted" else 1.)
    horizon = {"legacy_remainder_of_day": "all-day physical planning", "trading_window": "a window-length physical plan"}
    market_names = {"da_only": "DA", "all_auctions": "DA + IDA1–3"}
    lines = ["# Matched intraday participation", "",
             f"{days[0]} through {days[-1]} covers {len(days)} Italian delivery days. "
             f"The adviser uses {horizon[first['xbid']['planning_horizon_policy']]} with a "
             f"{first['xbid']['horizon_minutes']}-minute trading window. Forecast absolute imbalance costs "
             f"€{first_rate:,.0f}/MWh in the first modeled quarter after the locked current quarter and "
             f"€{penalty:,.0f}/MWh in every later modeled quarter.", "",
             "| Farm | Matched auction control | Median XBID profit (€) | Change (€) | Median absolute imbalance (MWh) | Change (MWh) | Median curtailment (MWh) | Change (MWh) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in ranges.loc[ranges.period_kind.eq("window")].itertuples():
        lines.append(f"| {row.farm} | {market_names[row.matched_control]} | {row.net_profit_eur_median:,.2f} | "
                     f"{row.delta_net_profit_eur_median:+,.2f} | {row.abs_imbalance_mwh_median:,.2f} | "
                     f"{row.delta_abs_imbalance_mwh_median:+,.2f} | {row.curtailment_mwh_median:,.2f} | "
                     f"{row.delta_curtailment_mwh_median:+,.2f} |")
    lines.extend(["", "Each median uses the three execution seeds for that farm and auction control. "
                  "Calendar-year and monthly rows cover their recorded delivery dates, including DST. "
                  "Cash includes signed imbalance settlement and simulated fills, fees and AC-throughput wear. "
                  "Internal equivalent full cycles divide efficiency-adjusted cell throughput by twice the farm’s nominal battery energy.",
                  "", "PV includes reviewed reconstructions and nighttime zeros. PV models and pinned input revisions are retrospective. "
                  "The fill model samples previous opposite-side accepted award legs. Live depth, queue position and price impact are unobserved. "
                  "The farm audit records the hardware assumptions, PV sources, cancellations, solver outcomes and verified decision weather.",
                  "", "[Monthly metrics](monthly_metrics.csv) · [Calendar-year metrics](annual_metrics.csv) · "
                  "[Full study period](study_period_metrics.csv) · [Daily metrics](daily_metrics.csv) · "
                  "[Seed ranges](seed_ranges.csv) · [Farm audit inventory](audit.json)"])
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_root", type=Path)
    report(parser.parse_args().batch_root)
