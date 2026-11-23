"""Combine audited Farm 910 quarterly campaigns into a 365-day cash and energy comparison."""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

QUARTERS = (
    ("q4_2025", date(2025, 10, 1), date(2025, 12, 31)),
    ("q1_2026", date(2026, 1, 1), date(2026, 3, 31)),
    ("q2_2026", date(2026, 4, 1), date(2026, 6, 30)),
    ("q3_2026", date(2026, 7, 1), date(2026, 9, 30)),
)
POLICIES = {"k25": None, "profit_dp": 0., "imbalance_dp_100": 100., "imbalance_dp_500": 500.}
DAILY_METRICS = {
    "net_profit_eur": "net_eur", "absolute_imbalance_mwh": "imbalance_mwh",
    "curtailment_mwh": "curtailed_mwh", "pv_realized_energy_mwh": "pv_mwh",
}
SUMMED_METRICS = (*DAILY_METRICS.values(), "XBID_gross_mwh", "xbid_fees_eur", "imbalance_eur", "wear_eur")


def expected_days(first, last):
    return [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]


def study_root(root, quarter):
    return root / f"farm910_imbalance_dp_{quarter}_15min"


def wait_for_audits(directories):
    pending = set(directories)
    while pending:
        for directory in sorted(pending):
            file = directory / "study.json"
            status = json.loads(file.read_text())["status"] if file.exists() else ""
            if status == "complete":
                print(f"Audited and ready: {directory.name}", flush=True)
                pending.remove(directory)
                continue
            session = subprocess.run(["tmux", "list-panes", "-t", f"={directory.name}", "-F", "#{pane_dead}"],
                                     capture_output=True, text=True, check=False)
            if session.returncode != 0 or "0" not in session.stdout.splitlines():
                # Check once more in case the launcher just finished and exited.
                if file.exists() and json.loads(file.read_text())["status"] == "complete":
                    pending.remove(directory)
                    continue
                raise ValueError(f"{directory.name} has no live launcher and has not published a complete audit")
        if pending:
            time.sleep(30)


def audited_quarter(directory, quarter, days):
    manifest = json.loads((directory / "study.json").read_text())
    if (manifest["status"] != "complete" or manifest["days"] != days or manifest["farm"] != 910
            or manifest["commercial_horizon_minutes"] != 120 or manifest["liquidity_lookback_minutes"] != 15
            or manifest["weights"] != POLICIES):
        raise ValueError(f"Incomplete or unmatched scope in {directory}")
    totals = pd.read_csv(directory / "audited_totals.csv").set_index("policy", verify_integrity=True)
    if set(totals.index) != set(POLICIES):
        raise ValueError(f"Missing or extra policies in {directory}")
    quarter_rows, daily_rows = [], []
    for policy, total in totals.iterrows():
        arm = directory / "farm_910" / "runs" / policy
        audit = json.loads((arm / "audit.json").read_text())
        config = json.loads((arm / "json/study_config.json").read_text())
        daily = pd.read_csv(arm / "csv/daily_kpis.csv")
        if audit["status"] != "complete" or audit["days"] != len(days) or daily.delivery_day.tolist() != days:
            raise ValueError(f"Audited dates disagree in {arm}")
        for key, column in DAILY_METRICS.items():
            if not np.isclose(daily[key].sum(), total[column], rtol=0, atol=1e-5):
                raise ValueError(f"Daily and audited {column} disagree in {arm}")
        if not np.isclose(audit["net_profit_eur"], total.net_eur, rtol=0, atol=1e-5):
            raise ValueError(f"Audit and summary cash disagree in {arm}")
        quarter_rows.append({"quarter": quarter, "policy": policy, "first_day": days[0], "last_day": days[-1],
                             "days": len(days), "opening_energy_mwh": daily.initial_energy_mwh.iloc[0],
                             "closing_energy_mwh": daily.final_energy_mwh.iloc[-1],
                             "pv_installed_mw_ac": config["farms"]["910"]["ac_capacity_kw"] / 1000,
                             "battery_power_mw": config["battery"]["max_power_mw"],
                             **{name: total[name] for name in SUMMED_METRICS}})
        daily_rows.append(daily[["delivery_day", *DAILY_METRICS]].assign(policy=policy, quarter=quarter))
    return quarter_rows, daily_rows


def combine(root, output, wait, xbid_surcharge=None):
    if xbid_surcharge is not None and (not np.isfinite(xbid_surcharge) or xbid_surcharge < 0):
        raise ValueError("XBID surcharge must be finite and nonnegative")
    directories = [study_root(root, quarter) for quarter, _, _ in QUARTERS]
    if wait:
        wait_for_audits(directories)
    quarterly, daily = [], []
    for directory, (quarter, first, last) in zip(directories, QUARTERS):
        quarter_rows, daily_rows = audited_quarter(directory, quarter, expected_days(first, last))
        quarterly.extend(quarter_rows)
        daily.extend(daily_rows)
    quarter_frame = pd.DataFrame(quarterly)
    daily_frame = pd.concat(daily, ignore_index=True)
    quarter_frame["inventory_reset_from_prior_close_mwh"] = (
        quarter_frame.opening_energy_mwh - quarter_frame.groupby("policy").closing_energy_mwh.shift())
    days = expected_days(QUARTERS[0][1], QUARTERS[-1][2])
    for policy, rows in daily_frame.groupby("policy"):
        if rows.delivery_day.tolist() != days:
            raise ValueError(f"Year has a missing or duplicate day for {policy}")
    assets = quarter_frame[["pv_installed_mw_ac", "battery_power_mw"]].drop_duplicates()
    if len(assets) != 1:
        raise ValueError("Asset ratings differ between quarterly trajectories")
    annual = quarter_frame.groupby("policy")[["days", *SUMMED_METRICS]].sum()
    annual["imbalance_pct_pv"] = 100 * annual.imbalance_mwh / annual.pv_mwh
    annual["curtailment_pct_pv"] = 100 * annual.curtailed_mwh / annual.pv_mwh
    annual["net_eur_per_mw_ac_pv_year"] = annual.net_eur / assets.pv_installed_mw_ac.iloc[0]
    annual["net_delta_vs_k25_eur"] = annual.net_eur - annual.loc["k25", "net_eur"]
    annual["delta_vs_k25_eur_per_mw_battery_year"] = annual.net_delta_vs_k25_eur / assets.battery_power_mw.iloc[0]
    output.mkdir(parents=True, exist_ok=True)
    if xbid_surcharge is not None:
        # Audited gross volume already counts each executed buy and sell leg.
        # Net cash already includes GME charges, so deduct only the surcharge.
        for frame in (quarter_frame, annual):
            frame["xbid_surcharge_eur_per_mwh"] = xbid_surcharge
            frame["xbid_surcharge_eur"] = frame.XBID_gross_mwh * xbid_surcharge
            frame["net_eur_after_xbid_surcharge"] = frame.net_eur - frame.xbid_surcharge_eur
        annual["net_after_surcharge_eur_per_mw_ac_pv_year"] = (
            annual.net_eur_after_xbid_surcharge / assets.pv_installed_mw_ac.iloc[0])
        annual["net_delta_after_surcharge_vs_k25_eur"] = (
            annual.net_eur_after_xbid_surcharge - annual.loc["k25", "net_eur_after_xbid_surcharge"])
        annual["delta_after_surcharge_eur_per_mw_battery_year"] = (
            annual.net_delta_after_surcharge_vs_k25_eur / assets.battery_power_mw.iloc[0])
        quarter_frame.to_csv(output / "audited_quarterly_xbid_fee.csv", index=False)
        annual.to_csv(output / "audited_year_xbid_fee.csv")
        print(f"Applied a {xbid_surcharge:g} EUR/MWh XBID surcharge to every audited fill in {output}", flush=True)
        return
    quarter_frame.to_csv(output / "audited_quarterly.csv", index=False)
    daily_frame.to_csv(output / "audited_daily.csv", index=False)
    annual.to_csv(output / "audited_year.csv")
    print(f"Combined four independent quarters covering {len(days)} days in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--xbid-surcharge-eur-per-mwh", type=float,
                        help="Deduct this additional charge per executed MWh and write fee-adjusted totals")
    args = parser.parse_args()
    combine(args.input_root, args.output, args.wait, args.xbid_surcharge_eur_per_mwh)


if __name__ == "__main__":
    main()
