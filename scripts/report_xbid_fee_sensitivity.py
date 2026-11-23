"""Apply extra per-leg XBID charges to audited fills without rerunning decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def accounting_row(study, farm, policy, daily, gross, booked, source, charges):
    result = {
        "study": study, "farm": farm, "policy": policy, "first_delivery_day": daily.delivery_day.min(),
        "last_delivery_day": daily.delivery_day.max(), "days": daily.delivery_day.nunique(),
        "net_profit_eur": daily.net_profit_eur.sum(), "gross_xbid_mwh": gross,
        "booked_xbid_fees_eur": booked, "audit_path": str(source),
    }
    for charge in charges:
        suffix = f"{charge:g}".replace(".", "p")
        incremental_cost = charge * gross
        result[f"additional_cost_at_{suffix}_eur_per_mwh"] = incremental_cost
        result[f"net_profit_after_{suffix}_eur_per_mwh"] = result["net_profit_eur"] - incremental_cost
    return result


def audit_rows(directory, charges):
    for path in sorted(directory.glob("farm_*/runs/*/audit.json")):
        arm = path.parent
        if not (arm / "json/xbid_market.json").is_file():
            continue
        audit = json.loads(path.read_text())
        if audit["status"] != "complete":
            continue
        daily = pd.read_csv(arm / "csv/daily_kpis.csv", usecols=["delivery_day", "net_profit_eur", "xbid_fee_eur"])
        fills = pd.read_csv(arm / "csv/xbid_fills.csv", usecols=["signed_mwh", "transaction_fee_eur"])
        if (len(daily) != audit["days"] or daily.delivery_day.nunique() != audit["days"]
                or not np.isclose(daily.net_profit_eur.sum(), audit["net_profit_eur"], rtol=0, atol=1e-5)
                or not np.isclose(fills.transaction_fee_eur.sum(), daily.xbid_fee_eur.sum(), rtol=0, atol=1e-5)):
            raise ValueError(f"Audit and fee sensitivity inputs differ: {arm}")
        yield accounting_row(directory.name, int(path.parents[2].name.removeprefix("farm_")), arm.name,
                             daily, fills.signed_mwh.abs().sum(), fills.transaction_fee_eur.sum(), path, charges)


def archive_rows(directory, charges):
    audit = directory / "report/audit.json"
    if json.loads(audit.read_text())["status"] != "passed":
        raise ValueError(f"Archive audit did not pass: {audit}")
    daily = pd.read_csv(directory / "report/daily_metrics.csv")
    for (farm, policy), rows in daily.groupby(["farm", "arm"]):
        if "_xbid_" in policy:
            yield accounting_row(directory.name, farm, policy, rows, rows.filled_mwh.sum(),
                                 rows.xbid_fees_eur.sum(), audit, charges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", action="append", type=Path, default=[])
    parser.add_argument("--archive", action="append", type=Path, default=[])
    parser.add_argument("--charge", nargs="+", type=float, default=[0.1, 0.6])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not np.isfinite(args.charge).all() or min(args.charge) < 0 or len(set(args.charge)) != len(args.charge):
        parser.error("Use distinct, finite nonnegative charges")
    rows = [row for directory in args.study for row in audit_rows(directory, args.charge)]
    rows.extend(row for directory in args.archive for row in archive_rows(directory, args.charge))
    if not rows:
        parser.error("No completed audited XBID cases in the specified sources")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    draft = args.output.with_suffix(".tmp")
    pd.DataFrame(rows).sort_values(["study", "farm", "policy"]).to_csv(
        draft, index=False, float_format="%.8f")
    draft.replace(args.output)
    print(f"Reported {len(rows)} audited XBID cases in {args.output}")


if __name__ == "__main__":
    main()
