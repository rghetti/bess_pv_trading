"""Describe historical XBID records visible at each decision before simulated consumption."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess_pv_trading.simulation.xbid_market import HOUR, LOT_MWH, ROME, XbidMarket, market_phase


def side_statistics(pool, cutoff, product, side):
    """Inspect the same candidate set as match() without sampling or retiring any leg."""
    indices, _ = pool._candidates(cutoff, product, side)
    lots = int(pool._lots[indices].sum())
    return len(indices), lots * LOT_MWH


def coverage(rows, keys):
    return rows.groupby(keys, as_index=False, sort=True).agg(
        product_windows=("open_product", "size"),
        open_products=("open_product", "sum"),
        same_day_open_products=("same_day_open", "sum"),
        next_day_open_products=("next_day_open", "sum"),
        open_products_with_sell_bid=("has_bid", "sum"),
        open_products_with_buy_offer=("has_offer", "sum"),
        open_products_with_both=("both_sides", "sum"),
        open_products_with_neither=("neither_side", "sum"),
        farm_sell_bid_legs=("farm_sell_bid_legs", "sum"),
        farm_buy_offer_legs=("farm_buy_offer_legs", "sum"),
        farm_sell_bid_mwh=("farm_sell_bid_mwh", "sum"),
        farm_buy_offer_mwh=("farm_buy_offer_mwh", "sum"),
    )


def report(run_dir, database=None):
    config = json.loads((run_dir / "json/study_config.json").read_text())
    receipt = json.loads((run_dir / "preflight.json").read_text())
    settings = config["xbid"]
    first, last = receipt["days"][0], receipt["days"][-1]
    horizon = int(settings["horizon_minutes"])
    if horizon <= 0 or horizon % 15:
        raise ValueError("XBID horizon must be a positive multiple of 15 minutes")
    source = Path(database) if database else Path(config["_project_root"]) / settings["database"]
    pool = XbidMarket.from_database(source, first, last, receipt["xbid_market"]["seed"])
    if pool.fingerprint != receipt["xbid_fingerprint"]:
        raise ValueError("The source records or execution proxy differ from the run preflight")
    start = pd.Timestamp(first, tz=ROME)
    end = pd.Timestamp(last, tz=ROME) + pd.DateOffset(days=1)
    clock = pd.date_range(start, end, freq="15min", inclusive="left").tz_convert("UTC")
    rows = []
    for at in clock:
        for lead in range(0, horizon + 1, 15):
            product = at + pd.Timedelta(minutes=lead)
            inside = product < end
            phase = market_phase(at, product)
            opened = bool(inside and phase is not None)
            same_day = at.tz_convert(ROME).date() == product.tz_convert(ROME).date()
            bids, bid_mwh = side_statistics(pool, at, product, "sell") if opened else (0, 0.)
            offers, offer_mwh = side_statistics(pool, at, product, "buy") if opened else (0, 0.)
            rows.append({
                "cutoff_utc": at, "cutoff_local": at.tz_convert(ROME),
                "delivery_start_utc": product, "delivery_start_local": product.tz_convert(ROME),
                "lead_minutes": lead, "within_study": inside, "open_product": opened,
                "market_phase": phase[0] if opened else "",
                "window_start_utc": max(at - HOUR, phase[1]) if opened else pd.NaT,
                "same_day_open": opened and same_day, "next_day_open": opened and not same_day,
                "has_bid": bool(bids), "has_offer": bool(offers), "both_sides": bool(bids and offers),
                "neither_side": opened and not bids and not offers,
                "farm_sell_bid_legs": bids, "farm_buy_offer_legs": offers,
                "farm_sell_bid_mwh": bid_mwh, "farm_buy_offer_mwh": offer_mwh,
            })
    windows = pd.DataFrame(rows)
    cutoffs = coverage(windows, ["cutoff_utc", "cutoff_local"])
    by_lead = coverage(windows, ["lead_minutes"])
    for key in ["open_products_with_sell_bid", "open_products_with_buy_offer", "open_products_with_both",
                "open_products_with_neither"]:
        by_lead[key + "_pct_of_open"] = 100 * by_lead[key] / by_lead.open_products.where(by_lead.open_products > 0)
    if (len(cutoffs) != len(clock) or cutoffs.open_products.sum() != by_lead.open_products.sum() or
            windows.loc[windows.lead_minutes == 0, "open_product"].any() or
            pool.checkpoint()["retired_indices"]):
        raise ValueError("Decision coverage, gate closure or pristine-pool verification failed")
    folder = run_dir / "availability"
    folder.mkdir(exist_ok=True)
    for name, frame in [("by_cutoff", cutoffs), ("by_lead", by_lead), ("by_cutoff_and_product", windows)]:
        frame.to_csv(folder / (name + ".csv"), index=False, float_format="%.6f")
    buy, sell = cutoffs.farm_buy_offer_legs.gt(0), cutoffs.farm_sell_bid_legs.gt(0)
    summary = {
        "first_delivery_day": first, "last_delivery_day": last, "records_sha256": pool.provenance["records_sha256"],
        "historical_legs": pool.provenance["distinct_legs"], "lookback_minutes": 60,
        "horizon_minutes": horizon, "quarter_hour_cutoffs": len(clock),
        "cutoffs_with_open_product": int(cutoffs.open_products.gt(0).sum()),
        "cutoffs_with_historical_bid_for_farm_sale": int(sell.sum()),
        "cutoffs_with_historical_offer_for_farm_buy": int(buy.sum()),
        "cutoffs_with_both_sides_across_any_products": int((buy & sell).sum()),
        "cutoffs_with_neither_side_across_any_products": int((~buy & ~sell).sum()),
        "open_product_windows": int(cutoffs.open_products.sum()),
        "open_product_windows_with_same_product_both_sides": int(cutoffs.open_products_with_both.sum()),
        "open_product_windows_with_neither_side": int(cutoffs.open_products_with_neither.sum()),
        "median_bid_legs_per_cutoff": float(cutoffs.farm_sell_bid_legs.median()),
        "median_offer_legs_per_cutoff": float(cutoffs.farm_buy_offer_legs.median()),
        "median_bid_mwh_per_cutoff": float(cutoffs.farm_sell_bid_mwh.median()),
        "median_offer_mwh_per_cutoff": float(cutoffs.farm_buy_offer_mwh.median()),
        "method": [
            "Uses the run's fingerprinted NORD PT15 award archive; each window starts with no simulated consumption.",
            "Open product means the scheduled GME phase is open, strictly before gate closure, and delivery is in the study.",
            "Lead zero explicitly measures the current quarter, which is closed. Future leads run through the two-hour endpoint.",
            "Counts cover same-product award legs at or after the later of phase opening and cutoff minus 60 minutes, strictly before cutoff.",
            "Farm sales use historical buy-side legs and farm buys use historical sell-side legs. Volume is awarded MW times 0.25 h.",
            "Opposite sides can be mirrored and adjacent cutoffs reuse overlapping lookbacks. Never sum these as independent market volume.",
            "Zero availability may mean no qualifying historical awards. Historical awards do not establish resting depth or market uptime.",
        ],
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs/xbid_participation/farm_910/july_2026")
    parser.add_argument("--database", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.run_dir, args.database), indent=2, allow_nan=False))
