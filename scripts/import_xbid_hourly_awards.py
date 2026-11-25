"""Build an hourly NORD award catalog from the local GME public-offer ZIPs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd

from bess_pv_trading.simulation.xbid_market import ROME


HOURLY_PRODUCT = re.compile(rb"<PRODOTTO>([0-9]{8})-H([0-9]{2})-NORD</PRODOTTO>")
ROW_START, ROW_END = b"<OfferteOperatori>", b"</OfferteOperatori>"
FIELD = re.compile(rb"<([A-Z_]+)>([^<]+)</\1>")


def hour_start(day, ordinal):
    """Convert the exchange's local-day ordinal to UTC, including DST folds."""
    start = datetime.combine(day, time(), ROME).astimezone(timezone.utc)
    end = datetime.combine(day + timedelta(days=1), time(), ROME).astimezone(timezone.utc)
    if not 1 <= ordinal <= (end - start).total_seconds() / 3600:
        raise ValueError(f"Invalid GME ordinal H{ordinal:02d} on {day}")
    return start + timedelta(hours=ordinal - 1)


def read_hourly_awards(path, day):
    """Read accepted hourly legs, retaining each archive occurrence and its source."""
    rows = []
    encoded_day = day.strftime("%Y%m%d").encode()
    with ZipFile(path) as archive:
        (member,) = (name for name in archive.namelist() if name.lower().endswith(".xml"))
        with archive.open(member) as stream:
            carry = b""
            while chunk := stream.read(4 * 1024 * 1024):
                payload = carry + chunk
                boundary = payload.rfind(ROW_END) + len(ROW_END)
                if boundary < len(ROW_END):
                    raise ValueError(f"Missing row boundary in {path}")
                for match in HOURLY_PRODUCT.finditer(payload, 0, boundary):
                    start = payload.rfind(ROW_START, 0, match.start())
                    end = payload.index(ROW_END, match.end(), boundary)
                    record = payload[start:end]
                    if b"<STATUS_CD>ACC</STATUS_CD>" not in record or b"<MARKET_CD>MI-XBID</MARKET_CD>" not in record:
                        continue
                    if start < 0 or match[1] != encoded_day:
                        raise ValueError(f"Invalid hourly row in {path}")
                    fields = dict(FIELD.findall(record))
                    timestamp = datetime.fromisoformat(fields[b"TIMESTAMP"].decode())
                    price, mw = float(fields[b"AWARDED_PRICE_NO"]), float(fields[b"AWARDED_QUANTITY_NO"])
                    if (timestamp.tzinfo is None or not np.isfinite([price, mw]).all() or mw < .1
                            or abs(mw * 10 - round(mw * 10)) > 1e-7):
                        raise ValueError(f"Invalid hourly award price, MW or timestamp in {path}")
                    side = {b"OFF": "sell", b"BID": "buy"}[fields[b"PURPOSE_CD"]]
                    rows.append((day, hour_start(day, int(match[2])), fields[b"PRODOTTO"].decode(),
                                 "MI-XBID", timestamp.astimezone(timezone.utc), side, price, mw,
                                 fields[b"TRANSACTION_REFERENCE_NO"].decode(), path.name))
                carry = payload[boundary:]
            if ROW_START in carry:
                raise ValueError(f"Truncated hourly archive {path}")
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return rows, ("electricity", day, path.name, digest.hexdigest(), len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.start > args.end or args.start.year < 2025 or args.workers < 1 or args.output.exists():
        parser.error("Provide an ordered MW-era range, positive workers and a new output database")
    days = [args.start + timedelta(days=j) for j in range((args.end - args.start).days + 1)]
    paths = [args.archives / day.strftime("%Y%m%dXBID_OffertePubbliche.zip") for day in days]
    if missing := [path.name for path in paths if not path.is_file()]:
        parser.error(f"Missing source archives: {', '.join(missing)}")

    # Write each verified day to a staging database and publish only the complete catalog.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staging = Path(temporary) / "hourly.duckdb"
        with duckdb.connect(str(staging)) as db, ThreadPoolExecutor(max_workers=args.workers) as pool:
            db.execute("""CREATE TABLE xbid_accepted_offers (
                delivery_day DATE, product_start_utc TIMESTAMPTZ, product_code VARCHAR, market VARCHAR,
                event_time_utc TIMESTAMPTZ, side VARCHAR, price_eur_per_mwh DOUBLE, quantity DOUBLE,
                offer_id VARCHAR, source_id VARCHAR)""")
            db.execute("""CREATE TABLE source_file_days (kind VARCHAR, file_day DATE, source_id VARCHAR,
                sha256 VARCHAR, hourly_award_count BIGINT)""")
            for rows, source in pool.map(read_hourly_awards, paths, days):
                if rows:
                    frame = pd.DataFrame(rows)
                    db.register("hourly_day", frame)
                    db.execute("INSERT INTO xbid_accepted_offers SELECT * FROM hourly_day")
                    db.unregister("hourly_day")
                db.execute("INSERT INTO source_file_days VALUES (?, ?, ?, ?, ?)", source)
                print(f"{source[1]}: {source[-1]:,} hourly award legs", flush=True)
        args.output.hardlink_to(staging)


if __name__ == "__main__":
    main()
