"""Read NORD quarter-hour execution groups with historical mirror deduplication."""

from pathlib import Path
import sys

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bess_pv_trading.simulation.xbid_market import _sessions


def register_prints(connection, first, last):
    """Group by product, timestamp and price after canonicalizing archive overlap."""
    connection.execute("""
        CREATE TEMP TABLE prints AS
        WITH per_source AS (
            SELECT product_start_utc AS product, event_time_utc AS event_time, side,
                   price_eur_per_mwh AS price, quantity, offer_id, source_id, count(*) AS copies
            FROM xbid_accepted_offers
            WHERE delivery_day BETWEEN ? AND ? AND market = 'MI-XBID'
              AND regexp_full_match(product_code, '[0-9]{8}-H[0-9]+-QH[0-9]+-NORD')
            GROUP BY ALL
        ), source_legs AS (
            SELECT * FROM per_source
            QUALIFY row_number() OVER (
                PARTITION BY product, event_time, side, price, quantity, offer_id
                ORDER BY copies DESC, source_id
            ) = 1
        )
        SELECT product, event_time, price,
            0.25 * greatest(sum(quantity * copies) FILTER (WHERE side = 'buy'),
                            sum(quantity * copies) FILTER (WHERE side = 'sell')) AS mwh
        FROM source_legs GROUP BY ALL
        HAVING mwh > 0
    """, [first, last])


def print_database(path):
    return duckdb.connect(str(path.resolve(strict=True)), read_only=True, config={"threads": 2})
