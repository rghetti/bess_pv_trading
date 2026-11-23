"""Evaluate one standalone rolling-intrinsic snapshot using a VWAP bucket MILP."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from xbid_prints import _sessions, print_database, register_prints


BUCKET = pd.Timedelta(minutes=15)
FEE_AND_HALF_SPREAD = 0.60


def optimize_bucket(vwap, commitments, energy, *, capacity, power, throughput_left, end_energy,
                    fee=FEE_AND_HALF_SPREAD, efficiency=np.sqrt(0.86)):
    """Optimize signed position changes and feasible standalone delivery against bucket prices."""
    if (not np.isfinite([energy, capacity, power, throughput_left, end_energy, fee, efficiency]).all()
            or not 0 <= energy <= capacity or not 0 <= end_energy <= capacity
            or power <= 0 or throughput_left < 0 or fee <= 0 or not 0 < efficiency <= 1):
        raise ValueError("Invalid plant state, fees or efficiency")
    price = np.asarray(vwap, dtype=float)
    committed = np.asarray(commitments, dtype=float)
    if price.ndim != 1 or not len(price) or committed.shape != price.shape or not np.isfinite(committed).all():
        raise ValueError("Use one contiguous delivery horizon with finite binding positions")
    size = len(price)
    per_quarter = power * 0.25
    listed = np.isfinite(price)
    price = np.where(listed, price, 0.)
    upper = np.r_[np.where(listed, np.maximum(per_quarter - committed, 0), 0),
                  np.where(listed, np.maximum(per_quarter + committed, 0), 0),
                  np.full(2 * size, per_quarter), np.full(size, capacity), np.ones(size)]
    sale, buy, charge, discharge, soc, mode = np.arange(6 * size).reshape(6, size)
    costs = np.zeros(6 * size)
    costs[sale], costs[buy] = -price + fee, price + fee
    lhs = lil_matrix((4 * size + 2, 6 * size))
    lower, maximum = np.full(lhs.shape[0], -np.inf), np.full(lhs.shape[0], np.inf)
    for j in range(size):
        balance, dynamics, charge_limit, discharge_limit = 4 * j + np.arange(4)
        lhs[balance, [sale[j], buy[j], charge[j], discharge[j]]] = [1., -1., 1., -1.]
        lower[balance] = maximum[balance] = -committed[j]
        lhs[dynamics, [soc[j], charge[j], discharge[j]]] = [1., -efficiency, 1. / efficiency]
        if j:
            lhs[dynamics, soc[j - 1]] = -1.
        lower[dynamics] = maximum[dynamics] = 0. if j else energy
        lhs[charge_limit, [charge[j], mode[j]]] = [1., -per_quarter]
        maximum[charge_limit] = 0.
        lhs[discharge_limit, [discharge[j], mode[j]]] = [1., per_quarter]
        maximum[discharge_limit] = per_quarter
    lhs[-2, charge], lhs[-2, discharge] = efficiency, 1. / efficiency
    maximum[-2] = throughput_left
    lhs[-1, soc[-1]] = 1.
    lower[-1] = maximum[-1] = end_energy
    integer = np.zeros(6 * size, dtype=int)
    integer[mode] = 1
    result = milp(costs, integrality=integer, bounds=Bounds(np.zeros(6 * size), upper),
                  constraints=LinearConstraint(lhs.tocsc(), lower, maximum), options={"mip_rel_gap": 1e-6})
    if not result.success:
        raise ValueError(f"VWAP RI bucket is infeasible or unsolved: {result.message}")
    return result.x[sale] - result.x[buy], result.x[soc], -result.fun


def bucket_inputs(database, cutoff, starts, same_bucket, minimum_prints):
    bucket_start = cutoff if same_bucket else cutoff - BUCKET
    bucket_end = bucket_start + BUCKET
    rows = []
    for product in starts:
        session = next(((o, c) for _, o, c in _sessions(product) if o <= cutoff < c), None)
        if session:
            rows.append((product, *session))
    grid = pd.DataFrame(rows, columns=["product", "opens", "closes"])
    if grid.empty:
        return pd.Series(dtype=float), pd.DataFrame()
    dates = starts.tz_convert("Europe/Rome").date
    with print_database(database) as conn:
        register_prints(conn, min(dates), max(dates))
        conn.register("grid", grid)
        prices = conn.execute("""
            SELECT g.product, sum(p.price * p.mwh) / sum(p.mwh) AS vwap
            FROM grid g JOIN prints p ON g.product = p.product
            WHERE p.event_time >= greatest(g.opens, ?) AND p.event_time < least(g.closes, ?)
            GROUP BY g.product HAVING count(*) >= ?
        """, [bucket_start, bucket_end, minimum_prints]).df()
        fills = conn.execute("""
            SELECT p.* FROM grid g JOIN prints p ON g.product = p.product
            WHERE p.event_time >= greatest(g.opens, ?) AND p.event_time < least(g.closes, ?)
            ORDER BY p.event_time, p.product, p.price
        """, [cutoff, cutoff + BUCKET]).df()
    prices["product"] = pd.to_datetime(prices["product"], utc=True)
    fills["product"] = pd.to_datetime(fills["product"], utc=True)
    return prices.set_index("product").vwap, fills


def settle_orders(orders, prints, participation, fee=FEE_AND_HALF_SPREAD):
    """Take at most one share of each later print, leaving any unfilled order outstanding."""
    if not 0 < participation <= 1:
        raise ValueError("Participation must lie in (0, 1]")
    remaining = orders.to_dict()
    executions = []
    for fill in prints.itertuples():
        desired = remaining.get(fill.product, 0.)
        if abs(desired) <= 1e-9:
            continue
        signed = float(np.copysign(min(abs(desired), fill.mwh * participation), desired))
        remaining[fill.product] -= signed
        executions.append(dict(product=fill.product, event_time=fill.event_time, price=fill.price,
                               signed_mwh=signed, fee_eur=fee * abs(signed),
                               net_trade_cash_eur=fill.price * signed - fee * abs(signed)))
    return pd.DataFrame(executions, columns=["product", "event_time", "price", "signed_mwh",
                                              "fee_eur", "net_trade_cash_eur"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--cutoff", required=True, type=pd.Timestamp)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--same-bucket", action="store_true", help="Research comparator that observes its execution bucket")
    parser.add_argument("--minimum-prints", type=int, default=10)
    parser.add_argument("--participation", type=float, default=1.)
    args = parser.parse_args()
    cutoff = args.cutoff
    if cutoff.tzinfo is None or cutoff != cutoff.floor("15min") or args.minimum_prints < 1:
        parser.error("Use an offset-aware quarter-hour cutoff and a positive minimum-prints threshold")
    cutoff = cutoff.tz_convert("UTC")
    midnight = cutoff.tz_convert("Europe/Rome").normalize() + pd.DateOffset(days=1)
    starts = pd.date_range(cutoff + BUCKET, midnight.tz_convert("UTC"), freq=BUCKET, inclusive="left")
    if starts.empty:
        parser.error("No remaining same-day delivery quarters")
    vwap, prints = bucket_inputs(args.database, cutoff, starts, args.same_bucket, args.minimum_prints)
    visible = vwap.reindex(starts)
    orders, soc, objective = optimize_bucket(visible, np.zeros(len(starts)), 0.,
                                             capacity=40., power=40., throughput_left=80., end_energy=0.)
    orders = pd.Series(orders, index=starts)
    fills = settle_orders(orders, prints, args.participation)
    args.output.mkdir(parents=True, exist_ok=True)
    actual = fills.groupby("product").signed_mwh.sum().reindex(starts, fill_value=0.)
    pd.DataFrame(dict(product=starts, vwap=visible.to_numpy(), order_mwh=orders.to_numpy(),
                      filled_mwh=actual.to_numpy(), planned_soc_mwh=soc)).to_csv(args.output / "orders.csv", index=False)
    fills.to_csv(args.output / "fills.csv", index=False)
    print(f"Decision value EUR {objective:.2f} | filled {fills.signed_mwh.abs().sum():.3f} MWh "
          f"| unfilled {(orders - actual).abs().sum():.3f} MWh | same_bucket={args.same_bucket}")


if __name__ == "__main__":
    main()
