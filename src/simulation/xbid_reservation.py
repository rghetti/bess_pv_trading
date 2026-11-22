"""Opportunity-cost reservation prices for commercial corrections of a PV/battery position."""

from collections import defaultdict

import numpy as np
import pandas as pd

from .xbid_market import LOT_MWH


class ReservationForecasts:
    """Index single-product forecasts by the time each own-gate Chronos curve was issued."""

    def __init__(self, provider, daily):
        if provider.provenance.get("kind") != "chronos2_gate_database":
            raise ValueError("Reservation pricing requires the pinned Chronos-2 quantiles")
        columns = [provider.levels.index(q) for q in (0.2, 0.5, 0.8)]
        self.issues = defaultdict(list)
        gates = {day: {g.auction for g in info["schedule"]} for day, info in daily.items()}
        for (day, auction, issue), curve in provider.curves.items():
            if auction != curve.gate or auction not in gates.get(day.isoformat(), set()):
                continue
            # Match the monotone rearrangement used for the auction steps.
            quantile_rows = np.sort(curve.quantiles, axis=1)[:, columns]
            for start, quantiles in zip(curve.starts, quantile_rows):
                self.issues[pd.Timestamp(start)].append((issue, auction, tuple(quantiles)))
        for issues in self.issues.values():
            issues.sort(key=lambda record: record[0])

    def at(self, cutoff, starts):
        selected = []
        for start in starts:
            rows = self.issues.get(start, ())
            record = next((row for row in reversed(rows) if row[0] <= cutoff), None)
            if record is None:
                raise ValueError(f"No issued Chronos own-gate quantiles for {start} by {cutoff}")
            selected.append(record)
        return selected


def correction_plan(inputs, t, energy, quotes, limit_bounds, pool, fee_settings, fee_state):
    """Choose the best quoted prefix or wait, comparing the remaining physical tracking paths.

    The sign and maximum request follow the revised commercial PV residual. Quantiles
    of the most recent eligible auction forecast proxy future replacement prices:
    remaining shortfalls cost q80, surpluses earn q20, closing inventory is marked
    at the last quarter's median after discharge efficiency. The replay books actual
    imbalance settlement and the exact transaction fee separately.
    """
    from ..optimization.xbid_intrinsic import tracker_step

    positions = inputs.planning_position_mwh
    start = inputs.grid.starts[t]
    pv_energy = inputs.pv_ac_mw[0, t] * inputs.grid.delta_hours[t]
    desired = float(pv_energy - positions[t])
    limited = float(np.clip(desired, *limit_bounds))
    sign = 1 if limited > 0 else -1
    max_lots = int(np.floor(abs(limited) / LOT_MWH + 1e-9))
    side = "sell" if sign > 0 else "buy"
    curve = pool.price_ladder(inputs.information_cutoff, start, side, max_lots=max_lots) if max_lots else ()
    n = sum(lots for _, lots in curve)
    if not n:
        return desired, limited, 0, 0, None, None, 0.0
    volumes = LOT_MWH * np.arange(n + 1)
    signed = sign * volumes
    cash = np.zeros(n + 1)
    prices = np.repeat([price for price, _ in curve], [lots for _, lots in curve])
    cash[1:] = sign * LOT_MWH * np.cumsum(prices)

    month = fee_settings.month(inputs.information_cutoff)
    prior = fee_settings.starting_volume(fee_state, month)
    fees = np.array([fee_settings.increment(month, prior, volume) for volume in volumes])
    future = np.zeros(n + 1)
    state = energy
    for i in range(t, len(positions)):
        target = positions[i] + signed if i == t else positions[i]
        state, grid, throughput = tracker_step(inputs, i, state, target)
        residual = grid - target
        future += (quotes[i, 0] * np.maximum(residual, 0) + quotes[i, 2] * np.minimum(residual, 0)
                   - inputs.import_fee_eur_per_mwh * np.maximum(-grid, 0)
                   - inputs.degradation.cost_eur_per_mwh_throughput * throughput)
    future += state * inputs.plant.battery.eta_discharge * quotes[-1, 1]
    gain = cash + future - future[0] - fees
    # Idle, and then smaller orders, have priority on equal economic outcomes.
    chosen = int(np.flatnonzero(gain >= gain.max() - 1e-9)[0])
    if not chosen:
        return desired, limited, 0, n, None, None, 0.0
    avg_limit = (future[0] - future[chosen] + fees[chosen]) / signed[chosen]
    return desired, limited, sign * chosen, n, float(avg_limit), float(prices[chosen - 1]), float(gain[chosen])
