"""Paper-inspired XBID phase and order rules for a farm portfolio replay."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd

from xbid_prints import _sessions
from bess_pv_trading.optimization.xbid_intrinsic import tracker_step
from bess_pv_trading.simulation.xbid_market import LOT_MWH, quantize_mwh


@dataclass(frozen=True)
class TradingCycle:
    opens: pd.Timestamp
    settlement_starts: pd.Timestamp
    closes: pd.Timestamp

    def phase(self, cutoff):
        if self.opens <= cutoff < self.settlement_starts:
            return "speculation"
        if self.settlement_starts <= cutoff < self.closes:
            return "settlement"
        return "closed"


def trading_cycle(product, issue, *, entry_lead_minutes=30, settlement_minutes=15):
    """Anchor both periods to the final scheduled NORD session, without crossing auction pauses."""
    product, issue = pd.Timestamp(product), pd.Timestamp(issue)
    if product.tzinfo is None or issue.tzinfo is None:
        raise ValueError("Product and forecast issue require explicit time zones")
    if not 0 < settlement_minutes < entry_lead_minutes:
        raise ValueError("The close-out window must be shorter than the entry lead")
    phases = [(opens, closes) for _, opens, closes in _sessions(product.tz_convert("UTC")) if opens < closes]
    if not phases:
        raise ValueError("No quarter-hour XBID session for this product")
    session_open, close = phases[-1]
    opens = min(close, max(session_open, issue, close - pd.Timedelta(minutes=entry_lead_minutes)))
    return TradingCycle(opens, max(opens, close - pd.Timedelta(minutes=settlement_minutes)), close)


def farm_backing(inputs, portfolio, quarter, open_position, *, auction_downside=None, auction_upside=None):
    """Largest share of an existing overlay position deliverable by the current forecast tracker.

    The portfolio includes all binding positions and the other candidate exposures.
    Pending award corners are optional paired downside and upside stress paths.
    They protect against those paths only. Forecast error risk remains.
    """
    positions = np.asarray(portfolio, dtype=float)
    if positions.shape != (len(inputs.grid.starts),) or not np.isfinite(positions).all():
        raise ValueError("Pass the full finite portfolio on the physical planning grid")
    if not 0 <= quarter < len(positions) or not isfinite(open_position):
        raise ValueError("Invalid product index or incremental position")
    if (auction_downside is None) != (auction_upside is None):
        raise ValueError("Pass both auction award stress scenarios")
    paths = [positions]
    if auction_downside is not None:
        stresses = [np.asarray(delta, dtype=float) for delta in (auction_downside, auction_upside)]
        if any(path.shape != positions.shape or not np.isfinite(path).all() for path in stresses):
            raise ValueError("Pending award paths must match the planning grid")
        paths.extend(positions + delta for delta in stresses)
    lots = int(round(abs(quantize_mwh(open_position)) / LOT_MWH))
    if not lots:
        return 0.

    def allowed(path):
        energy = inputs.state.energy_mwh
        for t in range(quarter):
            energy, _, _ = tracker_step(inputs, t, energy, path[t])
        baseline_energy = energy
        base_target = path[quarter] - open_position
        sizes = np.copysign(LOT_MWH * np.arange(lots + 1), open_position)
        valid = np.ones(lots + 1, dtype=bool)
        for t in range(quarter, len(path)):
            baseline_target = base_target if t == quarter else path[t]
            target = baseline_target + sizes if t == quarter else path[t]
            baseline_energy, baseline_grid, _ = tracker_step(inputs, t, baseline_energy, baseline_target)
            energy, grid, _ = tracker_step(inputs, t, energy, target)
            baseline_error = baseline_grid - baseline_target
            error = grid - target
            valid &= ((error >= min(0., baseline_error) - 1e-8)
                      & (error <= max(0., baseline_error) + 1e-8))
            if t == quarter:
                valid &= np.abs((grid - baseline_grid) - sizes) <= 1e-8
        return valid

    feasible = np.logical_and.reduce([allowed(path) for path in paths])
    return float(np.flatnonzero(feasible)[-1] * LOT_MWH) if feasible.any() else 0.


def desired_trade(phase, *, signed_offer_mwh, price, q10, q50, q90, open_position, lower_position,
                  upper_position, backed_mwh=0., cost_per_leg=0.60, width_factor=0.5,
                  median=False):
    """Return a signed order intention against visible size. Sales are positive."""
    values = (signed_offer_mwh, price, q10, q50, q90, open_position, lower_position,
              upper_position, backed_mwh, cost_per_leg, width_factor)
    if (not all(map(isfinite, values)) or not q10 <= q50 <= q90
            or not lower_position <= 0. <= upper_position or min(backed_mwh, cost_per_leg, width_factor) < 0.):
        raise ValueError("Invalid quantiles, position bounds or costs")
    if phase not in {"speculation", "settlement", "closed"}:
        raise ValueError("Unknown trading phase")
    if phase == "closed" or not signed_offer_mwh:
        return 0., "closed" if phase == "closed" else "no_depth"
    sell = signed_offer_mwh > 0
    lo, hi = (q50, q50) if median else (q10, q90)
    order_size = abs(signed_offer_mwh)
    closing = open_position < 0 if sell else open_position > 0
    direction = 1. if sell else -1.
    if phase == "settlement":
        if not closing:
            return 0., "settlement_close_only"
        width = q90 - q10
        distressed = price < lo - width_factor * width if sell else price > hi + width_factor * width
        volume = abs(open_position)
        if distressed:
            volume -= min(volume, backed_mwh)
        reason = "distressed_closeout" if distressed else "settlement_close"
        return quantize_mwh(direction * min(order_size, volume)), reason

    normal_exit = price >= hi if sell else price <= lo
    opening_edge = price >= hi + 2 * cost_per_leg if sell else price <= lo - 2 * cost_per_leg
    close = min(order_size, abs(open_position)) if normal_exit and closing else 0.
    signed_after_close = open_position + direction * close
    room = upper_position - signed_after_close if sell else signed_after_close - lower_position
    size = min(order_size, close + max(0., room)) if opening_edge else close
    reason = "quantile_edge" if opening_edge else "quantile_exit" if close else "wait"
    return quantize_mwh(direction * size), reason
