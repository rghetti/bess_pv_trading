"""Shared price-taking fill convention and grouping for simple step bids."""
from math import isclose

import numpy as np

from .market_regime import configured_auction_product_groups


def da_step_fill(side: str, offer_price: float, clearing_price: float,
                 marginal_fill_fraction: float) -> float:
    """Apply the configured marginal allocation to one limit order."""
    if side == "sell":
        margin = clearing_price - offer_price
    elif side == "buy":
        margin = offer_price - clearing_price
    else:
        raise ValueError(f"Unsupported bid side: {side}")
    if isclose(margin, 0.0, rel_tol=0, abs_tol=1e-9):
        return marginal_fill_fraction
    return float(margin > 0)


def da_product_representatives(inputs, auction="DA") -> dict[int, int]:
    """Map each stepped interval to its native product's first grid interval."""
    mask = inputs.auction_eligibility[auction]
    settings = inputs.bid_step_settings
    representatives = {t: t for t, eligible in enumerate(mask) if eligible}
    prices = inputs.scenarios.auction_prices_eur_per_mwh[auction]
    for group in configured_auction_product_groups(inputs.grid, auction,
            inputs.native_interval_minutes_by_auction.get(auction), inputs.market_timezone):
        if not any(mask[t] for t in group):
            continue
        first = group[0]
        for t in group:
            if (not mask[t]
                    or not isclose(inputs.grid.delta_hours[t], inputs.grid.delta_hours[first], rel_tol=0, abs_tol=1e-9)
                    or settings.buy_prices_eur_per_mwh[t] != settings.buy_prices_eur_per_mwh[first]
                    or settings.sell_prices_eur_per_mwh[t] != settings.sell_prices_eur_per_mwh[first]
                    or not np.allclose(prices[:, t], prices[:, first], rtol=0, atol=1e-9)):
                raise ValueError(f"Contingent {auction} requires consistent eligibility, durations and prices within each native product")
            representatives[t] = first
    return representatives


def step_offer_limits_mwh(inputs, auction) -> dict[str, np.ndarray]:
    """Bound bid volume for a full fill against already committed positions."""
    buy = inputs.plant.poi_import_mw * inputs.grid.delta_hours
    sell = inputs.plant.poi_export_mw * inputs.grid.delta_hours
    # At intraday cutoffs earlier auctions have already bound their positions.
    # Full fills may occur at prices outside the sampled trajectories.
    if auction != "DA":
        position = inputs.market.positions(inputs.grid)
        if inputs.pending_position_mwh is not None:
            position += np.asarray(inputs.pending_position_mwh)
        buy = np.clip(buy + position, 0.0, buy)
        sell = np.clip(sell - position, 0.0, sell)
    return {"buy": buy, "sell": sell}
