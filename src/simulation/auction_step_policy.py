"""Auction offers, delayed awards and a pre-period XBID correction value."""
from datetime import timedelta
import gzip
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .da_contingent_inputs import fit_da_price_calibration, build_da_price_paths
from .da_contingent_replay import da_bid_settings, _auction_price_pv_tree
from .xbid_market import XbidMarket, market_phase


def _price_bounds(settings, auction, day):
    bounds = settings["price_bounds"][auction]
    for effective, overrides in sorted(settings.get("delivery_price_bounds", {}).items()):
        if day >= effective and auction in overrides:
            bounds = overrides[auction]
    return bounds


def prepare_curves(config, prepared, *, prior_before=None):
    """Fit each own-gate temporal kernel on complete, previously published curves."""
    settings = config["auction_steps"]
    root = Path(config["_project_root"]) / settings["calibration_root"]
    provider = prepared["energy_price_provider"]
    fits = {}
    start = settings.get("calibration_start", "2025-10-01")
    gates = {}
    prior_gates = {}
    for day, daily in prepared["days_data"].items():
        for gate in daily["schedule"]:
            prior_gates.setdefault(gate.auction, gate)
            if prior_before is None or pd.Timestamp(day).date() >= prior_before:
                gates.setdefault(gate.auction, gate)
    metadata = provider.provenance["metadata"]
    inventories = metadata.get("inventories")
    if inventories is None:
        inventories = metadata["prefix_metadata"]["inventories"]
    scenario_auctions = settings.get("scenario_auctions", gates)
    for name in scenario_auctions:
        if name not in gates:
            continue
        gate = gates[name]
        variants = {r["variant"] for r in inventories
            if r["gate"] == r["target"] == name}
        if len(variants) != 1:
            raise ValueError(f"Ambiguous own-gate calibration for {name}")
        variant = variants.pop()
        with gzip.open(root / "prepared" / f"{name}_{name}.pkl.gz", "rb") as stream:
            archive = pickle.load(stream)
        frames = []
        for sample in archive["samples"]:
            day = sample["day"]
            if not start <= day <= settings["calibration_end"]:
                continue
            path = root / "predictions" / name / name / variant / f"{day}.npz"
            if not path.exists():
                continue
            with np.load(path) as record:
                prediction = record["quantiles"][:, provider.levels.index(0.5)]
            frames.append(pd.DataFrame(dict(delivery_day=day, gate=name, auction=name, variant=variant,
                product_start=pd.to_datetime(sample["request"]["product_starts_utc"], utc=True),
                prediction=prediction, actual=sample["actual"])))
        if not frames:
            raise ValueError(f"No matched pre-cutoff forecasts and outcomes for {name}")
        fits[name] = fit_da_price_calibration(pd.concat(frames, ignore_index=True), gate.submission_at, auction=name,
            variant=variant, start=start, end=settings["calibration_end"], result_clock=config["market"]["result_times"][name])
    if prior_before is not None:
        from .da_contingent_inputs import DAPriceCalibration

        prior = DAPriceCalibration(float(np.log(2.)), {
            "method": "fixed_exponential_correlation_prior", "half_life_hours": 1.,
            "latest_assumed_label_publication_utc": "1970-01-01T00:00:00Z"})
        for name in scenario_auctions:
            if name not in fits and name in prior_gates:
                fits[name] = prior
    for day, daily in prepared["days_data"].items():
        daily["step_laws"] = {}
        for gate in daily["schedule"]:
            if gate.auction not in fits:
                continue
            starts = pd.DatetimeIndex(daily["grid"].starts)[list(gate.eligible_intervals)]
            floor, cap = _price_bounds(settings, gate.auction, day)
            daily["step_laws"][gate.auction] = build_da_price_paths(provider, gate.submission_at, starts,
                prior if prior_before is not None and pd.Timestamp(day).date() < prior_before else fits[gate.auction],
                auction=gate.auction, pairs=settings["pairs"], floor=floor, cap=cap,
                seed=settings["seed"] + pd.Timestamp(day).toordinal())
    provenance = {gate: fit.provenance for gate, fit in fits.items()}
    if prior_before is not None:
        provenance["precalibration_prior"] = {**prior.provenance, "before_delivery_day": str(prior_before)}
    return provenance


def correction_opportunity(product, horizon_minutes):
    """Last open quarter-hour decision in the configured forward trading window."""
    for lead in range(15, horizon_minutes + 1, 15):
        cutoff = product - pd.Timedelta(minutes=lead)
        if market_phase(cutoff, product) is not None:
            return cutoff
    return None


def fit_corrections(config):
    """Fit one opportunity before the applicable gate closure by local quarter and side."""
    settings = config["auction_steps"]
    end = pd.Timestamp(settings["calibration_end"]).date()
    start = pd.Timestamp(settings["liquidity_start"]).date()
    if end >= pd.Timestamp(config["continuous_optimization"]["start_date"]).date() - timedelta(days=1):
        raise ValueError("Liquidity training must precede the first DA cutoff")
    pool = XbidMarket.from_database(Path(config["_project_root"]) / config["xbid"]["database"], str(start), str(end), 0)
    observations = {}
    for product in pd.date_range(pd.Timestamp(start, tz="Europe/Rome"),
            pd.Timestamp(end + timedelta(days=1), tz="Europe/Rome"), freq="15min", inclusive="left"):
        cutoff = correction_opportunity(product, config["xbid"]["horizon_minutes"])
        for side in ("sell", "buy"):
            volume, price = pool.available_depth_and_price(cutoff, product, side) if cutoff is not None else (0., 0.)
            observations.setdefault((product.hour, product.minute, side), []).append((volume, price))
    profile = {}
    for key, rows in observations.items():
        liquid = [(volume, price) for volume, price in rows if volume > 0]
        profile[key] = (len(liquid)/len(rows), float(np.median([v for v, _ in liquid])),
            float(np.mean([p for _, p in liquid]))) if liquid else (0., 0., 0.)
    if not any(prob > 0 and cap > 0 for prob, cap, _ in profile.values()):
        raise ValueError("XBID continuation calibration found no eligible historical depth")
    return profile


def auction_inputs(inputs, config, daily, gate, profile):
    """Branch at publication, keeping all offers common until the market clears."""
    settings = config["auction_steps"]
    name = gate.auction
    if name not in daily["step_laws"]:
        return inputs
    law = daily["step_laws"][name]
    remaining = [event for event in daily["schedule"] if event.submission_at >= gate.submission_at]
    if len(inputs.scenarios.scenario_ids) != 1:
        raise ValueError("The combined auction replay requires one updating deterministic PV forecast")
    prices = {key: curve[0] for key, curve in inputs.scenarios.auction_prices_eur_per_mwh.items()}
    bundle, tree = _auction_price_pv_tree(name, inputs.grid, remaining, gate.submission_at, prices, law,
        inputs.scenarios.pv_ac_mw, ("deterministic",), (1.0,), inputs.scenarios.imbalance_prices_eur_per_mwh[0])
    negative = inputs.scenarios.imbalance_negative_prices_eur_per_mwh
    if negative is not None:
        bundle = replace(bundle, imbalance_negative_prices_eur_per_mwh=np.broadcast_to(
            negative[0], bundle.pv_ac_mw.shape).copy())
    day = pd.Timestamp(inputs.grid.starts[0]).tz_convert("Europe/Rome").date().isoformat()
    floor, cap = _price_bounds(settings, name, day)
    bids = da_bid_settings(dict(floor=floor, cap=cap, marginal_fill_fraction=settings["marginal_fill_fraction"]), law)
    correction = []
    if settings["continuation"]:
        for product in pd.DatetimeIndex(inputs.grid.starts).tz_convert("Europe/Rome"):
            opportunity = correction_opportunity(product, config["xbid"]["horizon_minutes"])
            available = opportunity is not None and opportunity > gate.results_at
            correction.append(tuple(profile[product.hour, product.minute, side] if available else (0.,0.,0.)
                for side in ("sell", "buy")))
    return replace(inputs, tree=tree, scenarios=bundle, xbid_continuation=tuple(correction),
        profit_cvar_weight=settings["profit_cvar_weight"] if name == "DA" else 0.,
        profit_cvar_confidence=settings["profit_cvar_confidence"],
        **{f"{name.lower()}_bid_settings": bids if settings["policy"] == "stepped" and name in settings.get("stepped_auctions", prices) else None})
