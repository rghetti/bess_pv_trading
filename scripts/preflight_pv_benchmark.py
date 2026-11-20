"""Audit the benchmark's scored products, archived releases and model pins without replay."""

import hashlib
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import xarray as xr

from bess_pv_trading.markets import AuctionCalendar
from bess_pv_trading.domain import DeliveryGrid
from bess_pv_trading.simulation.curated_pv import load_curated_realized_pv
from bess_pv_trading.simulation.chronos_price_database import ChronosPriceDatabase
from bess_pv_trading.data.ensemble_inventory import ensemble_weather_view
from bess_pv_trading.simulation.continuous_inputs import _replacement_evidence
from bess_pv_trading.simulation.literature_benchmark import metered_values
from scripts.run_xbid_multifarm import check_coverage, pinned_price_sources


def _digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def market_coverage(config, days):
    """Verify exact GME products and median forecast products for each open gate/target pair."""
    root = Path(config["_project_root"])
    market = config["gme_oracle_experiment"]
    calendar = AuctionCalendar.from_config(config)
    grids = {day: calendar.delivery_grid(day) for day in days}
    with duckdb.connect(str(root / market["price_database"]), read_only=True) as db:
        frame = db.execute("""SELECT dataset, product_start, value FROM current_api_records
            WHERE provider=? AND zone=? AND unit='EUR/MWh' AND product_start>=? AND product_start<?
            AND dataset IN (SELECT unnest(?))""", [market["provider"], market["zone"], grids[days[0]].starts[0],
            grids[days[-1]].ends[-1], [v["dataset"] for v in market["auction_datasets"].values()]]).df()
    frame["start"] = pd.to_datetime(frame.product_start, utc=True)
    frame["day"] = frame.start.dt.tz_convert(calendar.timezone).dt.strftime("%Y-%m-%d")
    if frame.duplicated(["dataset", "start"]).any() or not np.isfinite(frame.value).all():
        raise ValueError("GME archive has duplicate or nonfinite quarter-hour prices")
    actual = frame.groupby(["day", "dataset"]).start.apply(set).to_dict()
    chronos = ChronosPriceDatabase(root / config["energy_price_forecast"]["chronos_database"])
    cancellations, releases = [], []
    for day, grid in grids.items():
        active = {}
        for event in calendar.schedule(day):
            expected = pd.DatetimeIndex([grid.starts[i] for i in event.eligible_intervals])
            found = actual.get((day, market["auction_datasets"][event.auction]["dataset"]), set())
            if not found and event.auction != "DA":
                cancellations.append({"day": day, "auction": event.auction, "reason": "no historical products"})
                continue
            if found != set(expected):
                raise ValueError(f"Partial realized market for {day}/{event.auction}")
            active[event.auction] = (event, expected)
        for gate, (decision, _) in active.items():
            for target, (future, products) in active.items():
                if future.results_at <= decision.submission_at:
                    continue
                prediction = chronos.predict(target, decision.submission_at, products)
                evidence = prediction.provenance
                if evidence["decision_gate"] != gate:
                    raise ValueError(f"Wrong Chronos gate for {day}/{gate}/{target}")
                releases.append(dict(day=day, gate=gate, target=target, products=len(products),
                    cutoff_utc=decision.submission_at.isoformat(), request_sha256=evidence["request_sha256"]))
    return {"omitted_sessions": cancellations, "chronos_curves": releases}


def weather_coverage(configs, days, archive):
    """Hash every required field over the scored issues; zero-lead accumulations are unused."""
    config = next(iter(configs.values()))
    calendar = AuctionCalendar.from_config(config)
    books = [calendar.delivery_grid(day).to_domain() for day in days]
    full = DeliveryGrid(tuple(p for book in books for p in book.interval_ids),
        tuple(t for book in books for t in book.starts), tuple(t for book in books for t in book.ends))
    starts = pd.DatetimeIndex(full.starts)
    lag = pd.Timedelta(hours=config["source"]["availability_lag_hours"])
    first_issue = pd.Timestamp(days[0]) - pd.Timedelta(days=1)
    last_issue = pd.Timestamp(days[-1])
    cycles = pd.date_range(first_issue, last_issue, freq="D")
    gate_vintages = []
    for day in days:
        for event in calendar.schedule(day):
            cutoff = pd.Timestamp(event.submission_at).tz_convert("UTC")
            issue = (cutoff - lag).floor("D")
            gate_vintages.append(dict(day=day, gate=event.auction, cutoff_utc=cutoff.isoformat(),
                point_issue_utc=(cutoff-lag).floor(f'{config["source"]["cycle_cadence_hours"]}h').isoformat(),
                ensemble_issue_utc=issue.isoformat(), available_at_utc=(issue + lag).isoformat()))
    statistics = {}
    checksums = {}
    with xr.open_zarr(archive, consolidated=True, chunks=None) as raw:
        ds = ensemble_weather_view(raw).sel(farm_id=list(configs), cycle_time=cycles)
        members = ds.member.values
        if len(np.unique(members)) != len(members) or len(members) != config["continuous_optimization"]["pv_ensemble"]["member_count"]:
            raise ValueError("Unexpected ensemble member count")
        leads = pd.to_timedelta(ds.lead_time.values)
        if not leads.equals(pd.timedelta_range("0h", "48h", freq="h")):
            raise ValueError("Incomplete 48-hour ensemble horizon")
        valid = cycles.to_numpy()[:, None] + leads.to_numpy()[None, :]
        if not np.array_equal(valid, ds.valid_time.to_numpy()):
            raise ValueError("Ensemble valid times disagree with cycle and lead")
        for canonical, name in config["forecast_mapping"].items():
            field = ds[name]
            if config["forecast_semantics"].get(canonical) in {"hourly_mean", "hourly_accumulation"}:
                field = field.isel(lead_time=slice(1, None))
            values = field.transpose("farm_id", "cycle_time", "lead_time", "member").to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Incomplete ensemble member, issue or lead in {name}")
            checksums[name] = _digest(values)
        for farm, selected in configs.items():
            meter = metered_values(raw, farm, starts)
            reviewed, labels = load_curated_realized_pv(selected, farm, full)
            model = _replacement_evidence(selected)
            if model is None or model.get("status") != "pinned":
                raise ValueError(f"Missing reviewed PV model for farm {farm}")
            statistics[farm] = dict(raw_meter_quarters=len(meter), raw_meter_mwh=float(.25 * meter.sum()),
                metered_sha256=_digest(meter), curated_view_sha256=labels["modeling_view_sha256"], reviewed_model=model,
                reviewed_mwh=float(.25*reviewed.sum()), reviewed_values_sha256=_digest(reviewed),
                reviewed_source_counts=labels["source_counts"])
    # Pin the independent operational point-forecast feed, including all four daily issues.
    point_path = Path(config["_project_root"]) / config["inputs"]["zarr"]
    issued = pd.date_range(pd.Timestamp(gate_vintages[0]["point_issue_utc"]),
        (starts[-1] - lag).floor(f'{config["source"]["cycle_cadence_hours"]}h'),
        freq=f'{config["source"]["cycle_cadence_hours"]}h').tz_localize(None)
    with xr.open_zarr(point_path, consolidated=True, chunks=None) as raw:
        point = raw.sel(farm_id=list(configs), cycle_time=issued)
        for canonical, name in config["forecast_mapping"].items():
            field = point[name]
            if config["forecast_semantics"].get(canonical) in {"hourly_mean", "hourly_accumulation"}:
                field = field.isel(lead_time=slice(1, None))
            values = field.to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Incomplete deterministic issue or lead in {name}")
            checksums["point_" + name] = _digest(values)
    return dict(scored_quarters_per_farm=len(starts), members=len(members), ensemble_issues=len(cycles),
        point_issues=len(issued), availability_lag_hours=lag.total_seconds()/3600, farms=statistics,
        field_sha256=checksums, scheduled_vintages=gate_vintages)


def preflight(configs, archive):
    config = next(iter(configs.values()))
    settings = config["continuous_optimization"]
    start, end = (pd.Timestamp(settings[key]).date() for key in ("start_date", "end_date"))
    days = check_coverage(configs, start, end)
    return dict(days=days, price_pins=pinned_price_sources(config), markets=market_coverage(config, days),
                weather=weather_coverage(configs, days, archive))
