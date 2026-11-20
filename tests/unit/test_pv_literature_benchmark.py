"""Independent reference policies, paired statistics, vintage selection and fill budgets."""
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from bess_pv_trading.optimization import build_model, solve_model, validate_solution
from bess_pv_trading.optimization.reference_auctions import forecast_increments
from bess_pv_trading.data.ensemble_inventory import ensemble_weather_view
from bess_pv_trading.simulation.continuous_inputs import ensemble_at_cutoff
from bess_pv_trading.simulation.literature_benchmark import SOURCE, case_config, metered_values
from bess_pv_trading.simulation.xbid_control import XbidControl
from scripts.report_pv_benchmark import contrasts, family, paired_reports
from scripts.run_pv_benchmark import ROOT, study_recipe
from scripts.report_xbid_participation import check_source_fills
from test_optimization_contracts import example_inputs
from test_xbid_control import make_replay
from test_xbid_market import make_pool, rome


def recipe(scope="historical"):
    return study_recipe(Namespace(config=ROOT/"configs/research/pv_literature_benchmark.yaml",
        scope=scope, data_root=Path("/data/project"), ensemble=None))


def test_matched_design_and_block_sampling():
    settings, configs, _, cases = recipe()
    names = {c.name: c for c in cases}
    assert sum(c.name.startswith("auction_da") for c in cases) == 8
    assert len([c for c in cases if c.frozen_book]) == 5
    reference = case_config(configs[910], names[SOURCE])
    frozen = case_config(configs[910], names["frozen_da_pv"])
    assert reference["research_information"] == frozen["research_information"]
    assert frozen["benchmark_policy"]["freeze_auction_pv"]
    assert reference["execution"] == frozen["execution"]
    assert set(contrasts(cases)) >= {("fixed_ensemble_members","fixed_ensemble_mean"), ("mpc_dispatch_residual","mpc_forecast_soc")}
    # Seed-specific offsets cancel in paired seeded comparisons; dates are the sampling unit.
    rows = [dict(delivery_day=str(day.date()), farm=farm, family=family(c), seed=c.seed or -1,
                 ac_rating_mw=2, da_mark_eur_per_mwh=10, eta_discharge=1, inventory_change_mwh=0, net_profit_eur=(c.seed or 0)+int(c.adviser=="dispatch_residual"),
                 abs_imbalance_mwh=1, curtailment_mwh=0, wear_eur=0, imbalance_cash_eur=0)
            for c in cases for farm in (1, 345) for day in pd.date_range("2026-07-01",periods=8)]
    result, seeds = paired_reports(pd.DataFrame(rows), cases, dict(settings["bootstrap"], samples=20))
    match = result.query("treatment=='mpc_dispatch_residual' and reference=='mpc_forecast_soc' and metric=='net_profit_eur'")
    assert set(match.mean_daily_difference) == set(match.ci_lower) == {1}
    assert set(match.paired_days) == {8}
    assert len(seeds.query("treatment=='mpc_dispatch_residual' and reference=='mpc_forecast_soc'")) == 6


def test_mixed_archive_selects_member_axis_and_does_not_peek_at_next_issue():
    values = np.array([[[[1., 3.]]]])
    raw = xr.Dataset({"ens_ghi": (("farm_id","ens_cycle_time","ens_lead_time","ens_member"), values),
        "ghi": (("cycle_time",), [999]), "power": (("farm_id","time"), [[120.]])},
        coords={"farm_id":[1],"ens_cycle_time":[0],"ens_lead_time":[0],"ens_member":[1,2],
                "time":[np.datetime64("2026-07-01T00:00:00")]})
    raw.power.attrs["units"] = "kW"
    np.testing.assert_equal(ensemble_weather_view(raw).ghi.values, values)
    np.testing.assert_allclose(metered_values(raw, 1, pd.DatetimeIndex(["2026-07-01"], tz="UTC")), [.12])
    starts = pd.date_range("2026-07-01 06:00", periods=2, freq="15min", tz="UTC")
    baseline = dict(forecast_vintage_utc=str(starts[0]-pd.Timedelta(hours=30)), available_at_utc=str(starts[0]-pd.Timedelta(days=1)))
    newer = dict(forecast_vintage_utc=str(starts[0]-pd.Timedelta(hours=6)), available_at_utc=str(starts[0]))
    from types import SimpleNamespace
    book = dict(grid=SimpleNamespace(starts=starts), ensemble_members=("1","2"), ensemble_pv=np.zeros((2,2)),
        ensemble_updates=[dict(starts=starts, values=np.ones((2,2)), members=("1","2"),provenance=newer)])
    assert ensemble_at_cutoff(book, baseline, starts[0]-pd.Timedelta(seconds=1), starts)[0].mean() == 0
    assert ensemble_at_cutoff(book, baseline, starts[0], starts)[0].mean() == 1


def test_nomination_respects_native_hour_and_existing_position():
    inp = example_inputs(prices=[100]*4, pv=np.array([[0.,0.,1.,1.]]), hours=.25, start="2026-07-01T00:00:00+00:00")
    inp = replace(inp, native_interval_minutes_by_auction={"DA":60})
    np.testing.assert_allclose(forecast_increments(inp, "DA", np.array([.05]*4)), [.075]*4)


def test_independent_pv_only_rsm_hand_solution():
    gp = pytest.importorskip("gurobipy")
    try:
        with gp.Model():
            pass
    except gp.GurobiError as error:
        pytest.skip(str(error))
    # With PV=1 MWh and 2 MWh venue/POI limits, a myopic bidder sells one at 20.
    # A PV producer with zero import and a second session at 80 can hold its MWh for that session.
    single = replace(example_inputs(prices=[20], pv=np.array([[1.]])), optimize_imbalances=False)
    multi = replace(example_inputs(prices=[20], pv=np.array([[1.]]),
        auctions={"DA":np.array([[20.]]),"IDA1":np.array([[80.]])}), optimize_imbalances=False)
    single = replace(single, plant=replace(single.plant, poi_import_mw=0.))
    multi = replace(multi, plant=replace(multi.plant, poi_import_mw=0.))
    for policy, inp, expected in (("forecast_nomination", single, 20), ("rsm1",single,20),
                                  ("rsm2",multi,80), ("integrated",multi,80)):
        result = solve_model(build_model(inp, auction_policy=policy))
        assert validate_solution(inp, result).valid
        assert result.objective_eur == pytest.approx(expected)
        assert result.trades["DA","root","t0"] == pytest.approx(1 if policy in {"forecast_nomination","rsm1"} else 0)


@pytest.mark.parametrize("controller", ["deterministic_mpc", "causal_track_committed_grid"])
def test_reference_xbid_rules_trade_future_only_with_locked_action(controller):
    for adviser in ("forecast_only", "forecast_soc"):
        replay = make_replay()
        replay.dispatch_policy = controller
        replay.config["xbid"]["adviser_policy"] = adviser
        replay.xbid = XbidControl(replay)
        cutoff = replay.starts[0]
        locked = replay.pending[replay.grid.interval_ids[0]]
        locked.update(policy="follow_battery_plan", detail={"pv_utilization_fraction":.5})
        replay._forecast = lambda at, starts, role, causal: (np.full(len(starts), 1.5), {})
        replay.xbid.correct(0, cutoff)
        assert len(replay.xbid.requests) == 1
        request = replay.xbid.requests[0]
        assert pd.Timestamp(request["delivery_start_utc"]) > cutoff
        assert abs(request["filled_mwh"]) <= .075
        assert replay.state.energy_mwh == 1
        assert locked["detail"]["pv_utilization_fraction"] == .5


def test_half_volume_keeps_original_source_identity_and_retires_legs(tmp_path):
    pool = make_pool(tmp_path)
    t, p = rome("2026-07-01 12:00"), rome("2026-07-01 14:15")
    reduced = pool.fork(seed=43, liquidity_fraction=.5)
    assert reduced.fork().fingerprint == reduced.fingerprint
    # Prepared full-volume markets written before liquidity stress had no original-capacity fields.
    import pickle
    old = pool.fork()
    del old._original_lots, old._original_group_lots
    assert pickle.loads(pickle.dumps(old)).fork(seed=43, liquidity_fraction=.5).fingerprint == reduced.fingerprint
    fills = reduced.match(t, p, 1)
    full = pool.fork(seed=43).match(t, p, 1)
    assert {x["row_id"] for x in fills} <= {x["row_id"] for x in full}
    assert sum(r["signed_mwh"] for r in fills) == pytest.approx(.4)
    assert reduced.available_mwh(t, p, "sell") == 0
    frame = pd.DataFrame(fills)
    frame["delivery_start_utc"] = frame.product_start_utc
    frame["cutoff_utc"] = frame.decision_time_utc
    check_source_fills(frame, next(tmp_path.glob("*.duckdb")), .5)
    with pytest.raises(ValueError, match="Incompatible"):
        pool.restore(reduced.checkpoint())


def test_scarcity_price_cannot_induce_unbacked_mean_nomination():
    gp = pytest.importorskip("gurobipy")
    try:
        with gp.Model():
            pass
    except gp.GurobiError as error:
        pytest.skip(str(error))
    # A 1000-euro sale is attractive even after a 10-euro deviation cost.
    inp = replace(example_inputs(prices=[1000], pv=np.array([[.3]])), optimize_imbalances=True,
                  imbalance_penalty_eur_per_mwh=10)
    result = solve_model(build_model(inp, continuous_imbalance=True, balance_expected_delivery=True))
    assert result.trades["DA","root","t0"] == pytest.approx(.3)
    assert validate_solution(inp, result).valid


def test_report_builds_from_complete_audited_days_and_rejects_changed_cash(tmp_path):
    from dataclasses import asdict
    from bess_pv_trading.simulation.continuous import _atomic_json
    from bess_pv_trading.simulation.chronos_price_database import file_sha256
    from scripts.report_pv_benchmark import report

    settings, _, _, cases = recipe()
    settings["bootstrap"]["samples"] = 20
    days = list(pd.date_range("2026-07-01", periods=8).strftime("%Y-%m-%d"))
    _atomic_json(tmp_path/"preflight.json", dict(identity="fixture", days=days, bootstrap=settings["bootstrap"],
        trajectories_per_farm=[asdict(c) for c in cases]))
    for case in cases:
        arm = tmp_path/"farm_1/runs"/case.name
        (arm/"csv").mkdir(parents=True)
        daily = pd.DataFrame(dict(delivery_day=days, ac_rating_mw=1., eta_discharge=.9,
            energy_start_mwh=.5, energy_end_mwh=.5, inventory_change_mwh=0., da_mark_eur_per_mwh=50.,
            pv_mwh=1., abs_imbalance_mwh=0., curtailment_mwh=0., wear_eur=0., import_fees_eur=0.,
            trading_fees_eur=0., auction_cash_eur=50., xbid_cash_eur=0., imbalance_cash_eur=0.,
            requested_mwh=0., filled_mwh=0., net_profit_eur=50.))
        path = arm/"csv/benchmark_daily.csv"
        daily.to_csv(path, index=False)
        _atomic_json(arm/"json/benchmark_audit.json", dict(status="passed", daily_sha256=file_sha256(path)))
    report(tmp_path, settings, {1:{}}, cases)
    assert (tmp_path/"report/paired_profit.png").stat().st_size > 0
    totals = pd.read_csv(tmp_path/"report/per_seed_and_farm.csv")
    assert totals.net_profit_eur.eq(400.).all()
    assert totals.inventory_adjusted_profit_eur.eq(400.).all()
    path.write_text(path.read_text().replace("50.0", "60.0"))
    with pytest.raises(ValueError, match="Invalid audit"):
        report(tmp_path, settings, {1:{}}, cases)
