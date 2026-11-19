from concurrent.futures import Future
from datetime import date
import json
import sys
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from scripts import run_xbid_multifarm as runner


def test_farm_resolution_preserves_k25_and_local_assets(tmp_path):
    start, end = date(2026, 3, 28), date(2026, 4, 2)
    configs = runner.farm_configs(runner.DEFAULT_CONFIG, tmp_path, runner.FARMS, start, end, 3)
    for farm, config in configs.items():
        assert config["farm_id"] == config["forecast"]["farm_id"] == config["plant"]["farm_id"] == farm
        assert config["battery"]["capacity_mwh"] == config["farms"][str(farm)]["battery"]["capacity_mwh"]
        assert f"farm_{farm}/" in config["pv"]["forecast_replacement"]["models_by_farm"][str(farm)]["artifact_path"]
        assert config["realtime_mpc"]["first_interval_weight"] == 25
        assert config["solver"]["threads"] == 3
        settings = config["continuous_optimization"]
        assert settings["start_date"] == "2026-03-28"
        assert settings["context_end_date"] == settings["end_date"] == "2026-04-02"
        assert settings["checkpoint_enabled"] and str(tmp_path) == config["_project_root"]


def test_coverage_checks_dst_gaps_and_each_farm(tmp_path):
    start, end = date(2026, 10, 24), date(2026, 10, 26)
    dates = pd.date_range(start, end).date
    quarters = pd.date_range("2026-10-24", "2026-10-27", inclusive="left", freq="15min", tz="Europe/Rome").tz_convert("UTC")
    assert len(quarters) == 292
    configs = runner.farm_configs(runner.DEFAULT_CONFIG, tmp_path, [1, 345], start, end, 2)
    for farm, config in configs.items():
        config["gme_oracle_experiment"]["price_database"] = config["settlement"]["database_path"] = "market.db"
        config["xbid"]["database"] = "xbid.db"
        config["energy_price_forecast"]["chronos_database"] = "chronos.db"
        config["forecast"]["curated_realized"]["dataset_root"] = "pv"
        folder = tmp_path / "pv" / f"farm_{farm}"
        folder.mkdir(parents=True)
        pd.DataFrame({"interval_start_utc":quarters}).to_parquet(folder / "modeling_views.parquet")
    records = pd.concat([pd.DataFrame({"product_start":quarters, "provider":p, "dataset":d, "zone":"NORD",
                                       "unit":"EUR/MWh", "value":1}) for p,d in
                         (("gme","day_ahead_prices"),("terna","imbalance_prices"))])
    with duckdb.connect(str(tmp_path / "market.db")) as db:
        db.execute("create table current_api_records as select * from records")
    with duckdb.connect(str(tmp_path / "chronos.db")) as db:
        db.execute("create table forecasts(delivery_day date, decision_gate varchar, target_auction varchar)")
        db.executemany("insert into forecasts values (?, 'DA', 'DA')", [(d,) for d in dates])
    with duckdb.connect(str(tmp_path / "xbid.db")) as db:
        db.execute("create table source_file_days(file_day date, kind varchar)")
        db.executemany("insert into source_file_days values (?, 'electricity')", [(d,) for d in dates])
    assert runner.check_coverage(configs, start, end) == [d.isoformat() for d in dates]
    pd.DataFrame({"interval_start_utc":quarters.delete(103)}).to_parquet(tmp_path / "pv/farm_345/modeling_views.parquet")
    with duckdb.connect(str(tmp_path / "chronos.db")) as db:
        db.execute("delete from forecasts where delivery_day=?", [dates[1]])
    with pytest.raises(ValueError) as error:
        runner.check_coverage(configs, start, end)
    assert "Chronos DA: missing 1" in str(error.value) and "Farm 345 curated PV: missing 1" in str(error.value)


def test_one_pool_continuous_arms_resume_and_reject_drift(tmp_path, monkeypatch):
    dates = ["2026-07-31", "2026-08-01"]
    configs = runner.farm_configs(runner.DEFAULT_CONFIG, tmp_path, runner.FARMS, date.fromisoformat(dates[0]),
                                  date.fromisoformat(dates[-1]), 2)
    monkeypatch.setattr(runner, "source_sha256", lambda: "tested")
    launched, audited, pools = [], [], []
    market = dict(version="v2", records_sha256="records", first_delivery_day=dates[0], last_delivery_day=dates[-1])
    receipts = {farm: dict(farm=farm, days=dates, input_fingerprint=f"common_{farm}", prepared_sha256=f"file_{farm}",
                           xbid_fingerprint="same_market", xbid_market=market) for farm in configs}
    config = configs[1]
    db_paths = [(config["gme_oracle_experiment"]["price_database"], "snapshot_sha256"),
                (config["energy_price_forecast"]["chronos_database"], "sha256")]
    for relative, field in db_paths:
        database = tmp_path / relative
        database.parent.mkdir(parents=True, exist_ok=True)
        database.write_bytes(b"price curves")
        runner._atomic_json(database.with_suffix(".manifest.json"), {field:runner.file_sha256(database)})
    monkeypatch.setattr(runner, "preflight", lambda folder, config:receipts[config["farm_id"]])
    monkeypatch.setitem(sys.modules, "scripts.report_xbid_multiperiod", SimpleNamespace(report=audited.append))

    class Pool:
        def __init__(self, *, max_workers, initializer, mp_context):
            assert initializer is runner.initialize_worker
            pools.append(max_workers)
        def submit(self, fn, *args):
            future = Future()
            future.set_result(fn(*args))
            return future
        def shutdown(self):
            pass

    def solve(folder, arm, config, resume, fingerprint):
        assert resume
        assert len(dates) == 2 and config["continuous_optimization"]["end_date"] == dates[-1]
        launched.append((config["farm_id"], arm))
        dest = folder / "runs" / arm / "json"
        xbid_fingerprint = f"seed_{config['xbid']['seed']}"
        if config["xbid"]["enabled"]:
            runner._atomic_json(dest / "xbid_market.json", dict(market, seed=config["xbid"]["seed"], fingerprint=xbid_fingerprint))
        runner._atomic_json(dest / "manifest.json", dict(status="complete", days=dates, xbid_fingerprint=xbid_fingerprint,
            config_fingerprint=runner._configuration_fingerprint(config), input_fingerprint=fingerprint))

    monkeypatch.setattr(runner, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(runner, "run_arm", solve)
    with runner.batch_lock(tmp_path):
        runner.study(tmp_path, configs, dates, 4, run=True, resume=True)
    assert len(launched) == len(set(launched)) == 32 and pools == [4]
    assert [name for _,name in launched[:4]] == ["da_only","all_auctions","da_xbid_43","all_auctions_xbid_43"]
    assert [farm for farm,_ in launched[:8]] == list(runner.FARMS) * 2
    assert audited == [tmp_path]
    state = json.loads((tmp_path / "manifest.json").read_text())
    assert state["status"] == "complete" and len(state["completed"]) == 32
    (tmp_path / "farm_345/runs/da_xbid_45/json/manifest.json").unlink()
    runner.study(tmp_path, configs, dates, 2, run=True, resume=True)
    assert len(launched) == 33 and launched[-1] == (345, "da_xbid_45") and pools[-1] == 2
    receipts[345] = dict(receipts[345], input_fingerprint="changed")
    with pytest.raises(ValueError, match="prepared inputs changed"):
        runner.study(tmp_path, configs, dates, 2, run=True, resume=True)
    for relative, field in db_paths:
        database = tmp_path / relative
        database.write_bytes(b"new price curves")
        with pytest.raises(ValueError, match="Producer checksum mismatch"):
            runner.study(tmp_path, configs, dates, 2, run=True, resume=True)
        runner._atomic_json(database.with_suffix(".manifest.json"), {field:runner.file_sha256(database)})
        with pytest.raises(ValueError, match="changed; choose a fresh output"):
            runner.study(tmp_path, configs, dates, 2, run=True, resume=True)


def test_verified_first_launch_upgrade_matches_only_the_reviewed_study_and_destination():
    source = {
        "code_sha256": "ab8c00c56011d99317c2334d796256ae4fb93eb4d2ab519d337537693361196e",
        "price_sources": {
            "auction_settlement_sha256": "2bcc30fdd77c6ef802e15bc2b8355fba52c94be9cdfee31675c339db430df086",
            "chronos_sha256": "c3733710785c744fe56f811b3b6535c4c7cacb98861808730f55bbd3c888f40f"},
        "configurations": {
            "1": "cc832db48ac70a07cc3fefe6032644b27b0016cc66537c76f01a71d17155217e",
            "345": "a08e15b1a8b5d41e103d5783ca5d8962046ffed0096edab654bbb9ccc6b14aae",
            "901": "3d1e30a979d98ac1c033fb6101bd855efa7b22ea15577c2cb48076f0edc1fc45",
            "910": "6f456d4e5d2043a372b7eeb36334a34ca9066a483b0df0a98e259ea32abed1ea"}}
    current = dict(source, code_sha256="df7e663cbdf1b24ca083df4338b2557019269030a1780a87ca7fcc907dc1d409")
    assert runner.verified_source_upgrade(source, current)
    assert not runner.verified_source_upgrade(source, dict(current, code_sha256="future source change"))
    assert not runner.verified_source_upgrade(dict(source, code_sha256="another launcher"), current)
    for key in ("configurations", "price_sources"):
        assert not runner.verified_source_upgrade(source, dict(current, **{key:{}}))
        assert not runner.verified_source_upgrade(dict(source, **{key:{}}), dict(current, **{key:{}}))
