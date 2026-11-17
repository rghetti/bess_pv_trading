"""Check gate clocks, immutable forecasts and replay-study configuration."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from bess_pv_trading.config import load_config
from bess_pv_trading.simulation.chronos_price_database import ChronosPriceDatabase
from bess_pv_trading.simulation.research_inputs import auction_price_predictions
from scripts import export_chronos_gate_database as export
from scripts import pin_replay_market_database as pinning
from scripts.run_chronos_soh_participation import case_config, cases_for


def test_monthly_soc_uses_delivery_day_and_preserves_default():
    """The first April delivery ends at 20%, while March retains the default."""
    from bess_pv_trading.simulation.continuous import _terminal_soc_for_delivery

    config = load_config("configs/research/chronos_soh_curated_pv_apr_aug_2026.yaml")
    assert _terminal_soc_for_delivery(config, "linear_soh", "2026-03-31")[0] == 50
    assert _terminal_soc_for_delivery(config, "linear_soh", "2026-04-01")[0] == 20
    assert _terminal_soc_for_delivery(config, "linear_soh", "2026-08-28")[0] == 20
    assert _terminal_soc_for_delivery(config, "linear_soh", "2026-09-01")[0] == 50


def make_database(path):
    """Build two vintages across the repeated autumn local hour."""
    starts = pd.to_datetime(["2025-10-26T00:00:00Z", "2025-10-26T01:00:00Z"], utc=True)
    rows = []
    for gate, decision, price in (("DA", "2025-10-25T09:45:00Z", 10.0),
                                  ("IDA1", "2025-10-25T12:45:00Z", 20.0)):
        for index, start in enumerate(starts):
            rows.append(("2025-10-26", gate, "IDA2", decision, start, price + index, "req", "run"))
    with duckdb.connect(str(path)) as connection:
        connection.execute("CREATE TABLE forecasts(delivery_day DATE, decision_gate VARCHAR, target_auction VARCHAR, decision_at_utc TIMESTAMPTZ, product_start_utc TIMESTAMPTZ, median_eur_per_mwh DOUBLE, request_sha256 VARCHAR, run_identity VARCHAR)")
        connection.executemany("INSERT INTO forecasts VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        connection.execute("CREATE TABLE metadata(document JSON)")
        connection.execute("INSERT INTO metadata VALUES (?::JSON)", [json.dumps({"status": "complete", "model": "chronos2", "labels_included": False, "rows": len(rows)})])
    path.with_suffix(".manifest.json").write_text(json.dumps({"sha256": pinning.digest(path)}))
    return starts


def test_gate_vintages_preserve_both_dst_occurrences_and_reject_lookahead(tmp_path):
    path = tmp_path / "prices.duckdb"
    starts = make_database(path)
    provider = ChronosPriceDatabase(path)
    early = provider.predict("IDA2", pd.Timestamp("2025-10-25T09:45:00Z"), starts)
    late = provider.predict("IDA2", pd.Timestamp("2025-10-25T12:45:00Z"), starts)
    assert early.provenance["decision_gate"] == "DA"
    assert late.provenance["decision_gate"] == "IDA1"
    assert early.point_eur_per_mwh.tolist() == [10.0, 11.0]
    assert late.point_eur_per_mwh.tolist() == [20.0, 21.0]
    with pytest.raises(ValueError, match="No eligible"):
        provider.predict("IDA2", pd.Timestamp("2025-10-25T09:44:59Z"), starts)
    with pytest.raises(ValueError, match="Missing Chronos forecast"):
        provider.predict("IDA2", pd.Timestamp("2025-10-25T11:00:00Z"), starts)
    with pytest.raises(ValueError, match="lacks product"):
        provider.predict("IDA2", pd.Timestamp("2025-10-25T12:45:00Z"), starts + pd.Timedelta(minutes=15))


def test_actual_price_is_used_only_after_publication(tmp_path):
    path = tmp_path / "prices.duckdb"
    starts = make_database(path)
    provider = ChronosPriceDatabase(path)
    daily = {"grid": SimpleNamespace(starts=starts),
             "prices": {"IDA2": np.array([100.0, 101.0])},
             "schedule": [SimpleNamespace(auction="IDA2")]}
    replay = SimpleNamespace(daily={"2025-10-26": daily},
                             prepared={"energy_price_provider": provider,
                                       "calendar": SimpleNamespace(timezone="Europe/Rome")},
                             config={"energy_price_forecast": {"auction_enabled": True}},
                             known={"2025-10-26": []})
    cutoff = pd.Timestamp("2025-10-25T09:45:00Z")
    before, _ = auction_price_predictions(replay, "2025-10-26", cutoff)
    assert before["IDA2"].tolist() == [10.0, 11.0]
    replay.known["2025-10-26"].append("IDA2")
    after, evidence = auction_price_predictions(replay, "2025-10-26", cutoff)
    assert after["IDA2"].tolist() == [100.0, 101.0]
    assert evidence["auction_price_forecasts"]["IDA2"]["source"] == "published_actual_clearing_price"


def test_study_has_eight_profiles_and_a_separate_perfect_price_reference():
    config = load_config("configs/research/chronos_soh_participation.yaml")
    cases = cases_for(config)
    assert len(cases) == 10
    assert all("DA" in profile for _, profile, _, _ in cases)
    assert sum(oracle for _, _, _, oracle in cases) == 1
    assert not case_config(config, True)["energy_price_forecast"]["auction_enabled"]
    assert case_config(config, False)["energy_price_forecast"]["auction_enabled"]
    assert config["continuous_optimization"]["end_date"] == "2026-08-28"


def test_catalog_copy_is_frozen_and_reuse_checks_hash(tmp_path):
    source = tmp_path / "source.duckdb"
    dest = tmp_path / "copy.duckdb"
    with duckdb.connect(str(source)) as connection:
        for name in ("api_snapshots", "api_current_requests", "api_records"):
            connection.execute(f"CREATE TABLE {name}(n INTEGER)")
            connection.execute(f"INSERT INTO {name} VALUES (1)")
    result = pinning.pin(source, dest, 0)
    assert result["table_counts"]["api_records"] == 1
    with duckdb.connect(str(source)) as connection:
        connection.execute("INSERT INTO api_records VALUES (2)")
    with duckdb.connect(str(dest), read_only=True) as connection:
        assert connection.execute("SELECT count(*) FROM api_records").fetchone()[0] == 1
    assert pinning.pin(source, dest, 0)["snapshot_sha256"] == result["snapshot_sha256"]
    dest.with_suffix(".manifest.json").write_text('{"status":"complete","snapshot_sha256":"wrong"}')
    with pytest.raises(ValueError, match="integrity"):
        pinning.pin(source, dest, 0)


def test_corrupted_forecast_database_is_rejected(tmp_path):
    path = tmp_path / "prices.duckdb"
    make_database(path)
    path.with_suffix(".manifest.json").write_text('{"sha256":"wrong"}')
    with pytest.raises(ValueError, match="checksum"):
        ChronosPriceDatabase(path)


def test_export_rejects_incomplete_or_changed_prediction(tmp_path):
    """Only a completed, checksummed daily prediction may become a database row."""
    root = tmp_path / "run"
    bundle = root / "DA/DA/inputs"
    worker = root / "DA/DA/run/chronos2/shard-0-of-1"
    (bundle / "requests").mkdir(parents=True)
    (worker / "predictions").mkdir(parents=True)
    request = {"delivery_day": "2025-10-01", "decision_at": "2025-09-30T09:45:00Z",
               "product_starts_utc": ["2025-09-30T22:00:00Z"], "horizon": 1}
    request_path = bundle / "requests/2025-10-01.json"
    request_path.write_text(json.dumps(request))
    checksum = export.digest(request_path)
    manifest = {"files": {"requests/2025-10-01.json": checksum}, "requested_days": 1}
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    identity = {"model": "chronos2", "bundle_sha256": export.digest(bundle / "manifest.json")}
    (worker / "identity.json").write_text(json.dumps(identity))
    (worker / "status.json").write_text(json.dumps({"status": "complete", "expected_days": 1, "completed_days": 1}))
    prediction = {"delivery_day": request["delivery_day"], "product_starts_utc": request["product_starts_utc"],
                  "quantile_levels": [0.1, 0.5, 0.9], "quantiles": [[1.0, 2.0, 3.0]],
                  "run_identity": export.object_digest(identity), "request_sha256": checksum}
    prediction["payload_sha256"] = export.object_digest(prediction)
    (worker / "predictions/2025-10-01.json").write_text(json.dumps(prediction))
    output = tmp_path / "prices.duckdb"
    export.export(root, output, [("DA", "DA")])
    provider = ChronosPriceDatabase(output)
    starts = pd.DatetimeIndex([pd.Timestamp("2025-09-30T22:00:00Z")])
    assert provider.predict("DA", pd.Timestamp(request["decision_at"]), starts).point_eur_per_mwh.tolist() == [2.0]
    export.export(root, output, [("DA", "DA")], verify_existing=True)
    prediction["quantiles"] = [[1.0, 2000.0, 3.0]]
    (worker / "predictions/2025-10-01.json").write_text(json.dumps(prediction))
    with pytest.raises(ValueError, match="Invalid forecast checkpoint"):
        export.export(root, output, [("DA", "DA")], verify_existing=True)


def test_case_resume_checks_fingerprint_and_keeps_oracle_separate(tmp_path, monkeypatch):
    """A completed reference is skipped only when its cached inputs still match."""
    import pickle
    import bess_pv_trading.simulation.continuous as continuous
    from scripts import run_chronos_soh_participation as study

    config = {"energy_price_forecast": {"auction_enabled": True, "chronos_database": "prices.duckdb"},
              "gme_oracle_experiment": {"price_information": "causal_forecast"},
              "continuous_optimization": {}, "experiment_outputs": {}}
    prepared = {"days_data": {"2025-10-01": {"schedule": []}}, "input_fingerprint": "source-hash"}
    cache = tmp_path / "farm.pkl"
    cache.write_bytes(pickle.dumps(prepared))
    calls = []

    def fake_replay(selected_config, inputs, strategy, destination, **kwargs):
        calls.append(selected_config)
        destination = Path(destination)
        (destination / "json").mkdir(parents=True)
        (destination / "json/manifest.json").write_text(json.dumps({"status": "complete",
            "strategy": strategy, "config_fingerprint": kwargs["config_fingerprint"],
            "input_fingerprint": inputs["input_fingerprint"]}))
        return {"delivery_days": 1}

    monkeypatch.setattr(continuous, "replay_continuous_strategy", fake_replay)
    monkeypatch.setattr(study, "audit_case", lambda destination, selected_config: None)
    case = ("perfect", ("DA",), "perfect_pv", True)
    try:
        study.run_case(1, config, case, cache, tmp_path, False)
        study.run_case(1, config, case, cache, tmp_path, True)
        assert len(calls) == 1
        assert calls[0]["energy_price_forecast"]["auction_enabled"] is False
        assert config["energy_price_forecast"]["auction_enabled"] is True
        path = tmp_path / "strategies/perfect/json/manifest.json"
        document = json.loads(path.read_text())
        document["input_fingerprint"] = "changed"
        path.write_text(json.dumps(document))
        with pytest.raises(ValueError, match="incompatible inputs"):
            study.run_case(1, config, case, cache, tmp_path, True)
    finally:
        study._WORKER_INPUTS.clear()


def test_farm_summary_distinguishes_monthly_and_whole_period(tmp_path):
    """Annual totals and individual months must not share a misleading label."""
    from scripts.run_chronos_soh_participation import save_farm_comparison

    def day(label, profit):
        return {"delivery_day": label, "net_profit_eur": profit, "auction_revenue_eur": profit,
                "imbalance_cashflow_eur": 0.0, "absolute_imbalance_mwh": 0.0,
                "curtailment_mwh": 0.0, "pv_realized_energy_mwh": 1.0, "degradation_eur": 0.0}

    summaries = {"DA": {"daily_kpis": [day("2025-10-31", 3), day("2025-11-01", 4)],
                         "battery_health_summary": {"final_soh": 0.99}}}
    save_farm_comparison(tmp_path, summaries, ["2025-10-31", "2025-11-01"], plots=False)
    monthly = pd.read_csv(tmp_path / "csv/monthly_participation.csv")
    period = pd.read_csv(tmp_path / "csv/period_participation.csv")
    assert monthly.net_profit_eur.tolist() == [3, 4]
    assert period.net_profit_eur.tolist() == [7]
    assert period.final_soh.tolist() == [0.99]


def test_independent_ledger_audit_detects_changed_cash(tmp_path):
    """Cash and SOC checks read persisted outputs independently of the solver."""
    from scripts.run_chronos_soh_participation import audit_case

    (tmp_path / "csv").mkdir()
    (tmp_path / "json").mkdir()
    dispatch = pd.DataFrame([
        {"interval_id": "a", "start": "2025-01-01T00:00:00Z", "end": "2025-01-01T00:15:00Z",
         "delivery_day": "2025-01-01", "energy_start_mwh": 1.0, "energy_end_mwh": 1.0,
         "grid_mw": 4.0, "duration_hours": 0.25, "net_position_mwh": 1.0, "imbalance_mwh": 0.0,
         "imbalance_price_eur_mwh": 50.0, "imbalance_cashflow_eur": 0.0, "auction_revenue_eur": 100.0,
         "degradation_eur": 0.0, "import_fee_eur": 0.0, "transaction_fee_eur": 0.0,
         "imbalance_penalty_eur": 0.0, "net_profit_eur": 100.0},
        {"interval_id": "b", "start": "2025-01-01T00:15:00Z", "end": "2025-01-01T00:30:00Z",
         "delivery_day": "2025-01-01", "energy_start_mwh": 1.0, "energy_end_mwh": 1.0,
         "grid_mw": 0.0, "duration_hours": 0.25, "net_position_mwh": 0.0, "imbalance_mwh": 0.0,
         "imbalance_price_eur_mwh": 50.0, "imbalance_cashflow_eur": 0.0, "auction_revenue_eur": 0.0,
         "degradation_eur": 0.0, "import_fee_eur": 0.0, "transaction_fee_eur": 0.0,
         "imbalance_penalty_eur": 0.0, "net_profit_eur": 0.0},
    ])
    trades = pd.DataFrame([{"trade_id": "t1", "interval_id": "a", "delivery_day": "2025-01-01",
                            "quantity_mwh": 1.0, "price_eur_per_mwh": 100.0, "cashflow_eur": 100.0,
                            "submission_time": "2024-12-31T10:45:00Z", "publication_time": "2024-12-31T12:30:00Z"}])
    dispatch.to_csv(tmp_path / "csv/realized_dispatch.csv", index=False)
    trades.to_csv(tmp_path / "csv/accepted_trades.csv", index=False)
    assert audit_case(tmp_path, {})["status"] == "complete"
    trades.loc[0, "cashflow_eur"] = 101.0
    trades.to_csv(tmp_path / "csv/accepted_trades.csv", index=False)
    with pytest.raises(ValueError, match="auction cash"):
        audit_case(tmp_path, {})
