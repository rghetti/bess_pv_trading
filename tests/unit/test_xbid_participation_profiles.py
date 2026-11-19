from copy import deepcopy
from math import sqrt
from pathlib import Path

import pytest

from bess_pv_trading.config import load_config
from bess_pv_trading.optimization.degradation import degradation_settings_from_config
from scripts.run_xbid_participation import ALL_AUCTIONS, study_arms


def test_four_auction_comparison_changes_only_xbid_execution_and_seed():
    configured = {"xbid": {"seeds": [43, 44, 45], "enabled": True},
                  "gme_oracle_experiment": {"participating_auctions": list(ALL_AUCTIONS)},
                  "execution": {"dispatch_policy": "track_committed_grid"}}
    original = deepcopy(configured)
    cases = study_arms(configured, "four-auctions")
    baseline = cases.pop("all_auctions")
    assert baseline == study_arms(configured)["all_auctions"]
    assert baseline["xbid"]["enabled"] is False
    assert set(cases) == {f"all_auctions_xbid_{seed}" for seed in [43, 44, 45]}
    for seed in [43, 44, 45]:
        expected = deepcopy(baseline)
        expected["xbid"].update(enabled=True, seed=seed)
        assert cases[f"all_auctions_xbid_{seed}"] == expected
    assert configured == original


def test_all_july_profiles_amortize_the_stationary_pack_over_6000_full_internal_cycles():
    root = Path(__file__).resolve().parents[2]
    config = load_config(root / "configs/research/xbid_farm910_july.yaml")
    lifetime = config["degradation"]["throughput_lifetime"]
    assert lifetime["cycle_life"] == 6000
    assert lifetime["reference_depth_of_discharge"] == 1.0
    assert lifetime["end_of_life_capacity_fraction"] == 0.8

    nominal_mwh = 5.0
    eta = sqrt(0.9)
    pack_eur = nominal_mwh * 1000 * 70 / 1.1637
    ac_per_internal_cycle_mwh = nominal_mwh / eta + nominal_mwh * eta
    expected_rate = pack_eur / (6000 * ac_per_internal_cycle_mwh)
    arms = study_arms(config) | study_arms(config, "four-auctions")
    assert len(arms) == 8
    for arm in arms.values():
        aging = degradation_settings_from_config(arm)
        assert aging.mode == "constant_throughput"
        assert aging.replacement_cost_eur == pytest.approx(pack_eur)
        assert aging.cost_eur_per_mwh_throughput == pytest.approx(expected_rate)


def test_july_all_day_comparison_changes_only_advisory_horizon_and_inventory_timing():
    configs = Path(__file__).resolve().parents[2] / "configs/research"
    reference = load_config(configs / "xbid_farm910_july.yaml")
    all_day = load_config(configs / "xbid_farm910_july_all_day.yaml")
    reference["continuous_optimization"]["run_id"] = "july_2026_all_day_6000efc"
    reference["xbid"].update(planning_horizon_policy="legacy_remainder_of_day",
                             terminal_soc_policy="legacy_horizon_end")
    assert all_day == reference


def test_july_equal_weight_comparison_changes_only_first_interval_priority():
    configs = Path(__file__).resolve().parents[2] / "configs/research"
    weighted = load_config(configs / "xbid_farm910_july_all_day.yaml")
    equal = load_config(configs / "xbid_farm910_july_all_day_equal_weight.yaml")
    weighted["continuous_optimization"]["run_id"] = "july_2026_all_day_6000efc_equal_weight"
    weighted["realtime_mpc"].update(first_interval_priority="none", first_interval_weight=1.0)
    assert equal == weighted


def test_matched_one_bounded_queue_shared_inputs_and_verified_control(tmp_path, monkeypatch):
    from concurrent.futures import Future
    import json
    from scripts import run_xbid_participation as runner
    from scripts import report_xbid_participation as reporting

    root = tmp_path / "july"
    secondary = root.with_name("july_four_auctions_xbid")
    config = {"solver": {"threads": 2}, "xbid": {"seeds": [45, 43, 44]}, "gme_oracle_experiment": {}}
    root.mkdir()
    (root / "prepared.pkl").write_bytes(b"pinned fixture")
    prepared = {"days": ["2026-07-01"], "input_fingerprint": "observed",
                "xbid_fingerprint": "market", "prepared_sha256": runner.file_sha256(root / "prepared.pkl")}
    runner._atomic_json(root / "preflight.json", prepared)
    for name in ("input_provenance", "study_config"):
        runner._atomic_json(root / "json" / (name + ".json"), config)
    monkeypatch.setattr(runner, "preflight", lambda source, _: prepared)
    launched, audited = [], []

    class Pool:
        def __init__(self, *, max_workers, mp_context, initializer, initargs):
            assert max_workers == 4 and initargs == (root / "prepared.pkl",)
            self._processes = {}
        def submit(self, action, *args):
            future = Future()
            future.set_result(action(*args))
            return future
        def shutdown(self):
            self._processes = None

    def simulate(folder, name, arm, resume):
        destination = folder / "runs" / name
        if resume and (destination / "json/manifest.json").exists():
            return name
        launched.append(name)
        identity = {"config_fingerprint": runner._configuration_fingerprint(arm), "input_fingerprint": "observed"}
        runner._atomic_json(destination / "json/replay_identity.json", identity)
        runner._atomic_json(destination / "json/manifest.json", dict(identity, status="complete"))
        return name

    def audit(folder):
        audited.append(folder)
        if folder == secondary:
            assert json.loads((root / "manifest.json").read_text())["status"] == "complete"
            receipt = reporting.verify_reused_control(folder, "all_auctions")
            assert receipt["verified_file_count"] == 2

    monkeypatch.setattr(runner, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(runner, "run_arm", simulate)
    monkeypatch.setattr(reporting, "report", audit)
    runner.study(root, config, True, False, 4, "matched")
    assert len(launched) == len(set(launched)) == 8
    assert launched[:4] == ["da_only", "all_auctions", "da_xbid_45", "all_auctions_xbid_45"]
    assert launched.count("all_auctions") == 1
    assert audited == [root, secondary]
    runner.study(root, config, True, True, 4, "matched")
    assert len(launched) == 8 and audited == [root, secondary] * 2
    source, copied = [json.loads((directory / "manifest.json").read_text()) for directory in (root, secondary)]
    assert source["identity"] == copied["identity"]
    assert set(source["completed"]) == set(source["cases"]) and len(source["cases"]) == 5
    assert set(copied["completed"]) == set(copied["cases"]) and len(copied["cases"]) == 4

    # A resumed run never silently overwrites mismatching shared-control evidence.
    (secondary / "runs/all_auctions/json/replay_identity.json").write_text("{}")
    with pytest.raises(ValueError, match="copied control differs"):
        runner.study(root, config, True, True, 4, "matched")
    assert json.loads((root / "manifest.json").read_text())["status"] == "complete"
    assert json.loads((secondary / "manifest.json").read_text())["status"] == "failed"
