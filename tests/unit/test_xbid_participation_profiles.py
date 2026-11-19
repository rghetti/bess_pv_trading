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
