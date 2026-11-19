from copy import deepcopy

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
