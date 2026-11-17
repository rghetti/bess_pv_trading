"""Solver-independent contract, causality and accounting regression tests."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from bess_pv_trading.domain import AcceptedTrade, BatteryParameters, DegradationSettings, DeliveryGrid, InformationNode, InformationTree, MarketState, OptimizationInput, OptimizationResult, PhysicalState, PlantParameters, ScenarioBundle, SolverSettings, battery_parameters_from_config
from bess_pv_trading.optimization import classify_status, evaluate_components, validate_solution
from bess_pv_trading.config import load_config
from pathlib import Path
from battery_case_config import battery_config, case_config, configured_battery


def example_inputs(prices=None, pv=None, probabilities=None, battery=None, hours=None, auctions=None, start=None):
    """Hand-built shared root with unresolved outcome leaves, not path revelation."""
    defaults = case_config("optimizer_defaults")
    values = np.atleast_2d(np.array(defaults["prices"] if prices is None else prices, dtype=float))
    hours = defaults["interval_hours"] if hours is None else hours
    if pv is None:
        pv = np.full_like(values, defaults["pv_ac_mw"])
    count, intervals = values.shape
    probabilities = np.array(probabilities if probabilities is not None else np.full(count, 1 / count))
    start = datetime.fromisoformat(defaults["start"] if start is None else start)
    starts = tuple(start + timedelta(hours=t * hours) for t in range(intervals))
    ends = tuple(value + timedelta(hours=hours) for value in starts)
    grid = DeliveryGrid(tuple(f"t{t}" for t in range(intervals)), starts, ends)
    root = InformationNode("root", None, start - timedelta(hours=defaults["root_lead_hours"]))
    leaves = tuple(InformationNode(f"leaf{s}", "root", ends[-1], float(probabilities[s])) for s in range(count))
    auction_prices = auctions or {"DA": values}
    scenarios = ScenarioBundle(tuple(f"s{s}" for s in range(count)), probabilities, np.asarray(pv, dtype=float), auction_prices, np.zeros_like(values))
    tree = InformationTree((root,) + leaves, tuple(node.node_id for node in leaves), {auction: ("root",) * count for auction in auction_prices}, tuple(("root",) * intervals for _ in range(count)))
    plant = PlantParameters(defaults["farm_id"], defaults["poi_import_mw"], defaults["poi_export_mw"],
                            battery or configured_battery("no_bess"))
    return OptimizationInput(grid, plant, PhysicalState(start, defaults["initial_energy_mwh"]), MarketState(),
        scenarios, tree, {auction: (True,) * intervals for auction in auction_prices},
        defaults["imbalance_penalty_eur_per_mwh"], terminal_target_mwh=defaults["terminal_target_mwh"])


def without_new_trades(inputs):
    """Close every auction while retaining its declared information ownership."""
    return replace(inputs, auction_eligibility={auction: (False,) * len(inputs.grid.interval_ids)
                   for auction in inputs.auction_eligibility})


def test_ac_converter_efficiency_and_combined_convention():
    battery = configured_battery()
    values = battery_config("unit")
    assert battery.eta_charge * battery.eta_discharge == pytest.approx(
        values["combined_charge_efficiency"] * values["combined_discharge_efficiency"])
    values = battery_config("asymmetric_efficiencies")
    combined = battery_parameters_from_config(values)
    assert combined.eta_charge == values["combined_charge_efficiency"]
    values["efficiency_convention"] = "converter_and_cell"
    with pytest.raises(ValueError, match="double count"):
        battery_parameters_from_config(values)


def test_configured_soc_box_scales_when_nominal_capacity_changes():
    config = load_config(Path(__file__).resolve().parents[2] /
        "configs/full_experiments/gme_oracle_2025-01-01_farm910_throughput.yaml")["battery"]
    cases = case_config("resizing")
    for capacity in cases["capacities_mwh"]:
        config["capacity_mwh"] = capacity
        battery = battery_parameters_from_config(config)
        assert battery.max_power_mw == pytest.approx(config["max_power_mw"])
        assert battery.energy_min_mwh / capacity == pytest.approx(config["soc_min_percent"] / 100)
        assert battery.maximum_energy / capacity == pytest.approx(config["soc_max_percent"] / 100)
    invalid_reference = battery_config("soc_box")
    for overrides in cases["invalid_overrides"]:
        with pytest.raises(ValueError):
            battery_parameters_from_config({**invalid_reference, **overrides})


def test_grid_requires_aware_contiguous_boundaries():
    inputs = example_inputs()
    with pytest.raises(ValueError, match="timezone-aware"):
        replace(inputs.grid, starts=(datetime(2026, 1, 2),))
    with pytest.raises(ValueError, match="contiguous"):
        DeliveryGrid(("a", "b"), (inputs.grid.starts[0], inputs.grid.ends[0] + timedelta(hours=1)), (inputs.grid.ends[0], inputs.grid.ends[0] + timedelta(hours=2)))


def test_ledger_cashflow_and_additive_position_without_energy_losses():
    inputs = example_inputs()
    cutoff = inputs.tree.nodes[0].cutoff
    sold = AcceptedTrade("DA", cutoff, cutoff + timedelta(minutes=20), "t0", 1, 100, "sell")
    bought = AcceptedTrade("IDA1", cutoff + timedelta(hours=3), cutoff + timedelta(hours=3, minutes=20), "t0", -0.3, 80, "buy")
    original = MarketState()
    ledger = original.accept(sold).accept(bought)
    assert original.accepted_trades == ()
    assert ledger.positions(inputs.grid)[0] == pytest.approx(0.7)
    assert ledger.cashflow_eur == pytest.approx(76)
    with pytest.raises(ValueError, match="Duplicate"):
        ledger.accept(sold)


def test_carried_position_respects_declared_tolerance_without_changing_orders():
    """Accept only bounded numerical excess and preserve the submitted quantity."""
    inputs = example_inputs(prices=((0, 0),), pv=np.zeros((1, 2)))
    upper = inputs.plant.poi_export_mw * inputs.grid.delta_hours[0]
    pending = (upper + 5e-5, 0.)
    with pytest.raises(ValueError, match="maximum excess"):
        replace(inputs, pending_position_mwh=pending)
    carried = replace(inputs, pending_position_mwh=pending, position_validation_tolerance_mwh=1e-4)
    assert carried.pending_position_mwh == pending
    with pytest.raises(ValueError, match="tolerance"):
        replace(inputs, pending_position_mwh=(upper + 2e-4, 0.),
                position_validation_tolerance_mwh=1e-4)


def test_state_timestamp_and_terminal_reachability_are_checked():
    inputs = example_inputs(battery=configured_battery("slow"))
    with pytest.raises(ValueError, match="timestamp"):
        replace(inputs, state=replace(inputs.state, timestamp=inputs.state.timestamp - timedelta(hours=1)))
    with pytest.raises(ValueError, match="unreachable"):
        replace(inputs, terminal_target_mwh=1)


def test_multiday_boundary_floor_contract_and_chronological_auction_order():
    """Boundary indices and namespaced auctions are checked independently."""
    from bess_pv_trading.optimization.market_regime import ordered_auctions

    first = "2026-01-01:IDA3"
    second = "2026-01-02:DA"
    inputs = example_inputs(prices=((0, 0),), pv=np.zeros((1, 2)), battery=configured_battery("unit"),
                            auctions={first: np.zeros((1, 2)), second: np.zeros((1, 2))})
    cutoff = inputs.tree.nodes[0].cutoff
    inputs = replace(inputs, auction_submission_times={first: cutoff, second: cutoff + timedelta(hours=2)},
                     minimum_energy_mwh_by_boundary={1: 0.4, 2: 0.4})
    assert ordered_auctions(inputs) == (first, second)
    with pytest.raises(ValueError, match="boundary"):
        replace(inputs, minimum_energy_mwh_by_boundary={3: 0.4})
    with pytest.raises(ValueError, match="outside battery bounds"):
        replace(inputs, minimum_energy_mwh_by_boundary={1: 2.0})


def test_boundary_target_contract_checks_index_and_physical_bounds():
    """Only physical boundaries and feasible battery energy values are accepted."""
    inputs = example_inputs(prices=((0, 0),), pv=np.zeros((1, 2)), battery=configured_battery("unit"))
    assert replace(inputs, target_energy_mwh_by_boundary={0: 0.5, 2: 0.5}).target_energy_mwh_by_boundary[2] == 0.5
    for boundary in (True, -1, 3, 1.5):
        with pytest.raises(ValueError, match="boundary"):
            replace(inputs, target_energy_mwh_by_boundary={boundary: 0.5})
    for target in (-0.1, 2.0, np.nan):
        with pytest.raises(ValueError):
            replace(inputs, target_energy_mwh_by_boundary={1: target})


def test_probabilities_and_tree_mass_are_validated():
    inputs = example_inputs(prices=((100,), (0,)), probabilities=(0.7, 0.3))
    with pytest.raises(ValueError, match="sum to one"):
        replace(inputs.scenarios, probabilities=np.array([0.7, 0.7]))
    with pytest.raises(ValueError, match="Leaf mass"):
        replace(inputs, scenarios=replace(inputs.scenarios, probabilities=np.array([0.3, 0.7])))
    bad_child = replace(inputs.tree.nodes[1], conditional_probability=0.9)
    with pytest.raises(ValueError, match="sum to one"):
        replace(inputs, tree=replace(inputs.tree, nodes=(inputs.tree.nodes[0], bad_child, inputs.tree.nodes[2])))


def test_future_observations_and_own_price_in_bid_are_rejected():
    inputs = example_inputs()
    root = inputs.tree.nodes[0]
    with pytest.raises(ValueError, match="unpublished"):
        replace(root, observation_available_at={"auction:DA": root.cutoff + timedelta(seconds=1)})
    with pytest.raises(ValueError, match="own unpublished"):
        replace(inputs, tree=replace(inputs.tree, nodes=(replace(root, observations=("auction:DA",)), *inputs.tree.nodes[1:])))
    with pytest.raises(ValueError, match="before interval end"):
        replace(inputs, tree=replace(inputs.tree, nodes=(replace(root, observations=("pv:t0",)), *inputs.tree.nodes[1:])))


def test_observed_price_cannot_disagree_within_information_node():
    inputs = example_inputs(prices=((100,), (200,)))
    root = replace(inputs.tree.nodes[0], observations=("auction:IDA1",))
    prices = dict(inputs.scenarios.auction_prices_eur_per_mwh, IDA1=np.array([[10.], [20.]]))
    with pytest.raises(ValueError, match="Observed auction"):
        replace(inputs, scenarios=replace(inputs.scenarios, auction_prices_eur_per_mwh=prices), tree=replace(inputs.tree, nodes=(root, *inputs.tree.nodes[1:])))


def test_future_physical_control_owner_is_rejected():
    inputs = example_inputs()
    with pytest.raises(ValueError, match="future information"):
        replace(inputs, tree=replace(inputs.tree, control_nodes=(("leaf0",),)))


def test_degradation_mode_and_solver_settings_validation():
    with pytest.raises(ValueError, match="Xu"):
        DegradationSettings(mode="xu")
    with pytest.raises(ValueError):
        SolverSettings(threads=0)
    with pytest.raises(ValueError):
        DegradationSettings(cost_eur_per_mwh_throughput=-1)


@pytest.mark.parametrize("code,count,expected", [(2, 1, "optimal"), (3, 0, "infeasible"), (5, 0, "unbounded"), (4, 0, "infeasible_or_unbounded"), (9, 1, "feasible_time_limit"), (9, 0, "time_limit_no_incumbent"), (11, 0, "no_incumbent")])
def test_solver_status_classification(code, count, expected):
    assert classify_status(code, count) == expected


def test_numerical_validator_detects_independent_tampering_and_signed_settlement():
    inputs = example_inputs()
    arrays = {"charge_mw": np.zeros((1, 1)), "discharge_mw": np.zeros((1, 1)), "mode_charge": np.zeros((1, 1)), "curtailment_mw": np.zeros((1, 1)), "pv_injection_mw": np.ones((1, 1)), "grid_mw": np.ones((1, 1)), "energy_mwh": np.zeros((1, 2)), "net_position_mwh": np.ones((1, 1)), "imbalance_mwh": np.zeros((1, 1)), "imbalance_positive_mwh": np.zeros((1, 1)), "imbalance_negative_mwh": np.zeros((1, 1))}
    result = OptimizationResult("optimal", True, 100, arrays, {("DA", "root", "t0"): 1})
    assert validate_solution(inputs, result).valid
    result.arrays["grid_mw"] = np.array([[0.5]])
    assert not validate_solution(inputs, result).valid
    changed = replace(inputs, scenarios=replace(inputs.scenarios, imbalance_prices_eur_per_mwh=np.array([[-20.]]), imbalance_negative_prices_eur_per_mwh=np.array([[-40.]])), imbalance_penalty_eur_per_mwh=7)
    component = evaluate_components(changed, arrays, result.trades)
    assert component["imbalance_cashflow"][0] == pytest.approx(20)
    assert component["imbalance_penalty"][0] == pytest.approx(3.5)


def test_energy_balance_tolerance_does_not_relax_other_physical_checks():
    """The dedicated allowance applies only to the battery recurrence."""
    inputs = example_inputs()
    arrays = {"charge_mw": np.zeros((1, 1)), "discharge_mw": np.zeros((1, 1)),
              "mode_charge": np.zeros((1, 1)), "curtailment_mw": np.zeros((1, 1)),
              "pv_injection_mw": np.ones((1, 1)), "grid_mw": np.ones((1, 1)),
              "energy_mwh": np.array([[0.0, 0.00017]]), "net_position_mwh": np.ones((1, 1)),
              "imbalance_mwh": np.zeros((1, 1)), "imbalance_positive_mwh": np.zeros((1, 1)),
              "imbalance_negative_mwh": np.zeros((1, 1))}
    result = OptimizationResult("optimal", True, 100, arrays, {("DA", "root", "t0"): 1})
    strict = validate_solution(inputs, result, tolerance=0.00015)
    assert any("battery_energy_balance" in value for value in strict.violations)
    relaxed = validate_solution(inputs, result, tolerance=0.00015, battery_energy_balance_tolerance=0.0002)
    assert not any("battery_energy_balance" in value for value in relaxed.violations)
    arrays["grid_mw"] = np.array([[0.99]])
    assert not validate_solution(inputs, result, tolerance=0.00015,
                                 battery_energy_balance_tolerance=0.0002).valid


def test_aging_accounting_is_carried_without_reset_or_double_booking():
    inputs = example_inputs(battery=configured_battery())
    inputs = replace(inputs, state=replace(inputs.state, cumulative_throughput_mwh=12, cumulative_degradation_eur=30), degradation=DegradationSettings(2))
    arrays = {"charge_mw": np.array([[0.5]]), "discharge_mw": np.zeros((1, 1)), "grid_mw": np.array([[-0.5]]), "net_position_mwh": np.array([[-0.5]])}
    values = evaluate_components(inputs, arrays, {("DA", "root", "t0"): -0.5})
    assert values["battery_degradation_cost"][0] == 1
    assert values["cumulative_degradation_eur"][0] == 31
    assert values["cumulative_throughput_mwh"][0] == 12.5


def test_optimization_reports_license_error_without_solution(monkeypatch):
    import bess_pv_trading.optimization.model as module

    def unavailable(_inputs):
        raise module.SolverUnavailableError("test license failure")

    monkeypatch.setattr(module, "build_model", unavailable)
    result = module.optimize(example_inputs())
    assert result.status == "license_or_environment_error"
    assert not result.has_incumbent
    assert result.arrays == {}


def test_pending_submitted_positions_have_shape_and_poi_bounds():
    inputs = example_inputs()
    with pytest.raises(ValueError, match="finite delivery-length"):
        replace(inputs, pending_position_mwh=(1, 2))
    with pytest.raises(ValueError, match="POI energy bounds"):
        replace(inputs, pending_position_mwh=(3,))


@pytest.mark.parametrize("direction", ["import", "export"])
def test_fixed_and_pending_positions_use_directional_poi_and_interval_duration(direction):
    case = case_config("poi_trading")
    hours = case["delivery_hours"][0]
    inputs = example_inputs(hours=hours)
    inputs = replace(inputs, plant=replace(inputs.plant,
        poi_import_mw=case["poi_import_mw"], poi_export_mw=case["poi_export_mw"]))
    signed_bound = case[f"poi_{direction}_mw"] * hours * (-1 if direction == "import" else 1)
    cutoff = inputs.tree.nodes[0].cutoff
    ledger = MarketState((AcceptedTrade("DA", cutoff, cutoff, "t0", signed_bound,
        case["sale_price_eur_per_mwh"]),))
    assert replace(inputs, market=ledger).market == ledger
    assert replace(inputs, pending_position_mwh=(signed_bound,)).pending_position_mwh == (signed_bound,)
    with pytest.raises(ValueError, match="POI energy bounds"):
        replace(inputs, market=ledger, pending_position_mwh=(signed_bound * (case["beyond_poi_factor"] - 1),))


@pytest.mark.parametrize("field", ["trade_limit_mwh", "position_limit_mwh",
    "trade_limit_mwh_per_native_product", "position_limit_mwh_per_quarter_hour"])
def test_obsolete_commercial_trading_caps_are_rejected(field):
    from bess_pv_trading.config import ConfigurationError, validate_config
    with pytest.raises(ConfigurationError, match="plant.poi_import_mw and plant.poi_export_mw"):
        validate_config({"trading": {field: None}})


def test_imbalance_policy_requires_boolean_in_domain_and_yaml():
    from bess_pv_trading.config import ConfigurationError, validate_config
    for value in case_config("imbalance_policy")["invalid_boolean_values"]:
        with pytest.raises(ValueError, match="boolean"):
            replace(example_inputs(), optimize_imbalances=value)
        with pytest.raises(ConfigurationError, match="boolean"):
            validate_config({"trading": {"optimize_imbalances": value}})


@pytest.mark.parametrize("enabled", [False, True])
def test_synthetic_cli_adapter_preserves_imbalance_policy(enabled):
    from bess_pv_trading.cli import _optimization_inputs
    config = load_config(Path(__file__).resolve().parents[2] / "configs/full_experiments/synthetic_small.yaml")
    config["trading"]["optimize_imbalances"] = enabled
    assert _optimization_inputs(config).optimize_imbalances is enabled


@pytest.mark.parametrize("cvar_weight", [0.0, 100.0])
def test_validation_keeps_physical_balance_and_model_accounting_separate(cvar_weight):
    """Sub-tolerance MWh residuals can become several micro-euros at large penalties."""
    inputs = replace(example_inputs(prices=[[100.0]], pv=np.ones((1, 1))),
                     imbalance_penalty_eur_per_mwh=500.0,
                     imbalance_cvar_weight_eur_per_mwh=cvar_weight)
    residual_mwh = 2.8869e-6 / 500.0
    arrays = {"charge_mw": np.zeros((1, 1)), "discharge_mw": np.zeros((1, 1)),
        "mode_charge": np.zeros((1, 1)), "curtailment_mw": np.zeros((1, 1)),
        "pv_injection_mw": np.ones((1, 1)), "grid_mw": np.ones((1, 1)),
        "energy_mwh": np.zeros((1, 2)), "net_position_mwh": np.ones((1, 1)),
        "imbalance_mwh": np.zeros((1, 1)),
        "imbalance_positive_mwh": np.full((1, 1), residual_mwh),
        "imbalance_negative_mwh": np.zeros((1, 1))}
    penalty = 500.0 * residual_mwh
    profit = 100.0 - penalty
    objective = profit - cvar_weight * residual_mwh
    result = OptimizationResult("optimal", True, objective, arrays, {("DA", "root", "t0"): 1.0},
        {"imbalance_penalty": np.array([penalty]), "operating_profit": np.array([profit])})
    report = validate_solution(inputs, result)
    assert report.valid
    assert report.accounting_differences_eur["imbalance_penalty"] == pytest.approx(penalty)
    assert report.max_errors["positive_imbalance_mwh"] == pytest.approx(residual_mwh)
    # Material split/balance errors and incorrect objective values remain invalid.
    changed_arrays = dict(arrays, imbalance_positive_mwh=np.full((1, 1), 1e-4))
    assert not validate_solution(inputs, replace(result, arrays=changed_arrays)).valid
    assert not validate_solution(inputs, replace(result, objective_eur=objective + 0.01)).valid


def test_objective_relative_tolerance_is_separate_from_physical_and_component_checks():
    """A near-1e-8 objective discrepancy does not loosen other residuals."""
    extracted = 5116.782653892849
    reported = 5116.782705014111
    inputs = example_inputs(prices=[[extracted]], pv=np.ones((1, 1)))
    arrays = {"charge_mw": np.zeros((1, 1)), "discharge_mw": np.zeros((1, 1)),
        "mode_charge": np.zeros((1, 1)), "curtailment_mw": np.zeros((1, 1)),
        "pv_injection_mw": np.ones((1, 1)), "grid_mw": np.ones((1, 1)),
        "energy_mwh": np.zeros((1, 2)), "net_position_mwh": np.ones((1, 1)),
        "imbalance_mwh": np.zeros((1, 1)), "imbalance_positive_mwh": np.zeros((1, 1)),
        "imbalance_negative_mwh": np.zeros((1, 1))}
    result = OptimizationResult("optimal", True, reported, arrays, {("DA", "root", "t0"): 1.0},
        {"auction_revenue": np.array([extracted]), "operating_profit": np.array([extracted])},
        {"objective_at_extracted_solution_eur": extracted})
    assert not validate_solution(inputs, result).valid
    validation = validate_solution(inputs, result, objective_relative_tolerance=1e-8)
    assert validation.valid
    assert validation.max_errors["expected_objective_eur"] == pytest.approx(reported - extracted)
    assert validation.objective_tolerance_eur == pytest.approx(1e-6 + 1e-8 * reported)
    assert not validate_solution(inputs, replace(result, objective_eur=reported + 0.01),
                                 objective_relative_tolerance=1e-8).valid
    warning = validate_solution(inputs, replace(result, objective_eur=reported + 0.01),
        objective_relative_tolerance=1e-8, allow_reported_objective_warning=True)
    assert warning.valid and warning.warnings
    assert not validate_solution(inputs, replace(result, diagnostics={"objective_at_extracted_solution_eur": extracted + 0.01}),
                                 objective_relative_tolerance=1e-8, allow_reported_objective_warning=True).valid
    changed = dict(arrays, grid_mw=np.full((1, 1), 0.9))
    assert not validate_solution(inputs, replace(result, arrays=changed), objective_relative_tolerance=1e-8,
                                 allow_reported_objective_warning=True).valid


def test_cvar_validation_accepts_feasible_nonminimal_epigraph_and_rejects_bad_tail():
    """A time-limited incumbent may retain a feasible but nonminimal threshold."""
    inputs = replace(example_inputs(prices=[[100.0]], pv=np.ones((1, 1))),
                     imbalance_penalty_eur_per_mwh=0.0, imbalance_cvar_weight_eur_per_mwh=100.0)
    arrays = {"charge_mw": np.zeros((1, 1)), "discharge_mw": np.zeros((1, 1)),
        "mode_charge": np.zeros((1, 1)), "curtailment_mw": np.zeros((1, 1)),
        "pv_injection_mw": np.ones((1, 1)), "grid_mw": np.ones((1, 1)),
        "energy_mwh": np.zeros((1, 2)), "net_position_mwh": np.ones((1, 1)),
        "imbalance_mwh": np.zeros((1, 1)), "imbalance_positive_mwh": np.zeros((1, 1)),
        "imbalance_negative_mwh": np.zeros((1, 1))}
    diagnostics = {"imbalance_cvar_threshold_mwh": 0.5, "imbalance_cvar_excess_mwh": [0.0],
                   "objective_at_extracted_solution_eur": 50.0}
    result = OptimizationResult("feasible_time_limit", True, 50.0, arrays,
        {("DA", "root", "t0"): 1.0}, diagnostics=diagnostics)
    assert validate_solution(inputs, result).valid
    bad = {**diagnostics, "imbalance_cvar_threshold_mwh": -0.5}
    report = validate_solution(inputs, replace(result, diagnostics=bad))
    assert not report.valid
    assert any("imbalance_cvar_epigraph_mwh" in violation for violation in report.violations)


def test_component_tolerance_scales_each_scenario_independently():
    """A large scenario cannot hide a material error in a smaller scenario."""
    inputs = example_inputs(prices=[[1_000_000.0], [1.0]], pv=np.ones((2, 1)))
    arrays = {"charge_mw": np.zeros((2, 1)), "discharge_mw": np.zeros((2, 1)),
        "mode_charge": np.zeros((2, 1)), "curtailment_mw": np.zeros((2, 1)),
        "pv_injection_mw": np.ones((2, 1)), "grid_mw": np.ones((2, 1)),
        "energy_mwh": np.zeros((2, 2)), "net_position_mwh": np.ones((2, 1)),
        "imbalance_mwh": np.zeros((2, 1)), "imbalance_positive_mwh": np.zeros((2, 1)),
        "imbalance_negative_mwh": np.zeros((2, 1))}
    result = OptimizationResult("optimal", True, 500000.5, arrays,
        {("DA", "root", "t0"): 1.0}, {"auction_revenue": np.array([1_000_000.001, 1.0])})
    report = validate_solution(inputs, result, component_absolute_tolerance=1e-6,
                               component_relative_tolerance=1e-8)
    assert report.valid
    assert report.component_tolerances_eur["component_auction_revenue_eur"] > 0.01
    changed = replace(result, components={"auction_revenue": np.array([1_000_000.0, 1.001])})
    report = validate_solution(inputs, changed, component_absolute_tolerance=1e-6,
                               component_relative_tolerance=1e-8)
    assert not report.valid
    assert any("component_auction_revenue_eur" in item for item in report.violations)


def test_reported_objective_warning_does_not_block_a_valid_extracted_solution():
    """The observed solver attribute discrepancy is retained without losing checks."""
    extracted = 4514.8531247132505
    reported = 4514.853175834514
    inputs = example_inputs(prices=[[extracted]], pv=np.ones((1, 1)))
    arrays = {"charge_mw": np.zeros((1, 1)), "discharge_mw": np.zeros((1, 1)),
        "mode_charge": np.zeros((1, 1)), "curtailment_mw": np.zeros((1, 1)),
        "pv_injection_mw": np.ones((1, 1)), "grid_mw": np.ones((1, 1)),
        "energy_mwh": np.zeros((1, 2)), "net_position_mwh": np.ones((1, 1)),
        "imbalance_mwh": np.zeros((1, 1)), "imbalance_positive_mwh": np.zeros((1, 1)),
        "imbalance_negative_mwh": np.zeros((1, 1))}
    result = OptimizationResult("optimal", True, reported, arrays, {("DA", "root", "t0"): 1.0},
        {"auction_revenue": np.array([extracted]), "operating_profit": np.array([extracted])},
        {"objective_at_extracted_solution_eur": extracted})
    kwargs = {"objective_relative_tolerance": 1e-8, "allow_reported_objective_warning": True}
    report = validate_solution(inputs, result, **kwargs)
    assert report.valid and len(report.warnings) == 1
    assert report.max_errors["expected_objective_eur"] == pytest.approx(reported - extracted)
    assert not validate_solution(inputs, replace(result, diagnostics={}), **kwargs).valid
    bad_component = replace(result, components={"auction_revenue": np.array([extracted + 0.01])})
    assert not validate_solution(inputs, bad_component, **kwargs).valid
