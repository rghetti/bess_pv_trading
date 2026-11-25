"""Compare exact capped XBID decisions with independent lot enumeration."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from bess_pv_trading.optimization.xbid_intrinsic import _objective, _orders
from bess_pv_trading.optimization.xbid_intrinsic_milp import resolve_intrinsic_bound, solve_imbalance_capped_milp
from bess_pv_trading.optimization.xbid_tracker import _replay_plan
from test_xbid_tracker_solver import SOLVER, inputs


@pytest.mark.solver
@pytest.mark.parametrize("fraction", [.30, .80])
def test_capped_intrinsic_milp_matches_exhaustive_sweep(fraction):
    case = inputs([0., .1, 2.2, .005], [.255, -.095, -.01, .16], [0., -.06, .02, .03], energy=.13)
    case = replace(case, soft_target_boundary_index=2, import_fee_eur_per_mwh=2.)
    buys = [[(-12., 1), (19., 2)], [(8., 2)], [(10., 1)], [(60., 3), (90., 2)]]
    sells = [[(45., 1), (31., 1)], [(60., 2)], [(33., 2)], []]
    fee = .10
    baseline = _replay_plan(case, np.zeros(4, dtype=int)).imbalance_mwh
    cap = (1 - fraction) * np.abs(baseline).sum()
    options = [_orders(case, j, buy, sell) for j, (buy, sell) in enumerate(zip(buys, sells))]
    feasible_values = []
    for actions in product(*(list(zip(levels, cash)) for levels, cash in options)):
        lots, cash = zip(*actions)
        plan = _replay_plan(case, np.asarray(lots))
        errors = plan.imbalance_mwh
        if (np.any(errors < np.minimum(baseline, 0.) - 1e-8) or np.any(errors > np.maximum(baseline, 0.) + 1e-8)
                or np.abs(errors).sum() > cap + 1e-8):
            continue
        feasible_values.append(_objective(case, plan, sum(cash), fee))

    result = solve_imbalance_capped_milp(case, buys, sells, fee=fee, fraction=fraction, solver=SOLVER)
    if feasible_values:
        assert result.diagnostics["milp_outcome"] == "optimal", result.diagnostics
        assert result.diagnostics["imbalance_cap_met"]
        assert result.diagnostics["net_plan_value_eur"] == pytest.approx(max(feasible_values), abs=1e-7)
        assert result.diagnostics["milp_objective_bound_eur"] == pytest.approx(max(feasible_values), abs=1e-7)
    else:
        assert result.diagnostics["milp_outcome"] == "infeasible", result.diagnostics
        assert not result.diagnostics["imbalance_cap_met"]
        assert not np.any(result.plan.signed_lots)


@pytest.mark.solver
def test_capped_intrinsic_milp_accepts_locked_first_quarter():
    case = inputs([.0, .0], [.02, .15], energy=.05, loss=0.)
    result = solve_imbalance_capped_milp(case, [[], [(40., 5)]], [[], []], fee=.10,
                                        fraction=.30, solver=SOLVER)
    assert result.diagnostics["milp_outcome"] == "optimal", result.diagnostics
    assert result.diagnostics["imbalance_cap_met"]
    assert result.plan.signed_lots[0] == 0


@pytest.mark.solver
def test_capped_intrinsic_milp_retries_a_bound_below_a_replayed_plan():
    case = inputs([0.], [.15], energy=.05, loss=0.)
    buys, sells = [[(40., 5)]], [[]]
    settings = dict(fee=.10, fraction=.30, solver=SOLVER)
    valid = solve_imbalance_capped_milp(case, buys, sells, **settings)
    wrong_bound = valid.diagnostics["net_plan_value_eur"] - 1.
    wrong = replace(valid, diagnostics={**valid.diagnostics, "milp_objective_bound_eur": wrong_bound})
    repaired = resolve_intrinsic_bound(wrong, valid, lambda lots: solve_imbalance_capped_milp(
        case, buys, sells, **settings, warm_lots=lots, numeric_focus=2))
    assert repaired.diagnostics["milp_numerical_retry"]
    assert repaired.diagnostics["milp_first_objective_bound_eur"] == wrong_bound
    assert repaired.diagnostics["milp_outcome"] == "optimal"
    assert repaired.diagnostics["milp_objective_bound_eur"] == pytest.approx(valid.diagnostics["net_plan_value_eur"])
