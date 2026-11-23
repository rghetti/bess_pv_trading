"""Compare a horizon-matched profit DP and imbalance-weighted DP against K25 on Farm 910."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import date
import json
from multiprocessing import get_context
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import pandas as pd

from run_da_ida1_xbid_2026 import (ROOT, audit_arm, audit_proxy_fills, batch_lock, check_coverage,
                                  file_sha256, initialize_worker, prepare, read_config)
from bess_pv_trading.optimization.xbid_intrinsic import (_inventory_cost, _objective, _orders,
                                                        solve_rolling_intrinsic, tracker_step)
from bess_pv_trading.optimization.xbid_tracker import TrackerResult, _replay_plan
from bess_pv_trading.simulation.continuous import ContinuousReplay, _atomic_json, _configuration_fingerprint
from bess_pv_trading.simulation.xbid_control import XbidControl
from bess_pv_trading.simulation.xbid_market import LOT_MWH, XbidMarket

WEIGHTS = {"k25": None, "profit_dp": 0., "imbalance_dp_100": 100., "imbalance_dp_500": 500.}


def solve_weighted_dp(inputs, buy_ladders, sell_ladders, *, fee, weight):
    """Apply a reward for reducing forecast imbalance below the no-trade path."""
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Imbalance weight must be finite and nonnegative")
    count = len(inputs.grid.interval_ids)
    no_order = _replay_plan(inputs, np.zeros(count, dtype=int))
    baseline_imbalance = np.abs(no_order.imbalance_mwh).sum()
    if weight == 0 or baseline_imbalance <= 1e-8:
        result = solve_rolling_intrinsic(inputs, buy_ladders, sell_ladders, fee_eur_per_mwh=fee)
        return TrackerResult(result.status, result.plan, {**result.diagnostics,
            "no_order_absolute_imbalance_mwh": float(baseline_imbalance),
            "forecast_absolute_imbalance_mwh": float(np.abs(result.plan.imbalance_mwh).sum())})

    started = perf_counter()
    # Share the same lot prices, tracker, SOC knots and no-order fallback as the profit DP.
    options = [_orders(inputs, j, buy_ladders[j], sell_ladders[j]) for j in range(count)]
    battery = inputs.plant.battery
    grid = np.linspace(battery.energy_min_mwh, battery.maximum_energy, 51)
    knots = [np.unique(np.r_[grid, e]) for e in no_order.energy_mwh]
    future = [None] * (count + 1)
    future[-1] = -_inventory_cost(inputs, count, knots[-1])
    lo = np.minimum(0., no_order.imbalance_mwh) - 1e-8
    hi = np.maximum(0., no_order.imbalance_mwh) + 1e-8

    def candidates(j, energy):
        lots, sweep_cash = options[j]
        target = inputs.planning_position_mwh[j] + lots * LOT_MWH
        ending, exchange, throughput = tracker_step(inputs, j, energy[:, None], target)
        error = exchange - target
        anchor = no_order.energy_mwh[j + 1]
        ending = np.where(np.abs(ending - anchor) <= 1e-12, anchor, ending)
        with np.errstate(invalid="ignore"):
            continuation = np.interp(ending, knots[j + 1], future[j + 1])
        value = (sweep_cash - fee * abs(lots * LOT_MWH)
                 - inputs.degradation.cost_eur_per_mwh_throughput * throughput
                 - inputs.import_fee_eur_per_mwh * np.maximum(-exchange, 0)
                 + weight * (abs(no_order.imbalance_mwh[j]) - np.abs(error)) + continuation)
        return np.where((error >= lo[j]) & (error <= hi[j]) & np.isfinite(continuation), value, -np.inf), ending

    for j in reversed(range(count)):
        values, _ = candidates(j, knots[j])
        future[j] = values.max(axis=1) - _inventory_cost(inputs, j, knots[j])
    energy = np.array([inputs.state.energy_mwh])
    selected = np.zeros(count, dtype=int)
    cash = 0.
    valid = True
    for j in range(count):
        values, endings = candidates(j, energy)
        choice = int(np.argmax(values[0]))
        if not np.isfinite(values[0, choice]):
            valid = False
            break
        selected[j] = options[j][0][choice]
        cash += options[j][1][choice]
        energy = endings[:, choice]
    chosen = _replay_plan(inputs, selected) if valid else no_order
    baseline_value = _objective(inputs, no_order, 0., fee)
    value = _objective(inputs, chosen, cash, fee) + weight * (baseline_imbalance - np.abs(chosen.imbalance_mwh).sum())
    backed = np.all((chosen.imbalance_mwh >= lo) & (chosen.imbalance_mwh <= hi))
    if not valid or not backed or value <= baseline_value + 1e-8:
        chosen, value, cash = no_order, baseline_value, 0.
    return TrackerResult("rolling_intrinsic_weighted_dp", chosen, {
        "runtime_seconds": perf_counter() - started, "net_plan_value_eur": float(value),
        "zero_trade_plan_value_eur": float(baseline_value), "projected_xbid_cash_eur": float(cash),
        "no_order_absolute_imbalance_mwh": float(baseline_imbalance),
        "forecast_absolute_imbalance_mwh": float(np.abs(chosen.imbalance_mwh).sum()),
        "forward_path_feasible": bool(valid), "within_no_order_imbalance_envelope": bool(backed)})


class MatchedDPControl(XbidControl):
    """Run the DP through the fixed-window hook used by the existing two-hour policies."""

    def _correct_reservation(self, cutoff, inputs, open_set, committed, provisional, forecasts, decision):
        grid = inputs.grid
        buys, sells = [], []
        for product, start, duration, position in zip(grid.interval_ids, grid.starts, grid.delta_hours, committed):
            lo, hi = self._order_bounds(product, duration, position)
            buys.append(self.pool.price_ladder(cutoff, start, "buy", max_lots=self._lot_capacity(-lo))
                        if start in open_set else ())
            sells.append(self.pool.price_ladder(cutoff, start, "sell", max_lots=self._lot_capacity(hi))
                         if start in open_set else ())
        month = self.replay.fees.month(cutoff)
        volume = self.replay.fees.starting_volume(self.replay.market.transaction_fee_state, month)
        fee = self.replay.fees.increment(month, volume, LOT_MWH) / LOT_MWH
        weight = self.replay.config["imbalance_dp_pilot"]["weight"]
        result = solve_weighted_dp(inputs, buys, sells, fee=fee, weight=weight)
        plan = result.plan
        decision.update(status=result.status, has_plan=True, imbalance_weight_eur_per_mwh=weight,
                        horizon_start_utc=grid.starts[0].isoformat(), horizon_end_utc=grid.ends[-1].isoformat(),
                        projected_energy_mwh=inputs.state.energy_mwh,
                        soft_target_cost_eur=plan.terminal_cost_eur, **result.diagnostics)
        for j, (product, start, duration) in enumerate(zip(grid.interval_ids, grid.starts, grid.delta_hours)):
            if start not in open_set or not (buys[j] or sells[j]):
                continue
            request = int(plan.signed_lots[j]) * LOT_MWH
            matched = self.pool.match(cutoff, start, request) if request else ()
            for fill in matched:
                self._book(cutoff, start, product, fill)
            ladder = buys[j] if request < 0 else sells[j] if request > 0 else ()
            self.requests.append(dict(cutoff_utc=cutoff.isoformat(), interval_id=product,
                delivery_start_utc=start.isoformat(), binding_position_mwh=committed[j],
                provisional_ida3_mwh=provisional[j], planning_position_mwh=inputs.planning_position_mwh[j],
                planned_grid_mwh=plan.grid_mw[j] * duration, planned_curtailment_mwh=plan.curtailment_mw[j] * duration,
                requested_mwh=request, available_mwh=sum(v for _, v in ladder) * LOT_MWH,
                filled_mwh=sum(fill["signed_mwh"] for fill in matched)))
            if abs(sum(fill["signed_mwh"] for fill in matched) - request) > 1e-8:
                raise ValueError("Matched lots differ from the unchanged DP liquidity snapshot")


class MatchedDPReplay(ContinuousReplay):
    def _install_controller(self):
        if self.config["imbalance_dp_pilot"]["weight"] is not None and not isinstance(self.xbid, MatchedDPControl):
            self.xbid = MatchedDPControl(self)

    def _restore(self, checkpoint):
        self._install_controller()
        super()._restore(checkpoint)

    def _events(self):
        self._install_controller()
        return super()._events()


def run_policy(policy, base_config, output, receipt):
    config = deepcopy(base_config)
    weight = WEIGHTS[policy]
    config["imbalance_dp_pilot"]["weight"] = weight
    config["xbid"]["adviser_policy"] = "dispatch_residual" if weight is None else "forecast_reservation"
    with (output / "prepared.pkl").open("rb") as stream:
        prepared = pickle.load(stream)
    prepared["xbid_market"] = XbidMarket.from_database(
        Path(config["_project_root"]) / config["xbid"]["database"],
        prepared["days"][0], prepared["days"][-1], config["xbid"]["seed"])
    destination = output / "farm_910" / "runs" / policy
    manifest = destination / "json/manifest.json"
    if manifest.exists() and (record := json.loads(manifest.read_text()))["status"] == "complete":
        if (record["config_fingerprint"] != _configuration_fingerprint(config)
                or record["input_fingerprint"] != receipt["input_fingerprint"]):
            raise ValueError(f"Saved {policy} replay uses different inputs")
    else:
        with (output / f"{policy}.log").open("a", buffering=1) as log:
            def progress(message):
                print(message, file=log, flush=True)
            MatchedDPReplay(config, prepared, "integrated", destination, resume=destination.exists(), progress=progress).run()
    summary, daily = audit_arm(destination, skipped_auctions=receipt["skipped_auctions"])
    audit_proxy_fills(destination)
    if list(daily.index) != receipt["days"]:
        raise ValueError(f"{policy} audited dates differ from the preflight")
    fills = pd.read_csv(destination / "csv/xbid_fills.csv")
    if not fills.empty:
        cutoff = pd.to_datetime(fills.cutoff_utc, utc=True, format="mixed")
        delivery = pd.to_datetime(fills.delivery_start_utc, utc=True, format="mixed")
        assert ((delivery > cutoff) & (delivery <= cutoff + pd.Timedelta(hours=2))).all(), policy
    if weight is not None:
        decisions = pd.read_csv(destination / "csv/xbid_decisions.csv").dropna(subset=["no_order_absolute_imbalance_mwh"])
        summary["cutoffs_with_forecast_imbalance"] = int(decisions.no_order_absolute_imbalance_mwh.gt(1e-8).sum())
        summary["cutoffs_reducing_forecast_imbalance"] = int((decisions.no_order_absolute_imbalance_mwh
                                                          - decisions.forecast_absolute_imbalance_mwh).gt(1e-8).sum())
    print(f"{policy} audited for {len(daily)} delivery days", flush=True)
    return {"policy": policy, "weight_eur_per_mwh": weight, **summary}, daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2026, 7, 2))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 7, 4))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.end < args.start or args.workers < 1:
        parser.error("Require ordered delivery days and positive worker count")
    output = args.output.resolve()
    config = read_config(ROOT / "configs/research/da_ida1_xbid_2026.yaml", args.data_root.resolve(), 910,
                         args.start.isoformat(), args.end.isoformat(), 2)
    config["imbalance_dp_pilot"] = {"source_sha256": file_sha256(Path(__file__))}
    with batch_lock(output):
        check_coverage({910: config}, args.start, args.end)
        receipt = prepare(910, config, output)
        plan = {"farm": 910, "days": receipt["days"], "weights": WEIGHTS, "workers": args.workers,
                "commercial_horizon_minutes": config["xbid"]["horizon_minutes"], "status": "running"}
        _atomic_json(output / "study.json", plan)
        summaries, daily = [], []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"),
                                 initializer=initialize_worker) as workers:
            for job in as_completed([workers.submit(run_policy, policy, config, output, receipt) for policy in WEIGHTS]):
                summary, rows = job.result()
                summaries.append(summary)
                daily.append(rows[["net_profit_eur", "absolute_imbalance_mwh", "curtailment_mwh",
                                   "pv_realized_energy_mwh"]].assign(policy=summary["policy"]).reset_index())
        pd.DataFrame(summaries).sort_values("policy").to_csv(output / "audited_totals.csv", index=False)
        pd.concat(daily).sort_values(["delivery_day", "policy"]).to_csv(output / "audited_daily.csv", index=False)
        _atomic_json(output / "study.json", {**plan, "status": "complete"})


if __name__ == "__main__":
    main()
