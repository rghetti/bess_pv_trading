"""Run an opt-in Farm 910 Chronos quantile-overlay replay with the existing auction and plant engine."""

import argparse
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from run_da_ida1_xbid_2026 import (ROOT, audit_arm, audit_proxy_fills, batch_lock, check_coverage,
                                  file_sha256, prepare, read_config)
from xbid_quantile_backstop import desired_trade, farm_backing, trading_cycle
from bess_pv_trading.simulation.continuous import ContinuousReplay, _atomic_json, _configuration_fingerprint
from bess_pv_trading.simulation.xbid_control import XbidControl
from bess_pv_trading.simulation.xbid_market import LOT_MWH, XbidMarket, quantize_mwh

PHASE_COLUMNS = ("cutoff_utc", "interval_id", "delivery_start_utc", "phase", "forecast_issue_utc",
                 "gate_close_utc", "position_before_mwh", "position_after_mwh", "backable_mwh",
                 "requested_mwh", "filled_mwh", "reason", "deferred_at_distress_mwh")


class WindowedMarket(XbidMarket):
    """Narrow the existing execution proxy for this experiment only."""

    lookback_minutes = 60

    def configure_execution(self, *, price_priority=False, linear_depth_decay=False):
        super().configure_execution(price_priority=price_priority, linear_depth_decay=linear_depth_decay)
        if self.lookback_minutes != 60:
            self.fingerprint = sha256(f"{self.fingerprint}:{self.lookback_minutes}".encode()).hexdigest()
        self.provenance.update(lookback_minutes=self.lookback_minutes, fingerprint=self.fingerprint)

    def _candidates(self, at, start, side):
        indexes, phase = super()._candidates(at, start, side)
        if phase is None:
            return indexes, phase
        label, opens, original_earliest = phase
        earliest = max(original_earliest, at - pd.Timedelta(minutes=self.lookback_minutes))
        valid = [i for i in indexes if self._events[i] >= -(-earliest.value // 1000)]
        return valid, (label, opens, earliest)

    def _visible_lots(self, indexes, cutoff):
        if not self.linear_depth_decay:
            return super()._visible_lots(indexes, cutoff)
        window_us = self.lookback_minutes * 60_000_000
        age_us = cutoff.value // 1000 - self._events[indexes]
        return self._lots[indexes] * np.maximum(0, window_us - age_us) // window_us


def forecast_cycles(path, grid):
    columns = ["product", "issue_time", "target_available_at", "model", "q10", "q50", "q90"]
    frame = pd.read_csv(path, usecols=columns)
    frame = frame.loc[frame.model.eq("chronos2_covariates")].copy()
    for name in ("product", "issue_time", "target_available_at"):
        frame[name] = pd.to_datetime(frame[name], utc=True, format="mixed")
    frame = frame[frame["product"].isin(grid.starts)]
    result = {}
    for row in frame.itertuples(index=False):
        cycle = trading_cycle(row.product, row.issue_time)
        if (row.product in result or row.issue_time >= cycle.closes or row.target_available_at != cycle.closes
                or not np.isfinite([row.q10, row.q50, row.q90]).all() or not row.q10 <= row.q50 <= row.q90):
            raise ValueError(f"Invalid or duplicate Chronos cycle for {row.product}")
        result[row.product] = (row.issue_time, cycle, (row.q10, row.q50, row.q90))
    for start in grid.starts:
        eligible = trading_cycle(start, pd.Timestamp("1970-01-01", tz="UTC"))
        if eligible.opens < eligible.settlement_starts and start not in result:
            raise ValueError(f"Missing direct XBID Chronos forecast for {start}")
    return result


class QuantileBackstopControl(XbidControl):
    """Use the shared auction headroom, aged-print matcher and audited XBID cash ledger."""

    def __init__(self, replay):
        super().__init__(replay)
        self.rules = replay.config["quantile_backstop"]
        self.cycles = forecast_cycles(Path(self.rules["forecast_file"]), replay.grid)
        self.phase_rows = []

    def checkpoint(self):
        return {**super().checkpoint(), "quantile_phase_rows": self.phase_rows}

    def restore(self, saved):
        super().restore(saved)
        self.phase_rows = saved["quantile_phase_rows"]

    def save(self, destination):
        super().save(destination)
        pd.DataFrame(self.phase_rows, columns=PHASE_COLUMNS).to_csv(
            destination / "csv/xbid_quantile_phases.csv", index=False)

    def _award_stress(self, products):
        """Aggregate pending stepped awards by side for each delivery quarter."""
        downside, upside = np.zeros(len(products)), np.zeros(len(products))
        index = {product: i for i, product in enumerate(products)}
        for day, offers in self.replay.offers.items():
            for gate, orders in offers.items():
                if gate in self.replay.known[day]:
                    continue
                for order in orders:
                    i = index.get(order["product_id"])
                    if i is not None:
                        if order["side"] == "sell":
                            upside[i] += order["quantity_mwh"]
                        else:
                            downside[i] -= order["quantity_mwh"]
        return dict(auction_downside=downside, auction_upside=upside)

    def _ladder_order(self, ladder, phase, direction, prior, cap, quantiles, backed, fee):
        request, limit, reason = 0., None, "no_depth"
        for price, lots in ladder:
            level = direction * lots * LOT_MWH
            order, reason = desired_trade(phase, signed_offer_mwh=level, price=price,
                                          q10=quantiles[0], q50=quantiles[1], q90=quantiles[2],
                                          open_position=prior + request, lower_position=-cap, upper_position=cap,
                                          backed_mwh=backed, cost_per_leg=fee, width_factor=self.rules["width_factor"],
                                          median=self.rules["entry_band"] == "median")
            if order:
                request += order
                limit = price
            if abs(order) < abs(level) - 1e-8:
                break
        return request, limit, reason

    def _correct_reservation(self, cutoff, inputs, open_set, committed, provisional, forecasts, decision):
        # The inherited controller has already projected the locked quarter and selected eligible PV.
        grid = inputs.grid
        positions = inputs.planning_position_mwh.copy()
        stress = self._award_stress(grid.interval_ids)
        fee = self.rules["extra_cost_per_leg"]
        month = self.replay.fees.month(cutoff)
        prior_volume = self.replay.fees.starting_volume(self.replay.market.transaction_fee_state, month)
        entry_fee = fee + self.replay.fees.increment(month, prior_volume, LOT_MWH) / LOT_MWH
        decision.update(adviser_policy="chronos_quantile_backstop", status="quantile_cycle", has_plan=True,
                        horizon_start_utc=grid.starts[0].isoformat(), horizon_end_utc=grid.ends[-1].isoformat(),
                        soft_target_applied=False, soft_target_boundary_index=None, soft_target_boundary_utc=None,
                        soft_target_energy_mwh=None)
        for t, (product, start, duration) in enumerate(zip(grid.interval_ids, grid.starts, grid.delta_hours)):
            if start not in open_set or start not in self.cycles:
                continue
            issue, cycle, quantiles = self.cycles[start]
            phase = cycle.phase(cutoff)
            if phase == "closed":
                continue
            prior = self.positions.get(product, 0.)
            cap = abs(quantize_mwh(inputs.plant.battery.max_power_mw * duration * self.rules["position_fraction"]))
            lo, hi = self._order_bounds(product, duration, committed[t])
            buys = self.pool.price_ladder(cutoff, start, "buy", max_lots=self._lot_capacity(-lo))
            sells = self.pool.price_ladder(cutoff, start, "sell", max_lots=self._lot_capacity(hi))
            backed = 0.
            if phase == "settlement" and self.rules["asset_backed"] and abs(prior) >= LOT_MWH - 1e-8:
                backed = farm_backing(inputs, positions, t, prior, **stress)
            if phase == "speculation" and not prior and buys and sells and sells[0][0] > buys[0][0] + 1e-8:
                candidates = [(0., None, "crossed_proxy", 0.)]
            else:
                candidates = [(*self._ladder_order(ladder, phase, sign, prior, cap, quantiles, backed, entry_fee),
                               sum(lots for _, lots in ladder) * LOT_MWH)
                              for sign, ladder in ((-1., buys), (1., sells))]
            # Only one side is submitted at a cutoff. Exits take precedence over openings.
            request, limit, reason, available = max(
                candidates, key=lambda x: (x[0] * prior < 0, abs(x[0]), x[2] == "distressed_closeout"))
            resulting = prior + request
            increases_risk = resulting * request > 0 and (resulting * prior <= 0 or abs(resulting) > abs(prior))
            if phase == "speculation" and increases_risk:
                target = positions.copy()
                target[t] += request
                capacity = farm_backing(inputs, target, t, resulting, **stress)
                same_side_before = max(0., np.sign(request) * prior)
                closes_existing = min(abs(request), abs(prior)) if request * prior < 0 else 0.
                safe_size = min(abs(request), closes_existing + max(0., capacity - same_side_before))
                request = quantize_mwh(np.copysign(safe_size, request))
                if capacity < abs(resulting) - 1e-8:
                    reason = "farm_headroom"
            if phase == "settlement" and not request and prior and not (buys if prior > 0 else sells):
                reason = "missed_closeout_no_depth"
            fills = self.pool.match(cutoff, start, request, reservation_price=limit) if request else []
            for fill in fills:
                self._book(cutoff, start, product, fill)
            filled = sum(fill["signed_mwh"] for fill in fills)
            positions[t] += filled
            after = prior + filled
            self.requests.append(dict(cutoff_utc=cutoff.isoformat(), interval_id=product,
                                      delivery_start_utc=start.isoformat(), binding_position_mwh=committed[t],
                                      provisional_ida3_mwh=provisional[t], planning_position_mwh=positions[t] - filled,
                                      requested_mwh=request, available_mwh=available, filled_mwh=filled))
            self.phase_rows.append(dict(cutoff_utc=cutoff.isoformat(), interval_id=product,
                                        delivery_start_utc=start.isoformat(), phase=phase,
                                        forecast_issue_utc=issue.isoformat(), gate_close_utc=cycle.closes.isoformat(),
                                        position_before_mwh=prior, position_after_mwh=after, backable_mwh=backed,
                                        requested_mwh=request, filled_mwh=filled, reason=reason,
                                        deferred_at_distress_mwh=min(backed, abs(after))
                                        if reason == "distressed_closeout" else 0.))


class QuantileReplay(ContinuousReplay):
    """Select the research controller before restoring or starting the replay event loop."""

    def _install_quantile_control(self):
        if not isinstance(self.xbid, QuantileBackstopControl):
            self.xbid = QuantileBackstopControl(self)

    def _restore(self, checkpoint):
        self._install_quantile_control()
        super()._restore(checkpoint)

    def _events(self):
        self._install_quantile_control()
        return super()._events()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--forecasts", required=True, type=Path)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-physical-backstop", action="store_true")
    parser.add_argument("--lookback-minutes", type=int, default=10)
    parser.add_argument("--entry-band", choices=("outer", "median"), default="outer")
    args = parser.parse_args()
    if args.start > args.end or not 1 <= args.lookback_minutes <= 60:
        parser.error("Require ordered dates and a 1–60 minute liquidity lookback")
    output, data_root, forecasts = args.output.resolve(), args.data_root.resolve(), args.forecasts.resolve(strict=True)
    config = read_config(ROOT / "configs/research/da_ida1_xbid_2026.yaml", data_root, 910,
                         args.start.isoformat(), args.end.isoformat(), 2)
    # Use the existing reservation hook for the research subclass. The registered
    # policy and files are pinned in the configuration identity below.
    config["xbid"]["adviser_policy"] = "forecast_reservation"
    config["quantile_backstop"] = {"forecast_file": str(forecasts), "forecast_sha256": file_sha256(forecasts),
                                   "controller_sha256": file_sha256(Path(__file__)),
                                   "rules_sha256": file_sha256(Path(__file__).with_name("xbid_quantile_backstop.py")),
                                   "extra_cost_per_leg": 0.60, "width_factor": 0.5, "position_fraction": 1.,
                                   "lookback_minutes": args.lookback_minutes,
                                   "entry_band": args.entry_band,
                                   "asset_backed": not args.no_physical_backstop}
    with batch_lock(output):
        check_coverage({910: config}, args.start, args.end)
        receipt = prepare(910, config, output)
        with (output / "prepared.pkl").open("rb") as stream:
            prepared = pickle.load(stream)
        prepared["xbid_market"] = WindowedMarket.from_database(
            data_root / config["xbid"]["database"], prepared["days"][0], prepared["days"][-1], config["xbid"]["seed"])
        prepared["xbid_market"].lookback_minutes = args.lookback_minutes
        destination = output / "farm_910" / "runs" / "quantile_backstop"
        manifest_path = destination / "json/manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if manifest.get("status") != "complete":
            QuantileReplay(config, prepared, "integrated", destination, resume=destination.exists(), progress=print).run()
        elif (manifest["config_fingerprint"] != _configuration_fingerprint(config)
              or manifest["input_fingerprint"] != receipt["input_fingerprint"]):
            raise ValueError("Saved trajectory belongs to different settings or inputs")
        summary, _ = audit_arm(destination, skipped_auctions=receipt["skipped_auctions"])
        audit_proxy_fills(destination)
        fills = pd.read_csv(destination / "csv/xbid_fills.csv")
        if not fills.empty:
            elapsed = (pd.to_datetime(fills.cutoff_utc, utc=True, format="mixed").dt.as_unit("us").astype("int64")
                       - pd.to_datetime(fills.event_time_utc, utc=True, format="mixed").dt.as_unit("us").astype("int64"))
            window = args.lookback_minutes * 60_000_000
            decayed_lots = np.rint(fills.awarded_quantity_mw * 10).astype("int64") * (window - elapsed) // window
            if elapsed.le(0).any() or elapsed.ge(window).any() or (fills.signed_mwh.abs() > decayed_lots * LOT_MWH + 1e-9).any():
                raise ValueError("Quantile-overlay fill violates its liquidity window")
        phases = pd.read_csv(destination / "csv/xbid_quantile_phases.csv")
        final_products = phases.drop_duplicates("interval_id", keep="last")
        unsettled = final_products.position_after_mwh.abs()
        summary["paper_style_additional_xbid_cost_eur"] = summary["XBID_gross_mwh"] * config["quantile_backstop"]["extra_cost_per_leg"]
        summary["net_after_additional_xbid_cost_eur"] = summary["net_eur"] - summary["paper_style_additional_xbid_cost_eur"]
        summary["unclosed_at_gate_mwh"] = unsettled.sum()
        summary["deferred_at_distress_mwh"] = final_products.deferred_at_distress_mwh.sum()
        summary["other_unclosed_mwh"] = (unsettled - final_products.deferred_at_distress_mwh).clip(lower=0).sum()
        _atomic_json(output / "quantile_backstop_summary.json", summary)
        print(f"Audited Farm 910 quantile overlay for {len(receipt['days'])} days")


if __name__ == "__main__":
    main()
