# Farm 910 · July 2026 · XBID orders sized with the greedy tracker

This experiment chooses signed XBID increments directly. Each candidate changes the commitments that the greedy tracker will try to deliver. The archived adviser optimized a future battery dispatch and converted its residual and recoverable curtailment into orders. Both replays dispatch the real battery with the same greedy policy and reoptimize subsequent participating auctions from their own realized state.

## Information and timing

At quarter-hour cutoff t the current dispatch is locked. Project its closing state using the current weather-based PV forecast and the retained commands. Starting next quarter, simulate future greedy grid tracking through Italian midnight, extending through the end of the last eligible next-day product if needed. Each candidate depends only on information available at the cutoff. Delivery uses curated PV, and auction planning uses the same Chronos-2 gate medians as the July controls. The selected four-cycle neural model and curated PV replacements are retrospective.

The commercial window admits future product starts through t + 180 minutes, including that endpoint. A product must be in an open MI-XBID phase at t. For each product and direction the available quantity comes from still-usable opposite-side awards in the current phase, printed strictly before t and within the preceding hour. A 21:15 decision can reach the next day's 00:00 product before phase I closes at 21:40. A decision while that product is paused cannot place an order. Liquidity and fill prices come from the historical proxy.

## Decisions and objectives

Let h = 0.25 hours and L = 0.025 MWh. For each modeled product j the increment is x[j] = L n[j], with n[j] a signed integer; sales are positive. Closed products have n[j] = 0. Eligible products have separate buy and sell volume bounds, and the confirmed position B[j] + x[j] must respect the import and export connection ratings. Off-lattice commitments from earlier auctions retain their exact values. The forecast grid target is (B[j] + x[j] + A[j]) / h, where A[j] is the incremental IDA3 position anticipated from IDA2 when applicable. Provisional orders enter the forecast only.

For a candidate set of increments, let g[j] be forecast grid export in MW, c[j] and d[j] the tracker’s AC charge and discharge powers, and I[j] = h g[j] − B[j] − x[j] − A[j] the deviation in MWh. The primary objective in euros is

```text
500 × sum(abs(I[j]))
+ wear rate × h × sum(c[j] + d[j])
+ 50 × abs(final internal energy − 0.5 × nominal capacity).
```

The wear rate is €5.005799 per MWh of AC throughput with the 6,000-cycle calibration. Among equal primary outcomes, minimize forecast curtailed MWh, followed by gross XBID volume. Thus a sale that absorbs otherwise-curtailed PV can be selected when imbalance, wear and terminal inventory are equivalent. The soft inventory value and the €500 imbalance weight enter planning only. The actual ledger books sampled fill prices, realized settlement, fees and wear. Only fills are committed. The current step is projected from forecasts at decision time and dispatched against realized PV at delivery. The three-hour horizon and the greedy policy graph change together in this experiment.

## Replay and benchmark

From this checkout, using the bess environment:

```bash
PYTHONPATH=src python scripts/run_xbid_tracker_benchmark.py \
  --data-root /home/rghetti/bess_pv_trading --workers 6 --run
```

Omit `--run` for input preparation alone. Use `--resume` with the same configuration to restore interrupted trajectories. The launcher runs DA + XBID and four auctions + XBID for execution seeds 43, 44 and 45. It writes each arm's orders, decisions, fills, realized dispatch and settlement under `outputs/xbid_participation/farm_910/july_2026_tracker_lots_3h/`. Both no-XBID controls and the earlier XBID variants are taken from frozen July runs.

To reproduce the benchmark tables from completed ledgers, use the audited K25 roots for DA and four-auction participation. The optional equal-weight package adds a second historical XBID reference.

```bash
JULY=outputs/xbid_participation/farm_910
PYTHONPATH=src python scripts/report_xbid_tracker_benchmark.py \
  "$JULY/july_2026_tracker_lots_3h" "$JULY/july_2026_all_day_6000efc" \
  "$JULY/july_2026_all_day_6000efc_four_auctions_xbid" \
  docs/results/xbid_farm910_july_2026_tracker_lots_3h \
  --equal-weight docs/results/xbid_farm910_july_2026_all_day_6000efc_equal_weight
```
