# Historical PV and battery trading benchmark

The primary comparison is realized net profit for the same Italian NORD farm on the same delivery day. Auction cash, continuous-market cash and actual imbalance settlement enter the ledger separately. Transaction fees, import fees and wear on all actual AC charge and discharge reduce profit. The solution objective, forecast imbalance penalty and terminal inventory value are separate diagnostics.

## What the published methods contribute

| Comparison | Published design | Italian benchmark |
|---|---|---|
| Auction participation | Sánchez de la Nieta, Paterakis and Gibescu optimize the current market in RSM-1 and include outstanding markets in RSM-2. They report actual profit and imbalance as well as expected profit and CVaR. | Independent cumulative-position formulations with one point PV and one point price trajectory. Both reschedule at each open gate. Only the current order binds. Both share our BESS, POI, fees and delivery constraints. A PV-only analytical test checks the rescheduling decisions. [Paper, sections 3–5](https://dbc.library.uu.nl/bitstream/handle/1874/409789/1_s2.0_S0306261920302531_main.pdf?isAllowed=y&sequence=1) |
| Commercial intraday correction | Ventura, Tina and Rizzo compare declaring forecast PV with a declaration adjusted to restore SOC toward 50%. Their study evaluates imbalance and tolerance-band breaches. | Apply both rules to future tradable quarters. Bound the SOC adjustment by power, efficiency and inventory. A forecast rollout updates inventory with the position after each fill. Historical public XBID executions supply the fill proxy. The Italian cash ledger supplies the economic comparison. [Paper, section 4](https://www.mdpi.com/1996-1073/18/15/4161) |
| Real-time physical control | Carrière et al. cross bidding and control strategies, including a one-step corrective controller and a longer-horizon controller. They evaluate income and the sensitivity to storage cost and capacity. | Compare one-quarter RT1 and remaining-day RT2 adaptations on exactly the same auction submissions. RT1 minimizes forecast absolute imbalance with wear and other operating costs as a tie-break. RT2 weights all remaining quarters equally and prices wear. Our MPC gives the first quarter weight 25 and includes a soft 50% inventory target. [Paper, table 1 and section 7](https://doi.org/10.1049/iet-rpg.2019.0375) |

These are adaptations to a common historical market. The point-forecast RSM-2 and our deterministic integrated model can have identical optima under matching bounds. Agreement is an implementation check. The original papers use different assets, information, market products and settlement terms. Directly comparable euro deltas come from replaying their decision rules locally.

## Study design

- **Pilot.** Farm 910, July 1–31, 2026. Reproduce the eight recorded July all-day, 6,000-EFC cases under their original grid tracker. Compare each daily profit, absolute imbalance, curtailment and filled volume to the checked-in results before evaluating any new policy.
- **Main comparison.** Farms 1, 345, 901 and 910, May 2–August 17, 2026 inclusive. Each of the 204 farm-policy trajectories carries its own physical and fee state through all 108 days, starting at 50% SOC. July appears once in these totals. The separate pilot provides software and policy validation. The two-EFC daily cap applies in auction planning. Execution can exceed it and pays the configured throughput wear.
- **Auction value.** Run the eight DA-required subsets with identical latest point forecasts, forecast-based tracking and XBID off. At all four gates compare our integrated policy with feasible PV nomination, RSM-1, RSM-2 and the frozen-DA PV ablation. The ablation freezes auction PV alone. Every controller receives the latest eligible operational forecast and prices keep updating. DA nominations become binding at submission, with realized cash booked at publication.
- **Intraday value.** Cross XBID off, forecast only, forecast plus SOC restoration, and our optimized residual adviser with forecast-based grid tracking and deterministic MPC. Each controller issues its current physical action before the adviser considers future quarters up to two hours ahead. Use common fill seeds 43, 44 and 45. For the predeclared MPC finalists (SOC restoration and optimized residual), repeat with raw metered PV or half-volume liquidity. The half-volume proxy floors half of each historical leg to whole 0.025 MWh lots and preserves original leg identity, mirror exclusion and consumption.
- **Physical control.** Save the all-auction point-forecast, XBID-off causal tracker's actual submissions. Reveal each submission and its contemporaneous snapshot at the original gate. Validate frozen quantities, times, prices and fees for RT1, RT2, our MPC and the ensemble MPC pair. The primary commercial comparison stays closed-loop so a controller's realized SOC can affect its next auction order.
- **Scenarios.** Use the mixed Zarr in `PER_RICCARDO`. Convert each member's coherent hourly weather trajectory to 15-minute AC production with its farm's reviewed model. Compare the mean of those 50 paths with all 50 equally weighted paths under identical prices. At auction, bids and battery actions are common across members, with instantaneous PV curtailment recourse. Adjustable nominations equal expected physical delivery. Both representations face the same €500/MWh planning loss on absolute forecast deviations. In the fixed-book MPC comparison both use the same remaining-day horizon, objective, first-quarter weight and common control decisions. Every quarter the controller solves again with the currently available issue.

## Information and settlement assumptions

Point weather issues arrive every six hours. The weather ensemble has a daily 00 UTC issue. Both use the same assumed six-hour release delay. On the scored dates DA, IDA1 and IDA2 use the previous day's 00 UTC ensemble. IDA3 uses the delivery day's 00 UTC ensemble. A 15-minute decision can legitimately see the same issue as its predecessor. Gate-specific Chronos-2 price medians are common to the PV and controller comparisons. The scenario experiment uses archived releases and coherent within-issue paths.

The price snapshots and the selected PV models were assembled retrospectively. The model artifacts are dated November 2026. Source availability timestamps for the underlying historical publications are incomplete. Treat the results as a historical comparison. Reviewed AC production includes labelled metered quarters, retrospective PV reconstructions and night-zero quarters. The metered sensitivity replaces the realized production path with the exact unfilled AC meter observation and runs the closed loop again.

The common window contains 10,368 quarters per farm. Five IDA1 days have no archived products (May 18, July 16, and August 4, 5 and 7). July 13 has no IDA3 products. The replay uses the historical session availability mask, and the preflight receipt records each omission. This mask is a retrospective assumption about participation at earlier gates. XBID matching is a price-taking liquidity proxy using earlier public award legs. Each farm is evaluated independently and can draw on the same historical market activity.

## Running and reading the study

Use the project's `bess` environment from this checkout. The default data root is the sibling `bess_pv_trading` checkout. It must contain both pinned market snapshots, reviewed model weights, canonical deterministic weather, the curated PV corpus and the XBID database. Set `--data-root` and `--ensemble` explicitly on a different machine. The study YAML also sets the output design, reconciliation tolerances, sensitivity policies and bootstrap parameters.

```bash
python scripts/run_pv_benchmark.py preflight --scope pilot
python scripts/run_pv_benchmark.py preflight --scope historical
python scripts/run_pv_benchmark.py run --scope pilot
python scripts/run_pv_benchmark.py run --scope historical
```

Preflight reads source data and writes a receipt under `outputs/pv_literature_benchmark/<scope>/`. The commands above use two workers within one farm and two solver threads per trajectory. The pilot has 59 trajectories including the eight archival cases. The main study requires the matching completed pilot and reconciled archive. A licensed Gurobi solver, space for checkpoints and daily MPC horizon partitions, and both releases of weather are needed. Use `--resume` with the same scope and output after interruption. `report --scope historical` rebuilds the tables from audited daily results.

To continue the historical run with 12 workers across farms and strategies, use the following command once the previous coordinator has released the study lock. For a fresh historical run after the pilot, omit `--resume`.

```bash
python -u scripts/run_pv_benchmark_parallel.py --resume --workers 12
```

The worker limit covers both input preparation and trajectory replays. Each replay uses two solver threads and processes its 108 days in order, carrying battery energy and accumulated fees forward. Point-input preparation unlocks the independent strategies for that farm. Fixed-book runs also wait for its audited source submissions, and ensemble cases wait for its verified ensemble cache. The launcher checks the original data and code fingerprints, validates completed audit receipts and resumes partial trajectories at their last saved checkpoint. `historical/parallel_execution.json` records the host, worker limit and active tasks. `historical/report/audit.json` records completion of the full comparison.

The report directory contains daily and monthly cash components, profit and operating metrics by farm and seed, seed-averaged policy totals, and paired policy contrasts. The main scale is €/MW of installed PV AC per day. Absolute profit, €/MWh of realized PV, imbalance and curtailment as percentages of realized PV, filled volume, final SOC energy, daily downside and synthetic-PV attribution remain available. The terminal inventory sensitivity marks the change in deliverable energy at the same farm's final-day average DA price.

The 95% intervals resample seven-day moving blocks of matched dates. Every draw retains all farms and fill seeds together. Deterministic controls enter once. The farm-average result gives each farm equal weight after normalization. Individual fill seeds and daily losses remain visible. Gate-level forecast scores include MAE, RMSE and bias, plus empirical CRPS and central 80% coverage and width for the ensemble. These scores describe forecast quality separately from the trading results.

## Implementation verification

The source preflight found 1,056 eligible gate–target price curves, 435 point-weather issues and 109 daily ensemble issues in the main window. On July 1 at farm 910 the archived weather passed through the reviewed PV model as 50 × 96 paths for DA, IDA1 and IDA2, and 50 × 48 for IDA3 after the new issue became available.

An independent read of the eight existing July ledgers reproduced all 248 archived daily profit, absolute imbalance, curtailment and filled-volume rows. The maximum absolute daily profit difference was below €0.000001. This verifies the reporting implementation against saved outputs. Running the pilot performs the separate fresh optimization and verifies its daily results before executing the new policies. [Archived daily metrics](results/xbid_farm910_july_2026_all_day_6000efc/daily_metrics.csv)
