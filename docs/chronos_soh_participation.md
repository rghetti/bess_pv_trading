# Chronos-2 price forecasts and shrinking-SOH participation replay

This workflow prepares forecasts and four independent farm participation studies for delivery days **1 October 2025 through 28 August 2026 inclusive**. The end leaves room for the selected PV models' complete 48-hour issue contexts. The workflow is prepared on branch `feature/chronos-linear-soh-participation`, which starts from `feature/ida3-next-day-planning` and retains its `linear_soh` implementation. It also uses the current Chronos-2 scripts and dedicated configuration on the main working checkout's `feature/realtime-economic-mpc` branch. Both checkouts, the locally cached model environments, snapshots, database and PV artifacts are required; large ignored inputs are not supplied by Git.

## Run and restart

Start this in tmux from the study worktree. It starts historical inference and optimization; the preparation itself has not run the study.

```bash
cd /home/rghetti/bess_pv_trading/outputs/worktrees/chronos-linear-soh
/home/rghetti/miniforge3/envs/bess/bin/python scripts/run_chronos_soh_pipeline.py \
  --data-root /home/rghetti/bess_pv_trading --run-id chronos_soh_202510_202608 \
  --workers 17 --threads-per-solve 2 --prepare-workers 5 --report-workers 5 \
  --devices cuda:0 --batch-size 6
```

The launcher uses the existing Chronos environment in `outputs/zero_shot_envs/chronos`, the pinned checkpoint already in the local Hugging Face cache, and never installs packages. It sets native-library threads to one and, unless already set, uses `~/gurobi.lic` as `GRB_LICENSE_FILE` if that file exists. Gurobi uses two threads per solve. GPU identifiers are relative to `CUDA_VISIBLE_DEVICES`; select devices appropriate to the allocation. Each requested GPU runs an independent worker serving ten gate/target inference jobs; add eligible devices after checking shared-machine usage. A forecast worker's restart identity includes its device and batch size: keep those settings unchanged when resuming its existing checkpoints.

The stages are:

1. Prepare the gate-specific Chronos requests, run inference and produce price-forecast reports. Completed daily predictions are checkpointed. The pinned price-history input is `outputs/zero_shot_price_inputs/merged` and the new NORD covariate snapshot is `outputs/chronos_soh_oct2025_aug2026/inputs/nord_snapshot`.
2. Validate every request and prediction checksum and atomically create `outputs/chronos_soh_oct2025_aug2026/prices/chronos_forecasts.duckdb`. The database contains the median and nine quantiles, product UTC timestamp, delivery day, issue gate/time and request/model identities, but no realized price labels. An existing export is reused only after file and checkpoint verification.
3. Pin a separate replay catalog from `data/api/market.duckdb` for actual GME auction prices and TERNA imbalance prices. If a downloader holds the database write lock, the command prints a message and waits; it does not stop the downloader. The source is copied while a read lock excludes a concurrent writer; only the copy is checkpointed. The copy is checksummed and remains unchanged on restart. It may represent a later database state than the NORD feature snapshot; both sources are recorded.
4. Preflight each farm's complete data and gate forecasts once. As soon as a farm is prepared, its cases enter one shared process queue. The `--workers` value caps preparation/replay processes in total; one prepared cache per farm is shared via temporary local files and removed after the workers exit. The default is 17 workers, and you may increase it with `--workers`. The pool cannot fill all slots before enough farm cases have become ready. The 40 trajectories retain independent physical, SOC, health, fee and market states. After each case, an independent audit rereads the saved ledger and dispatch to check trade cash, publication order, daily revenue, SOC continuity, imbalance settlement and net profit.

To inspect the replay plan without launching it:

```bash
/home/rghetti/miniforge3/envs/bess/bin/python scripts/run_chronos_soh_participation.py \
  --data-root /home/rghetti/bess_pv_trading --run-id chronos_soh_202510_202608
```

If interrupted **after the replay directory has been created**, rerun the same pipeline command with `--resume`. It verifies the price checkpoints and frozen market and forecast databases, re-prepares farm caches, validates replay source code and completed trajectories against their configuration and input fingerprints, and resumes incomplete replay checkpoints. If interrupted while only preparing or forecasting, before the replay directory exists, rerun without `--resume`. Changing workers on replay restart is allowed; changing the model batch size or assigned inference devices invalidates the affected inference checkpoint identity. A failed or partial run is reported as such; it is not treated as a completed comparison.

## Forecast information and study cases

The frozen Chronos-2 checkpoint uses a direct price target for each auction, the preceding 28 calendar days of the target's prices, and gate-aligned NORD covariates. It does not include a spread target, calendar features, offshore wind, French or Swiss features. Historical cancellations retain their time positions as masked missing price values rather than removing following days. The inputs use actual load, solar and onshore wind where assumed available, backfilled by the corresponding forecast where available; gas and river/reservoir hydro are past-only. Small residual gaps are interpolated under the existing policy and unresolved values are zero-filled. Load and permitted generation forecasts are supplied over the horizon when the approved gate rules permit them. Source revisions are the latest available when the feature snapshot was pinned, so their original publication vintage is not guaranteed.

There are ten gate/target combinations:

| Decision gate | Price forecasts |
| --- | --- |
| DA | DA, IDA1, IDA2, IDA3 |
| IDA1 | IDA1, IDA2, IDA3 |
| IDA2 | IDA2, IDA3 |
| IDA3 | IDA3 |

Each lookup requires a forecast issued at the replay decision cutoff and the exact UTC product timestamps; an earlier forecast is not silently substituted. The replay uses the median as its single deterministic price path; quantiles are retained in the database but are not interpreted as independent scenarios. DA, IDA1, IDA2 and IDA3 submissions occur at 11:45, 14:45, 21:45 on D-1 and 09:45 on D, local time. These are 15 minutes before the configured gates and match the forecasting input cutoffs. Previously cleared prices replace forecasts only after their configured publication event. Submitted quantities remain binding, and actual auction cash is booked at publication; actual imbalance prices are used in the realized settlement ledger, not in forecast decisions.

For each farm, the queue runs all eight subsets containing DA, one all-auction `current_auction_only` sequential reference, and one all-auction perfect-PV **and perfect-price** reference. The other nine cases use Chronos prices and the latest eligible selected deterministic PV model at each cutoff. The perfect reference also reoptimizes at auction gates. Forecast objectives and realized cash remain distinct.

The chosen PV bundles are the validation-selected four-cycle BiGRU models for farms 1 and 345 and TCN models for farms 901 and 910. They use forecast GHI and complete 48-hour issue contexts; the latest cycle available with the configured six-hour lag is used. The monthly nighttime zero policy applies before use. Realized PV uses reviewed curated AC targets, with the configured historical-GHI pvlib replacement for remaining excluded daylight intervals; such replacements are counterfactual, not metered production. These PV artifacts were selected later than the replay period and parts of their training period overlap it.

The battery uses the branch's linear throughput/cumulative-health formulation: daily committed available capacity shrinks with calendar and cycle aging, and degradation is valued with the configured replacement-cost calibration. The calibration is illustrative, not a manufacturer guarantee. Each solve has a 60-second limit and a relative MIP gap of 0.0001; the daily cycling cap is 2 equivalent full cycles. Starting and daily terminal SOC are 50% of available capacity. Other asset limits and solver options are in `configs/research/chronos_soh_participation.yaml` and the included standard configuration.

## Cancellations and limitations

The pinned auction-history snapshot contains complete DA curves on all 332 delivery days. It has 10 absent IDA1 curves, three absent IDA2 curves and three absent IDA3 curves, each associated with a recorded cancellation notice. The existing replay excludes an auction with no products only when its cached source documents a cancellation; it rejects undocumented missing curves and partial curves. This exclusion is **retrospective**: the current optimization does not model the moment a previously expected auction becomes cancelled, so it can know from the start that a cancelled future opportunity is absent. Forecast input preparation likewise omits the cancelled target day. Later auctions still have their own separate forecasts. Do not describe those cancellation days as fully causal.

The live market catalog was locked by an active downloader during preparation, so complete GME/TERNA replay-catalog coverage and the full-period farm preflight could not yet be checked. The launcher checks both before solving. Chronos was released during the replay period and the model's pretraining data overlap is not fully known; the study is retrospective and does not prove that every model and source vintage could have been deployed on the historical date. Physical forecasts are single deterministic paths, not ensembles.

## Outputs

- Chronos requests, checkpointed predictions, model identities and gate comparisons: `outputs/chronos_soh_oct2025_aug2026/price_forecast_runs/`.
- Forecast database and checksum manifest: `outputs/chronos_soh_oct2025_aug2026/prices/`.
- Frozen covariates and replay catalog with manifests: `outputs/chronos_soh_oct2025_aug2026/inputs/`.
- Per-farm forecasts, ledgers and independent audit JSON, SOH, solver diagnostics, daily results and plots: `outputs/chronos_soh_oct2025_aug2026/participation/<run-id>/farm_<id>/`.
- Cross-farm realized cash, auction revenue, imbalance cash and magnitude, curtailment, estimated degradation and final SOH: `summary.csv` and `summary.md` under that run ID. The root manifest records preflight and case failures as well as completion.

The full-period historical inference and all 40 optimization trajectories remain to be run by the user. Partial checkpoints and the earlier pilot are not results for this study.
