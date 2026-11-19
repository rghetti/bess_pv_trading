# Run the four-farm K25 XBID study

The common historical inputs currently cover **1 January through 17 August 2026 inclusive**, or 229 Italian delivery days and 21,980 quarters per farm. The saved Chronos-2 auction forecasts end on 17 August. With the snapshots inspected on 19 November, a run through 31 December stops at the coverage check before solving any trajectories.

## Launch in tmux

Open a session with `tmux new -s xbid-k25`. Paste the following in that shell. Adjust `WORKERS` to the total number of simultaneous trajectory workers available to the study. Each active solver can use up to two threads.

```bash
cd /home/rghetti/bess_pv_trading_xbid
WORKERS=8
END=2026-08-17
PYTHONPATH=src /home/rghetti/miniforge3/envs/bess/bin/python -u scripts/run_xbid_multifarm.py \
  --config configs/research/xbid_multifarm_k25.yaml \
  --data-root /home/rghetti/bess_pv_trading --farms 1 345 901 910 \
  --start 2026-01-01 --end "$END" --workers "$WORKERS" --threads-per-solve 2 \
  --output "outputs/xbid_multifarm/k25_2026-01-01_${END}" --run --resume
```

The same command resumes an interruption from the saved checkpoints. The batch manifest is `outputs/xbid_multifarm/k25_2026-01-01_<END>/manifest.json`. Each `farm_<id>/runs/` directory contains that farm's eight trajectory ledgers. When all trajectories have finished, `report/summary.md` under the batch directory gives profit, imbalance and curtailment changes against each matched control. The accompanying CSVs include battery throughput, wear and equivalent full cycles by farm and period. To inspect basic coverage only, omit `--run --resume`. To prepare forecasts and verify inputs without optimizing, replace `--run` with `--preflight`.

For the **full calendar year**, use `END=2026-12-31` in the same block after the required inputs cover the year. The end date in the output path keeps the two studies independent. If updated snapshots live at new paths, set those paths in a copy of the study YAML and pass it with `--config`. The required data include the gate-specific Chronos forecast database and checksum sidecar, pinned GME and Terna market snapshot and sidecar, NORD XBID source archives, four-cycle weather forecasts with their issue context, and the curated PV views and manifests. In the current snapshots, XBID source dates and curated PV end in August and settlement ends in September. The annual configuration applies the study's auction clocks through December. [Annual configuration](../configs/research/xbid_multifarm_k25.yaml) · [GME session timetable](https://gme.mercatoelettrico.org/Portals/0/Documents/en-US/20260113DTF03rev14MPE_en.pdf)

For the supported dates, the common inputs cover all 2,248 required combinations of auction decision, forecast target and delivery day. Eleven intraday auction sessions have no published products and are skipped under the July study's cancellation policy. The spring clock change contributes 92 quarter-hours on 29 March.

## What runs

Each farm runs DA and DA + IDA1–3, each with a no-XBID control and three XBID execution seeds (43, 44, 45). This gives **32 continuous trajectories**. Each starts at 50% SOC, then carries its own battery state, commitments and financial ledger across delivery days. Farm-specific neural PV models, capacities and grid limits come from the selected farm's configuration. As in July, neural model selection is retrospective.

The adviser uses all-day physical planning, a two-hour XBID trading window and a soft 50% SOC target at the final modeled boundary. The current quarter is projected using forecast PV. The first following quarter costs €12,500/MWh of predicted absolute imbalance and later quarters cost €500/MWh. The actual quarter is dispatched by the greedy tracker. Wear uses the 6,000-cycle calibration. Chronos-2 supplies auction forecasts. Simulated XBID executions pay the prices of the sampled historical award legs. [Mathematical formulation](xbid_formulation.md) · [July comparison of K25 and equal weights](results/xbid_farm910_july_2026_all_day_6000efc_equal_weight/summary.md)
