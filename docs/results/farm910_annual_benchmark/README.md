# Farm 910 annual XBID benchmark

![Annual comparison](annual_comparison.png)

The figure shows the seven completed, independently audited continuous annual replays for 1 October 2025 through 30 September 2026. The source is `outputs/xbid_research/annual_benchmark_910_345/farm_910/audited_comparison.csv`, with one audit under each arm's `runs/` directory. Each annual replay carries battery state of charge across the 365 delivery days.

Curtailment and absolute imbalance are percentages of the 10,478.98 MWh of realized PV production before curtailment. Net profit is normalized by 6.638 MW AC of installed PV and includes the additional €0.10/MWh XBID surcharge. The 10% and 30% labels refer to the required reduction in forecast imbalance when the intrinsic trader selects a plan; they are not guaranteed realized reductions.

The stepped intrinsic arms use an enhanced day-ahead price forecast overlay and stepped auction decisions, while the other arms use the original annual forecast inputs. The intrinsic arms also use a different terminal inventory penalty and finish near 7% state of charge, whereas the other arms finish at 50%. Results therefore reflect these combined differences as well as the XBID policies.

To recreate the figure from the completed local outputs:

```bash
/home/rghetti/miniforge3/envs/bess/bin/python scripts/plot_xbid_annual_benchmark.py \
  --farm-dir outputs/xbid_research/annual_benchmark_910_345/farm_910 \
  --output docs/results/farm910_annual_benchmark/annual_comparison.png
```
