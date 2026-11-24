# Farm 910 annual XBID benchmark

![Annual comparison](annual_comparison.png)

The figure shows three completed, independently audited continuous annual replays for 1 October 2025 through 30 September 2026. The source is `outputs/xbid_research/annual_benchmark_910_345/farm_910/audited_comparison.csv`, with one audit under each arm's `runs/` directory. Each annual replay carries battery state of charge across the 365 delivery days.

Absolute imbalance is a percentage of the 10,478.98 MWh of realized PV production before curtailment. Net profit is normalized by 6.638 MW AC of installed PV and includes the additional €0.10/MWh XBID surcharge. The USI algorithm is the stepped-auction intrinsic arm with a 30% forecast-imbalance reduction requirement when selecting a plan; this is not a guaranteed realized reduction. The multi auction participant is the four-auction arm without XBID, and DA + XBID uses the greedy XBID controller.

The USI arm uses an enhanced day-ahead price forecast overlay and stepped auction decisions, while the other arms use the original annual forecast inputs. The USI arm also uses a different terminal inventory penalty and finishes at 7.52% state of charge, whereas the other two arms finish at 50%. Results therefore reflect these combined differences as well as the XBID policies. The USI replay restricts XBID trades to products starting within two hours of each decision, while its physical planning horizon extends further.

To recreate the figure from the completed local outputs:

```bash
/home/rghetti/miniforge3/envs/bess/bin/python scripts/plot_xbid_annual_benchmark.py \
  --farm-dir outputs/xbid_research/annual_benchmark_910_345/farm_910 \
  --output docs/results/farm910_annual_benchmark/annual_comparison.png
```
