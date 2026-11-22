# DA and IDA1 price-contingent bids with continuous intraday trading

The replay covers farms 1, 345, 901 and 910 in NORD from January 1 through September 30, 2026. These are the dates shared by the pinned GME auctions, Terna settlement, Chronos-2 export, reviewed PV and quarter-hour XBID award archive. The PV forecast uses the latest eligible deterministic weather issue. From September 29 at 14:00 Italian time it retains the September 29 00:00 UTC issue because newer weather issues lack the complete 48-hour sequence required by the neural models. Forecast model selection and the curated production paths are retrospective. [Source inventory](../../bess_pv_trading_xbid_assets/docs/xbid_k25_annual.md)

All policies submit price-contingent steps at DA and IDA1 with hard SOC constraints. Each of those gates uses 32 correlated Chronos-2 price paths based on its archived quantiles. The kernel is fitted on matched October–December 2025 forecast errors. Later auction prices enter as eligible Chronos-2 medians, and IDA2 and IDA3 submit signed quantities. The simulation books actual awards and settlement once. The GME technical minimum for DA changes to −€600/MWh from May 29 delivery. [GME notice](https://gme.mercatoelettrico.org/Home/MediaGME/ArchivioNews?id=7484)

| Arm | Continuous intraday decisions |
|---|---|
| Auction only | Deliver the booked auction position with the common grid tracker. |
| K25 | Size corrections from the deterministic residual adviser with the annual study's 25× first-interval weight, two-hour trading window and remainder-of-day battery planning. |
| Rolling intrinsic | Solve a backward SOC recursion over all currently open products in the current and next delivery day, including any intervening closed products in the battery trajectory. The recursion uses the current proxy price ladders, integer lots, PV and the inherited portfolio. It preserves forecast physical backing relative to doing nothing, charges wear and fees, and values retained inventory. The controller re-solves at each quarter-hour cutoff. [Schaurecker et al.](https://arxiv.org/abs/2504.06932) |
| PV reservation price | Size corrections toward the updating deterministic PV forecast and evaluate each incremental lot against the value of waiting or letting the battery track the commitment. The alternative uses only colocated PV, BESS and the connection. Issued Chronos-2 q20, q50 and q80 auction prices provide opportunity-value proxies for remaining commitments and inventory, while actual Terna prices determine realized settlement. [Finnah and Gönsch](https://doi.org/10.1016/j.ijpe.2021.108155) |

Every XBID arm matches best prices first against the same historical award source, with its own consumption state. A counterparty leg must belong to the exact product and open session and have printed strictly before the cutoff, within the preceding hour. Eligible quantity falls linearly to zero over 60 minutes and is rounded down to whole 0.025 MWh lots. A touched leg is retired and opposing mirror legs are suppressed. This is a trade-print proxy for immediately available liquidity. It can contain price levels from different times that would have crossed in a live order book.

The launcher prepares one checked input cache per farm and queues 16 independent trajectories with eight workers and up to two Gurobi threads each. Within each trajectory dates remain sequential. The replay writes per-arm logs, midnight checkpoints, offers, fills, dispatch and ledger audits. `audited_totals.csv`, `paired_totals.csv`, and `paired_daily.csv` compare runs that have passed the audit. Compare each alternative against both its auction-only trajectory and its K25 trajectory using the same delivery dates.

```bash
/home/rghetti/miniforge3/envs/bess/bin/python -uEs scripts/run_da_ida1_xbid_2026.py \
  --data-root /home/rghetti/bess_pv_trading \
  --output outputs/da_ida1_xbid_2026 --workers 8 --threads-per-solve 2
```

Repeat the command to resume from the latest matching midnight checkpoints. The launcher verifies the pinned inputs, prepared caches, and replay code before resuming.
