# Continuous intraday corrections for farm 910

The July 2026 study compares DA, DA with IDA1–3, and DA with continuous NORD corrections. Each strategy carries its own battery state and binding commitments across the month. Three DA + XBID trajectories use seeds 43, 44 and 45 to sample counterparties. [July results](summary.md)

## From forecast to order

At the start of each quarter, the controller knows the battery state and the signed energy position for each delivery product. Positive energy means a sale. The current product is already closed. The adviser uses the latest eligible deterministic PV forecast to project the locked greedy action through the current quarter. From that projected state it solves the existing battery MPC over the remaining day, extending through the last eligible product when the two-hour trading window crosses midnight.

For each open quarter-hour product, let `C` be the binding position, `G` the MPC's planned net grid export, `U` the planned PV curtailment and `L` the POI export limit multiplied by 0.25 hours. All four quantities are in MWh. The signed order is

```text
recoverable PV = min(U, max(0, L − G))
signed order   = round_toward_zero(G − C + recoverable PV, 0.025 MWh)
```

A positive order sells energy for that product. A negative order buys energy back. For example, a binding sale of 0.80 MWh, planned export of 0.70 MWh and 0.04 MWh of recoverable PV give a request to buy 0.05 MWh. Each fill changes that product's binding position immediately. At delivery the greedy tracker uses curated realized PV, the actual carried battery state and the final position. Settlement values the difference between simulated grid delivery and the final position at the recorded imbalance price.

The 5 MWh / 2.5 MW battery operates between 7% and 93% SOC and shares an assumed 6.638 MW POI with the PV plant. Auction plans have a 40% midnight SOC minimum and a daily limit of two equivalent full cycles. Actual dispatch and the advisory MPC can use additional cycles. The adviser has a 50% soft terminal SOC target and penalizes absolute planned imbalance, throughput wear and grid import costs.

All arms use the curated realized PV series. Of 2,976 quarters, 1,995 have metered AC power, 930 use the curated nighttime zero and 51 use curated pvlib estimates. Forecasts use farm 910’s reviewed `four_cycle_tcn_core_029` over its full weather issue context, with the latest eligible issue at each cutoff. The TCN artifact was selected after the study month. Auction planning uses cached Chronos-2 forecasts and settlement uses the pinned GME/Terna prices. The all-auction baseline skips the July 13 IDA3 and July 16 IDA1 cancellations.

Monthly operating profit includes auction and XBID cash, imbalance settlement, fees and battery wear. The standalone farm stayed within the configured zero-fee volume tier. Ending inventory is reported separately. DA-only and DA + XBID both ended at 0.35 MWh, while the four-auction strategy finished at 2.00 MWh.

## Execution assumption

At a decision time `t`, the proxy searches accepted opposite-side NORD quarter-hour records for the same delivery product in `[max(t − 1 h, phase opening), t)`. Trading stops strictly before gate closure. On a quarter-hour decision grid the first possible delivery lead in July was 45 minutes. Candidates are sampled in uniform random order at their historical prices, up to the awarded volume. A partial fill retires the entire record. Once one historical side of a product/time/price group is used, its other side is unavailable. [GME gate-closure notice](https://www.mercatoelettrico.org/en-us/Home/NoticesandAnnouncements/NoticesandAnnouncementsME?id=7225) · [GME public-offer fields](https://www.mercatoelettrico.org/en-us/Home/Results/Electricity/MI/MI-XBID/Download/Download/MI-A1?valore=EsitiParziali2)

The archive records completed matches. Whether an equivalent order would have remained on the book at the decision time is unknown. Candidate counts are descriptive, and fill rates and profits depend on this execution assumption.

Across the 2,976 decision times, the median two-hour window contained 204 historical bids and 173 historical sell offers. Both sides occurred for the same delivery product in 17,278 of 17,640 open decision/product pairs (97.95%). The final three cutoffs had no eligible July product. Adjacent decisions reuse overlapping lookbacks, and the two historical sides can represent the same match. [Counts at every quarter-hour start](availability/by_cutoff.csv) · [Coverage by delivery lead](availability/by_lead.csv)

## Reproduce the study

The [run manifest](manifest.json) records revision `44b585281d83` for the original trajectories. Revision `d3a88848` contains the archived configuration and the reporting scripts below. The [current formulation](../../xbid_formulation.md) uses a two-hour horizon and a 6,000-cycle reference. From the checkout root, set `DATA_ROOT` to the project directory containing the curated farm data, selected TCN artifact, pinned auction and settlement snapshot, cached Chronos forecasts, and XBID catalog named in the configuration. The first command prepares and verifies inputs. The second runs all five arms with two workers and two solver threads per worker, then audits the ledgers.

```bash
python scripts/run_xbid_participation.py --data-root "$DATA_ROOT"
python scripts/run_xbid_participation.py --data-root "$DATA_ROOT" --run
python scripts/report_xbid_availability.py
```

Append `--resume` to resume a matching run. The run directory contains the input provenance, daily checkpoints, simulated requests, historical fill identities, realized dispatch and cash ledgers. The [independent audit](independent_audit.json) records the checks on the retained July results.
