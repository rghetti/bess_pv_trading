# Farm 910 · July 2026 · All-day physical planning with equal interval weights with continuous trading in NORD

The curated July series contains 1,597.75 MWh of PV generation across 2,976 quarters. Each comparison adds simulated XBID corrections to the same auction strategy. DA uses the day-ahead auction. DA + IDA1–3 also participates in all three intraday auctions. Each strategy carries its own battery state and commitments through the month.

Every future 15-minute delivery interval carries the same €500/MWh penalty for absolute forecast imbalance in the adviser, including the first interval after the locked current quarter.

With DA, XBID raised median operating profit by €3,196.54 and lowered median absolute imbalance by 94.29 MWh. With DA + IDA1–3, XBID raised median operating profit by €1,386.44 and lowered median absolute imbalance by 67.54 MWh.

| Auction strategy | Median XBID profit (€) | Change vs control (€) | Median absolute imbalance (MWh) | Change vs control (MWh) | Median curtailment (MWh) | Change vs control (MWh) |
|---|---:|---:|---:|---:|---:|---:|
| DA | 223,874.80 | +3,196.54 (+1.45%) | 56.14 | -94.29 (-62.68%) | 8.86 | -26.37 (-74.86%) |
| DA + IDA1–3 | 228,295.63 | +1,386.44 (+0.61%) | 53.86 | -67.54 (-55.64%) | 10.37 | -22.55 (-68.49%) |

Medians are calculated separately for each metric over execution seeds 43, 44 and 45. Percentage changes in this table use the corresponding no-XBID control as denominator.

## Monthly outcomes

| Strategy | Profit after wear (€) | Imbalance settlement (€) | Absolute imbalance (MWh) | Imbalance / PV | Curtailment (MWh) | Curtailment / PV |
|---|---:|---:|---:|---:|---:|---:|
| DA | 220,678.26 | -27,619.05 | 150.43 | 9.41% | 35.23 | 2.20% |
| DA + XBID 43 | 223,874.80 | -9,338.10 | 56.14 | 3.51% | 8.86 | 0.55% |
| DA + XBID 44 | 223,849.08 | -9,338.10 | 56.14 | 3.51% | 8.86 | 0.55% |
| DA + XBID 45 | 223,916.13 | -9,338.10 | 56.14 | 3.51% | 8.86 | 0.55% |
| DA + IDA1–3 | 226,909.19 | -22,141.84 | 121.40 | 7.60% | 32.92 | 2.06% |
| DA + IDA1–3 + XBID 43 | 228,295.63 | -8,829.18 | 53.86 | 3.37% | 10.37 | 0.65% |
| DA + IDA1–3 + XBID 44 | 228,316.41 | -8,828.80 | 53.85 | 3.37% | 10.37 | 0.65% |
| DA + IDA1–3 + XBID 45 | 228,268.28 | -8,837.23 | 53.87 | 3.37% | 10.37 | 0.65% |

Absolute imbalance sums the absolute difference between simulated grid delivery and the final signed position in each quarter. Operating profit includes gross auction and XBID cash, signed imbalance settlement, trading and import fees, any imbalance penalty and realized battery wear. The terminal battery inventory is shown separately.

## Battery dispatch

| Strategy | AC throughput (MWh) | Wear (€) | AC EFC | Internal EFC | Max daily AC EFC | Days above 2 AC EFC | Final SoC |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 300.80 | 1,505.74 | 30.080 | 30.046 | 1.483 | 0 | 18.9% |
| DA + XBID 43 | 287.19 | 1,437.59 | 28.719 | 28.687 | 1.455 | 0 | 18.9% |
| DA + XBID 44 | 287.19 | 1,437.59 | 28.719 | 28.687 | 1.455 | 0 | 18.9% |
| DA + XBID 45 | 287.19 | 1,437.59 | 28.719 | 28.687 | 1.455 | 0 | 18.9% |
| DA + IDA1–3 | 342.86 | 1,716.28 | 34.286 | 34.241 | 1.991 | 0 | 40.0% |
| DA + IDA1–3 + XBID 43 | 324.23 | 1,623.03 | 32.423 | 32.381 | 1.993 | 0 | 40.0% |
| DA + IDA1–3 + XBID 44 | 324.05 | 1,622.11 | 32.405 | 32.362 | 1.993 | 0 | 40.0% |
| DA + IDA1–3 + XBID 45 | 324.05 | 1,622.11 | 32.405 | 32.362 | 1.993 | 0 | 40.0% |

Realized wear costs €5.005799 per MWh of AC charge plus discharge, based on 6,000 full nominal internal cycles for the 5 MWh battery. One internal equivalent full cycle (EFC) is (AC charge × charging efficiency + AC discharge / discharging efficiency) / 10 MWh. Both efficiencies equal √0.90. The auction limit divides total AC charge plus discharge by the same 10 MWh denominator.

## Continuous execution

| Auction strategy | Seed | Requested (MWh) | Sold (MWh) | Bought (MWh) | Unfilled (MWh) | Volume filled | Gross XBID cash (€) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 43 | 219.150 | 62.875 | 129.475 | 26.800 | 87.77% | -15,119.77 |
| DA | 44 | 219.025 | 62.875 | 129.475 | 26.675 | 87.82% | -15,145.49 |
| DA | 45 | 219.150 | 62.875 | 129.475 | 26.800 | 87.77% | -15,078.44 |
| DA + IDA1–3 | 43 | 135.600 | 41.575 | 84.075 | 9.950 | 92.66% | -12,041.54 |
| DA + IDA1–3 | 44 | 135.600 | 41.575 | 84.075 | 9.950 | 92.66% | -12,022.06 |
| DA + IDA1–3 | 45 | 135.575 | 41.575 | 84.050 | 9.950 | 92.66% | -12,061.76 |

Counterparty fills for the same delivery product at a single cutoff count as one executed correction. Later signed fills accumulate on that product. A later purchase can offset an earlier sale.

| Auction strategy | Seed | Products with fills | Products filled at two or more cutoffs | Products both bought and sold across cutoffs |
|---|---:|---:|---:|---:|
| DA | 43 | 899 | 144 | 7 |
| DA | 44 | 899 | 144 | 7 |
| DA | 45 | 899 | 145 | 7 |
| DA + IDA1–3 | 43 | 506 | 107 | 3 |
| DA + IDA1–3 | 44 | 507 | 106 | 3 |
| DA + IDA1–3 | 45 | 507 | 106 | 3 |

For the 2 July 08:45 delivery product, DA + XBID seed 43 began at +0.307916 MWh, sold 0.175 MWh at 06:45, then sold 0.125 MWh at 08:00 Italian time. The signed XBID total was +0.300 MWh, giving a final commitment of +0.607916 MWh.

The adviser can trade quarter-hour delivery products starting within two hours of its decision. It requests a sale for forecast surplus or recoverable curtailed PV, and a purchase for forecast shortfall, after accounting for battery dispatch. Only filled orders change the binding position. The real-time battery controller tracks that position, and later auctions reoptimize from the resulting state. An unfilled quantity can be requested again at the next cutoff.

The physical plan starts after the locked current quarter and covers the rest of the local delivery day. If an open product within the two-hour trading window ends later, the physical plan extends through its delivery. A soft 50% inventory target is valued at the final boundary of each solved plan, including boundaries after midnight.

Auction plans have a 40% midnight minimum and a daily limit of two AC EFC. The advisory target is a planning cost and does not enter realized profit.

| Auction strategy | Seed | Solved plans | Valued inventory targets | Horizon ends at next midnight | Horizon ends after next midnight |
|---|---:|---:|---:|---:|---:|
| DA | 43 | 2,973 | 2,973 | 2,793 | 180 |
| DA | 44 | 2,973 | 2,973 | 2,793 | 180 |
| DA | 45 | 2,973 | 2,973 | 2,793 | 180 |
| DA + IDA1–3 | 43 | 2,973 | 2,973 | 2,793 | 180 |
| DA + IDA1–3 | 44 | 2,973 | 2,973 | 2,793 | 180 |
| DA + IDA1–3 | 45 | 2,973 | 2,973 | 2,793 | 180 |

IDA2 can supply an incremental IDA3 position forecast while IDA3 is still open for submission. The following counts cover attempted four-auction advisory horizons. A product can appear at several decisions. Only the subset inside the commercial window and open XBID session is directly tradable.

| Seed | Decisions with IDA3 forecast | Product observations | Distinct delivery products | Maximum gross forecast in one decision (MWh) | Tradable observations |
|---:|---:|---:|---:|---:|---:|
| 43 | 1,170 | 56,160 | 1,440 | 75.712 | 0 |
| 44 | 1,170 | 56,160 | 1,440 | 75.712 | 0 |
| 45 | 1,170 | 56,160 | 1,440 | 75.712 | 0 |

DA + XBID 43, 44, 45 had 2,973 optimal plans per seed and 3 cutoffs with no open scored product. Those cutoffs fell on 31 July at 23:15, 23:30, 23:45 Italian time.

DA + IDA1–3 + XBID 43, 44, 45 had 2,973 optimal plans per seed and 3 cutoffs with no open scored product. Those cutoffs fell on 31 July at 23:15, 23:30, 23:45 Italian time.

## Equal interval weights compared with K25

The all-day horizon, 50% soft inventory target at its endpoint, 6,000-cycle wear calibration, two-hour trading window and frozen inputs are shared. The equal-weight adviser values absolute forecast imbalance at €500/MWh in every future delivery interval. K25 charges €12,500/MWh in the first modeled interval, immediately after the locked current quarter, and €500/MWh in every later interval. These penalties guide planning and do not enter realized cash.

| Auction strategy with XBID | K25 median profit (€) | Equal weight median profit (€) | Profit change (€) | K25 median absolute imbalance (MWh) | Equal weight median absolute imbalance (MWh) | Imbalance change (MWh) | Curtailment change (MWh) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 223,890.84 | 223,874.80 | -16.04 | 54.78 | 56.14 | +1.36 | -0.06 |
| DA + IDA1–3 | 228,528.49 | 228,295.63 | -232.86 | 56.01 | 53.86 | -2.15 | +0.43 |

Equal weight minus K25 for each execution seed is shown below.

| Auction strategy with XBID | Seed | Profit change (€) | Absolute imbalance change (MWh) | Curtailment change (MWh) | Throughput change (MWh) |
|---|---:|---:|---:|---:|---:|
| DA | 43 | -16.04 | +1.363 | -0.057 | -0.974 |
| DA | 44 | +6.35 | +1.363 | -0.057 | -0.974 |
| DA | 45 | -1.70 | +1.363 | -0.057 | -0.974 |
| DA + IDA1–3 | 43 | -232.86 | -2.152 | +0.425 | -1.267 |
| DA + IDA1–3 | 44 | -253.89 | -2.063 | +0.425 | -1.478 |
| DA + IDA1–3 | 45 | -236.64 | -2.139 | +0.425 | -1.499 |

The two auction-only controls reproduced the same profit, absolute imbalance and curtailment in both runs.

Table changes are differences between the two sets of three-seed medians. The CSVs give Equal weight minus K25 by strategy and individual seed.

[Monthly paired reference differences](cross_weight_monthly_deltas.csv) · [Daily paired reference differences](cross_weight_daily_deltas.csv)

## Historical inputs and interpretation

Curated PV uses 1,995 metered quarters, 930 nighttime zeros and 51 modeled quarters. Decisions use the latest released deterministic weather issue and reviewed farm PV model. Auction decisions use gate-specific Chronos-2 median forecasts. The PV model and feature selection were prepared retrospectively. Market inputs use stored revisions and assumed publication timing. GME supplies auction clearing prices and Terna supplies imbalance settlement. The four-auction paths follow the recorded July 13 IDA3 and July 16 IDA1 cancellations.

The fill proxy draws accepted opposite-side award legs from the preceding hour of the open session for the same NORD product. A selected leg is retired after its first use, including any unused volume. Historical awards provide a reference for transaction prices and sizes. Live order availability, queue priority, bid–ask depth and price impact are unobserved. The three seeds describe sensitivity to this fill proxy in one realized month.

The original all-day July replay used the same horizon and terminal inventory rule with a higher wear coefficient and a higher first-interval imbalance weight.

The final run manifest records 8 workers with 2 solver threads per worker. The provenance record gives the raw audit paths, source revisions and file hashes for both matched comparisons.

[Monthly metrics](monthly_metrics.csv) · [Daily metrics](daily_metrics.csv) · [Monthly paired differences](paired_monthly_deltas.csv) · [Daily paired differences](paired_daily_deltas.csv) · [Seed ranges](seed_summary.csv)

[DA daily comparison](da_comparison.png) · [Four-auction daily comparison](four_auction_comparison.png) · [Provenance](provenance.json) · [DA comparison audit](da_audit.json) · [Four-auction comparison audit](four_auction_audit.json)
