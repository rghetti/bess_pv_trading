# Farm 910 · July 2026 · All-day physical planning with continuous trading in NORD

The curated July series contains 1,597.75 MWh of PV generation across 2,976 quarters. Each comparison adds simulated XBID corrections to the same auction strategy. DA uses the day-ahead auction. DA + IDA1–3 also participates in all three intraday auctions. Each strategy carries its own battery state and commitments through the month.

With DA, XBID raised median operating profit by €3,212.58 and lowered median absolute imbalance by 95.65 MWh. With DA + IDA1–3, XBID raised median operating profit by €1,619.30 and lowered median absolute imbalance by 65.39 MWh.

| Auction strategy | Median XBID profit (€) | Change vs control (€) | Median absolute imbalance (MWh) | Change vs control (MWh) | Median curtailment (MWh) | Change vs control (MWh) |
|---|---:|---:|---:|---:|---:|---:|
| DA | 223,890.84 | +3,212.58 (+1.46%) | 54.78 | -95.65 (-63.59%) | 8.91 | -26.31 (-74.70%) |
| DA + IDA1–3 | 228,528.49 | +1,619.30 (+0.71%) | 56.01 | -65.39 (-53.86%) | 9.95 | -22.97 (-69.78%) |

Medians are calculated separately for each metric over execution seeds 43, 44 and 45. Percentage changes in this table use the corresponding no-XBID control as denominator.

## Monthly outcomes

| Strategy | Profit after wear (€) | Imbalance settlement (€) | Absolute imbalance (MWh) | Imbalance / PV | Curtailment (MWh) | Curtailment / PV |
|---|---:|---:|---:|---:|---:|---:|
| DA | 220,678.26 | -27,619.05 | 150.43 | 9.41% | 35.23 | 2.20% |
| DA + XBID 43 | 223,890.84 | -9,089.17 | 54.78 | 3.43% | 8.91 | 0.56% |
| DA + XBID 44 | 223,842.73 | -9,089.17 | 54.78 | 3.43% | 8.91 | 0.56% |
| DA + XBID 45 | 223,917.83 | -9,089.17 | 54.78 | 3.43% | 8.91 | 0.56% |
| DA + IDA1–3 | 226,909.19 | -22,141.84 | 121.40 | 7.60% | 32.92 | 2.06% |
| DA + IDA1–3 + XBID 43 | 228,528.49 | -9,126.17 | 56.01 | 3.51% | 9.95 | 0.62% |
| DA + IDA1–3 + XBID 44 | 228,570.30 | -9,116.19 | 55.91 | 3.50% | 9.95 | 0.62% |
| DA + IDA1–3 + XBID 45 | 228,504.93 | -9,126.81 | 56.01 | 3.51% | 9.95 | 0.62% |

Absolute imbalance sums the absolute difference between simulated grid delivery and the final signed position in each quarter. Operating profit includes gross auction and XBID cash, signed imbalance settlement, trading and import fees, any imbalance penalty and realized battery wear. The terminal battery inventory is shown separately.

## Battery dispatch

| Strategy | AC throughput (MWh) | Wear (€) | AC EFC | Internal EFC | Max daily AC EFC | Days above 2 AC EFC | Final SoC |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 300.80 | 1,505.74 | 30.080 | 30.046 | 1.483 | 0 | 18.9% |
| DA + XBID 43 | 288.16 | 1,442.47 | 28.816 | 28.784 | 1.493 | 0 | 18.9% |
| DA + XBID 44 | 288.16 | 1,442.47 | 28.816 | 28.784 | 1.493 | 0 | 18.9% |
| DA + XBID 45 | 288.16 | 1,442.47 | 28.816 | 28.784 | 1.493 | 0 | 18.9% |
| DA + IDA1–3 | 342.86 | 1,716.28 | 34.286 | 34.241 | 1.991 | 0 | 40.0% |
| DA + IDA1–3 + XBID 43 | 325.50 | 1,629.37 | 32.550 | 32.507 | 1.992 | 0 | 40.0% |
| DA + IDA1–3 + XBID 44 | 325.52 | 1,629.50 | 32.552 | 32.510 | 1.992 | 0 | 40.0% |
| DA + IDA1–3 + XBID 45 | 325.54 | 1,629.61 | 32.554 | 32.512 | 1.992 | 0 | 40.0% |

Realized wear costs €5.005799 per MWh of AC charge plus discharge, based on 6,000 full nominal internal cycles for the 5 MWh battery. One internal equivalent full cycle (EFC) is (AC charge × charging efficiency + AC discharge / discharging efficiency) / 10 MWh. Both efficiencies equal √0.90. The auction limit divides total AC charge plus discharge by the same 10 MWh denominator.

## Continuous execution

| Auction strategy | Seed | Requested (MWh) | Sold (MWh) | Bought (MWh) | Unfilled (MWh) | Volume filled | Gross XBID cash (€) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 43 | 220.625 | 61.725 | 129.825 | 29.075 | 86.82% | -15,352.52 |
| DA | 44 | 220.625 | 61.725 | 129.825 | 29.075 | 86.82% | -15,400.63 |
| DA | 45 | 220.625 | 61.725 | 129.825 | 29.075 | 86.82% | -15,325.53 |
| DA + IDA1–3 | 43 | 134.400 | 41.950 | 80.625 | 11.825 | 91.20% | -11,308.75 |
| DA + IDA1–3 | 44 | 134.150 | 41.850 | 80.625 | 11.675 | 91.30% | -11,276.78 |
| DA + IDA1–3 | 45 | 134.425 | 41.925 | 80.600 | 11.900 | 91.15% | -11,331.42 |

Counterparty fills for the same delivery product at a single cutoff count as one executed correction. Later signed fills accumulate on that product. A later purchase can offset an earlier sale.

| Auction strategy | Seed | Products with fills | Products filled at two or more cutoffs | Products both bought and sold across cutoffs |
|---|---:|---:|---:|---:|
| DA | 43 | 896 | 141 | 1 |
| DA | 44 | 896 | 141 | 1 |
| DA | 45 | 896 | 141 | 1 |
| DA + IDA1–3 | 43 | 510 | 106 | 0 |
| DA + IDA1–3 | 44 | 510 | 106 | 0 |
| DA + IDA1–3 | 45 | 510 | 104 | 0 |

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

## Same-wear comparison with the two-hour physical plan

Both runs use the same 6,000-cycle wear calibration, commercial trading window, PV and market inputs. The all-day adviser extends physical look-ahead and moves the soft inventory target to each plan’s final boundary. The differences measure the joint effect of those changes. Each row compares the same auction access and execution seeds.

The two forecasts used the same weather issues at all 2,979 cutoffs. The weather and PV values matched exactly on 39,032 shared cutoff–delivery rows. The all-day preparation included 115,216 extra rows for its longer horizon.

| Auction strategy with XBID | Two-hour median profit (€) | All-day median profit (€) | Profit change (€) | Two-hour median absolute imbalance (MWh) | All-day median absolute imbalance (MWh) | Imbalance change (MWh) | Curtailment change (MWh) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 222,290.64 | 223,890.84 | +1,600.20 | 118.20 | 54.78 | -63.42 | +4.05 |
| DA + IDA1–3 | 226,540.26 | 228,528.49 | +1,988.22 | 118.77 | 56.01 | -62.76 | +4.59 |

The two auction-only controls reproduced the same profit, absolute imbalance and curtailment in both runs.

Table changes are differences between the two sets of three-seed medians. The CSVs give the all-day result minus the two-hour result for each individual strategy and seed.

[Monthly cross-horizon differences](cross_horizon_monthly_deltas.csv) · [Daily cross-horizon differences](cross_horizon_daily_deltas.csv)

## Historical inputs and interpretation

Curated PV uses 1,995 metered quarters, 930 nighttime zeros and 51 modeled quarters. Decisions use the latest released deterministic weather issue and reviewed farm PV model. Auction decisions use gate-specific Chronos-2 median forecasts. The PV model and feature selection were prepared retrospectively. Market inputs use stored revisions and assumed publication timing. GME supplies auction clearing prices and Terna supplies imbalance settlement. The four-auction paths follow the recorded July 13 IDA3 and July 16 IDA1 cancellations.

The fill proxy draws accepted opposite-side award legs from the preceding hour of the open session for the same NORD product. A selected leg is retired after its first use, including any unused volume. Historical awards provide a reference for transaction prices and sizes. Live order availability, queue priority, bid–ask depth and price impact are unobserved. The three seeds describe sensitivity to this fill proxy in one realized month.

The original all-day July replay used the same horizon and terminal inventory rule with a higher wear coefficient.

The final run manifest records 8 workers with 2 solver threads per worker. The provenance record gives the raw audit paths, source revisions and file hashes for both matched comparisons.

[Monthly metrics](monthly_metrics.csv) · [Daily metrics](daily_metrics.csv) · [Monthly paired differences](paired_monthly_deltas.csv) · [Daily paired differences](paired_daily_deltas.csv) · [Seed ranges](seed_summary.csv)

[DA daily comparison](da_comparison.png) · [Four-auction daily comparison](four_auction_comparison.png) · [Provenance](provenance.json) · [DA comparison audit](da_audit.json) · [Four-auction comparison audit](four_auction_audit.json)
