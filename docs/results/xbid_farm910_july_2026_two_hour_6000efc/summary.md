# Farm 910 · July 2026 · Continuous trading in NORD

The curated July series contains 1,597.75 MWh of PV generation across 2,976 quarters. Each comparison adds simulated XBID corrections to the same auction strategy. DA uses the day-ahead auction. DA + IDA1–3 also participates in all three intraday auctions. Each strategy carries its own battery state and commitments through the month.

With DA, XBID raised median operating profit by €1,612.39 and lowered median absolute imbalance by 32.23 MWh. With DA + IDA1–3, XBID lowered median operating profit by €368.93 and lowered median absolute imbalance by 2.63 MWh.

| Auction strategy | Median XBID profit (€) | Change vs control (€) | Median absolute imbalance (MWh) | Change vs control (MWh) | Median curtailment (MWh) | Change vs control (MWh) |
|---|---:|---:|---:|---:|---:|---:|
| DA | 222,290.64 | +1,612.39 (+0.73%) | 118.20 | -32.23 (-21.43%) | 4.86 | -30.36 (-86.20%) |
| DA + IDA1–3 | 226,540.26 | -368.93 (-0.16%) | 118.77 | -2.63 (-2.17%) | 5.36 | -27.57 (-83.72%) |

Medians are calculated separately for each metric over execution seeds 43, 44 and 45. Percentage changes in this table use the corresponding no-XBID control as denominator.

## Monthly outcomes

| Strategy | Profit after wear (€) | Imbalance settlement (€) | Absolute imbalance (MWh) | Imbalance / PV | Curtailment (MWh) | Curtailment / PV |
|---|---:|---:|---:|---:|---:|---:|
| DA | 220,678.26 | -27,619.05 | 150.43 | 9.41% | 35.23 | 2.20% |
| DA + XBID 43 | 222,215.83 | -19,349.65 | 118.20 | 7.40% | 4.86 | 0.30% |
| DA + XBID 44 | 222,290.64 | -19,349.65 | 118.20 | 7.40% | 4.86 | 0.30% |
| DA + XBID 45 | 222,328.21 | -19,349.65 | 118.20 | 7.40% | 4.86 | 0.30% |
| DA + IDA1–3 | 226,909.19 | -22,141.84 | 121.40 | 7.60% | 32.92 | 2.06% |
| DA + IDA1–3 + XBID 43 | 226,439.13 | -19,231.08 | 118.77 | 7.43% | 5.36 | 0.34% |
| DA + IDA1–3 + XBID 44 | 226,548.37 | -19,231.08 | 118.77 | 7.43% | 5.36 | 0.34% |
| DA + IDA1–3 + XBID 45 | 226,540.26 | -19,231.08 | 118.77 | 7.43% | 5.36 | 0.34% |

Absolute imbalance sums the absolute difference between simulated grid delivery and the final signed position in each quarter. Operating profit includes gross auction and XBID cash, signed imbalance settlement, trading and import fees, any imbalance penalty and realized battery wear. The terminal battery inventory is shown separately.

## Battery dispatch

| Strategy | AC throughput (MWh) | Wear (€) | AC EFC | Internal EFC | Max daily AC EFC | Days above 2 AC EFC | Final SoC |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 300.80 | 1,505.74 | 30.080 | 30.046 | 1.483 | 0 | 18.9% |
| DA + XBID 43 | 145.37 | 727.70 | 14.537 | 14.525 | 1.189 | 0 | 18.9% |
| DA + XBID 44 | 145.37 | 727.70 | 14.537 | 14.525 | 1.189 | 0 | 18.9% |
| DA + XBID 45 | 145.37 | 727.70 | 14.537 | 14.525 | 1.189 | 0 | 18.9% |
| DA + IDA1–3 | 342.86 | 1,716.28 | 34.286 | 34.241 | 1.991 | 0 | 40.0% |
| DA + IDA1–3 + XBID 43 | 164.14 | 821.64 | 16.414 | 16.394 | 1.282 | 0 | 40.0% |
| DA + IDA1–3 + XBID 44 | 164.14 | 821.64 | 16.414 | 16.394 | 1.282 | 0 | 40.0% |
| DA + IDA1–3 + XBID 45 | 164.14 | 821.64 | 16.414 | 16.394 | 1.282 | 0 | 40.0% |

Realized wear costs €5.005799 per MWh of AC charge plus discharge, based on 6,000 full nominal internal cycles for the 5 MWh battery. One internal equivalent full cycle (EFC) is (AC charge × charging efficiency + AC discharge / discharging efficiency) / 10 MWh. Both efficiencies equal √0.90. The auction limit divides total AC charge plus discharge by the same 10 MWh denominator.

## Continuous execution

| Auction strategy | Seed | Requested (MWh) | Sold (MWh) | Bought (MWh) | Unfilled (MWh) | Volume filled | Gross XBID cash (€) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 43 | 359.950 | 159.225 | 144.325 | 56.400 | 84.33% | -6,102.37 |
| DA | 44 | 359.950 | 159.225 | 144.325 | 56.400 | 84.33% | -6,027.56 |
| DA | 45 | 359.950 | 159.225 | 144.325 | 56.400 | 84.33% | -5,990.00 |
| DA + IDA1–3 | 43 | 318.350 | 161.450 | 113.075 | 43.825 | 86.23% | -2,529.81 |
| DA + IDA1–3 | 44 | 318.350 | 161.450 | 113.075 | 43.825 | 86.23% | -2,420.56 |
| DA + IDA1–3 | 45 | 318.500 | 161.450 | 113.075 | 43.975 | 86.19% | -2,428.67 |

The adviser can trade quarter-hour delivery products starting within two hours of its decision. It requests a sale for forecast surplus or recoverable curtailed PV, and a purchase for forecast shortfall, after accounting for battery dispatch. Only filled orders change the binding position. The real-time battery controller tracks that position, and later auctions reoptimize from the resulting state. An unfilled quantity can be requested again at the next cutoff.

The physical plan also covers product starts within two hours. It projects the locked current quarter and values a 50% inventory target at local midnight only when midnight lies within that window. In the DA seed-43 trajectory the target applied in 245 of 2,973 advisory solves. The auction plans have a 40% midnight minimum and a two-AC-EFC daily limit.

DA + XBID 43, 44, 45 had 2,973 optimal plans per seed and 3 cutoffs with no open scored product.

DA + IDA1–3 + XBID 43, 44, 45 had 2,965 optimal plans per seed and 3 cutoffs with no open scored product. 8 decisions per seed returned no plan between 22 July 14:30 and 22 July 16:15 Italian time. The log recorded “MPC physical validation failed” (8). The maximum recorded grid-power discrepancy was 5.0545e-05 MW. Those decisions submitted no XBID requests or fills, and greedy dispatch continued against the binding positions.

The provisional IDA3 quantity from the earlier IDA2 plan entered none of the solved two-hour horizons in any four-auction XBID run.

## Historical inputs and interpretation

Curated PV uses 1,995 metered quarters, 930 nighttime zeros and 51 modeled quarters. Decisions use the latest released deterministic weather issue and reviewed farm PV model. Auction decisions use gate-specific Chronos-2 median forecasts. The PV model and feature selection were prepared retrospectively. Market inputs use stored revisions and assumed publication timing. GME supplies auction clearing prices and Terna supplies imbalance settlement. The four-auction paths follow the recorded July 13 IDA3 and July 16 IDA1 cancellations.

The fill proxy draws accepted opposite-side award legs from the preceding hour of the open session for the same NORD product. A selected leg is retired after its first use, including any unused volume. Historical awards provide a reference for transaction prices and sizes. Live order availability, queue priority, bid–ask depth and price impact are unobserved. The three seeds describe sensitivity to this fill proxy in one realized month.

The earlier July replay used an end-of-day advisory horizon and a higher wear coefficient. Comparing its outcomes to this study combines changes in inventory valuation, look-ahead and wear pricing.

The initial 4-worker pool reached the end of July for DA + XBID 43. The remaining 7 trajectories reached month-end after resuming with 8 workers. The final manifests retain the common simulation and input fingerprints.

[Monthly metrics](monthly_metrics.csv) · [Daily metrics](daily_metrics.csv) · [Monthly paired differences](paired_monthly_deltas.csv) · [Daily paired differences](paired_daily_deltas.csv) · [Seed ranges](seed_summary.csv)

[DA daily comparison](da_comparison.png) · [Four-auction daily comparison](four_auction_comparison.png) · [Provenance](provenance.json) · [DA comparison audit](da_audit.json) · [Four-auction comparison audit](four_auction_audit.json)
