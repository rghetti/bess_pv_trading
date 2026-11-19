# Farm 910 · July 2026 NORD intraday corrections

The three XBID runs share realized PV, settlement prices, auction forecasts and historical liquidity records. The seed changes which eligible historical offer leg supplies each simulated fill.
The matched control is the completed trajectory from `july_2026` at revision `44b585281d83`. Both copies of its 21 output files, the resolved control configuration and the prepared replay inputs matched their recorded SHA-256 fingerprints.

| Strategy | Operating profit (€) | Change vs matched control (€) | Absolute imbalance (MWh) | Change vs matched control (MWh) | Absolute imbalance (% PV) | Curtailment (MWh) | Curtailment (% PV) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA + IDA1–3 | 224,175.90 | +0.00 | 108.75 | +0.00 | 6.81% | 31.35 | 1.96% |
| DA + IDA1–3 + XBID 43 | 224,966.28 | +790.38 | 61.88 | -46.88 | 3.87% | 11.51 | 0.72% |
| DA + IDA1–3 + XBID 44 | 224,984.27 | +808.37 | 61.92 | -46.83 | 3.88% | 11.51 | 0.72% |
| DA + IDA1–3 + XBID 45 | 224,951.22 | +775.32 | 61.92 | -46.83 | 3.88% | 11.51 | 0.72% |

**DA + IDA1–3 is the matched comparison for adding XBID.**
Against DA + IDA1–3, the three-seed XBID median changed operating profit by +€790.38 (+0.35%) and absolute imbalance by -46.83 MWh (-43.06%).

Across the three XBID seeds, monthly operating profit had a median of €224,966.28 (minimum €224,951.22, maximum €224,984.27). Monthly absolute imbalance had a median of 61.92 MWh (minimum 61.88, maximum 61.92).

## Realized cash and physical dispatch

| Strategy | Auction cash (€) | XBID cash (€) | Imbalance cash (€) | Fees (€) | Wear (€) | Surplus (MWh) | Shortfall (MWh) | Throughput (MWh) | Final battery (MWh) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DA + IDA1–3 | 247,730.17 | 0.00 | -19,634.32 | 0.00 | 3,919.96 | 0.00 | 108.75 | 261.03 | 2.000 |
| DA + IDA1–3 + XBID 43 | 247,800.02 | -8,672.81 | -10,359.39 | 0.00 | 3,801.54 | 0.00 | 61.88 | 253.14 | 2.000 |
| DA + IDA1–3 + XBID 44 | 247,776.95 | -8,625.91 | -10,371.69 | 0.00 | 3,795.09 | 0.00 | 61.92 | 252.71 | 2.000 |
| DA + IDA1–3 + XBID 45 | 247,776.95 | -8,660.55 | -10,370.09 | 0.00 | 3,795.09 | 0.00 | 61.92 | 252.71 | 2.000 |

| Strategy | Actual EFC for month | Maximum daily EFC | Days above 2 EFC | Terminal SoC (%) |
|---|---:|---:|---:|---:|
| DA + IDA1–3 | 26.103 | 1.327 | 0 | 40.00 |
| DA + IDA1–3 + XBID 43 | 25.314 | 1.103 | 0 | 40.00 |
| DA + IDA1–3 + XBID 44 | 25.271 | 1.103 | 0 | 40.00 |
| DA + IDA1–3 + XBID 45 | 25.271 | 1.103 | 0 | 40.00 |

One equivalent full cycle (EFC) equals AC charge plus discharge energy divided by twice the battery capacity. Daily values follow the Europe/Rome delivery calendar.

## Simulated execution

| Seed | Requested (MWh) | Sold (MWh) | Bought (MWh) | Unfilled (MWh) | Volume filled (%) | Full requests | Partial requests | Unfilled requests |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 43 | 105.425 | 35.125 | 60.775 | 9.525 | 90.97 | 575 | 11 | 15 |
| 44 | 105.425 | 35.375 | 60.775 | 9.275 | 91.20 | 567 | 11 | 15 |
| 45 | 105.425 | 35.375 | 60.775 | 9.275 | 91.20 | 567 | 11 | 15 |

| Seed | Gross sale cash (€) | Gross purchase cash (€) | Net XBID cash (€) | XBID fees (€) |
|---:|---:|---:|---:|---:|
| 43 | +3,275.29 | -11,948.10 | -8,672.81 | 0.00 |
| 44 | +3,288.55 | -11,914.45 | -8,625.91 | 0.00 |
| 45 | +3,324.84 | -11,985.39 | -8,660.55 | 0.00 |

## Effect of adding XBID to all four auctions

Each entry below is a within-month difference from the all-auctions control.

| Seed | Gross auction volume (MWh) | Gross total traded (MWh) | Imbalance cash (€) | Curtailment (MWh) | Battery throughput (MWh) | Actual EFC |
|---:|---:|---:|---:|---:|---:|---:|
| 43 | -7.092 | +88.808 | +9,274.93 | -19.84 | -7.89 | -0.789 |
| 44 | -7.169 | +88.981 | +9,262.63 | -19.84 | -8.31 | -0.831 |
| 45 | -7.169 | +88.981 | +9,264.23 | -19.84 | -8.31 | -0.831 |

## Provisional IDA3 commitments

Before IDA3 submission, the adviser adds the incremental IDA3 quantity from the eligible IDA2 snapshot to its planning position for afternoon products. A binding position includes only submitted auctions and executed XBID fills.

| Seed | Decisions with eligible forecast | Eligible product observations | Distinct products | Gross forecast across observations (MWh) | Maximum gross per decision (MWh) | Maximum per product (MWh) | Tradable observations with forecast |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 43 | 1,170 | 56,160 | 1,440 | 63,064.71 | 76.36 | 1.659 | 0 |
| 44 | 1,170 | 56,160 | 1,440 | 63,064.71 | 76.36 | 1.659 | 0 |
| 45 | 1,170 | 56,160 | 1,440 | 63,064.71 | 76.36 | 1.659 | 0 |

Every directly tradable product had zero provisional IDA3 volume at its order decision. The horizon table includes later products available to the battery planner.

Gross forecast volume counts each horizon observation, including successive forecasts for the same product. Quantities in later delivery products can affect near-term battery planning through SoC. The paired result measures the combined change in trading and dispatch. This study has no separate XBID arm with the provisional IDA3 forecast disabled.

Requested volume sums whole-lot requests at successive decisions. An unfilled residual can produce another request at the next decision. The execution proxy samples prior accepted opposite-side offers from the current session and preceding hour. Each selected leg is retired, including its unused tail. The source documents historical awards and does not establish contemporaneous executable depth.

## Scope and provenance

All arms use continuous greedy battery execution against their own binding positions. Daily auction plans apply the two-EFC cap and 40% midnight SoC minimum. The XBID adviser and physical controller can use additional cycling. Actual throughput wear is charged in every arm.

The deterministic PV replacement and the Chronos-2 feature selections were produced retrospectively. Chronos inputs use assumed gate availability and the stored market revisions. Closed-loop auction orders can differ as battery states diverge.

The price audit matched every unpublished current and future auction curve used in the attempt logs to the Chronos-2 median request for that exact gate, delivery day and cutoff. All 4 arms used the same forecast archive and the same 31 DA price requests. Previously published auctions enter later gates at their observed clearing price.

The seed range measures sensitivity to simulated counterparty selection for this single realized month. The audit reconstructs marginal fees trade by trade in submission-month order. For each successful auction solve it checks future-plan throughput against the remaining daily budget, including already realized throughput and the locked forecast projection to the planning boundary. An infeasible reoptimization can retain a previously audited plan. The audit records such fallbacks separately.

[Daily comparison](daily_comparison.png) · [Monthly metrics](monthly_metrics.csv) · [Daily metrics](daily_metrics.csv) · [Seed ranges](seed_summary.csv) · [Daily paired differences](paired_daily_deltas.csv) · [Monthly paired differences](paired_monthly_deltas.csv) · [Independent audit](independent_audit.json)
