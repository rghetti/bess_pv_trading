# Farm 910 · July 2026 NORD intraday corrections

The three XBID runs share realized PV, settlement prices, auction forecasts and historical liquidity records. The seed changes which eligible historical offer leg supplies each simulated fill.

| Strategy | Operating profit (€) | Change vs DA (€) | Absolute imbalance (MWh) | Change vs DA (MWh) | Absolute imbalance (% PV) | Curtailment (MWh) | Curtailment (% PV) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA only | 218,891.74 | +0.00 | 136.95 | +0.00 | 8.57% | 25.66 | 1.61% |
| DA + IDA1–3 | 224,175.90 | +5,284.16 | 108.75 | -28.19 | 6.81% | 31.35 | 1.96% |
| DA + XBID 43 | 221,537.14 | +2,645.40 | 66.47 | -70.48 | 4.16% | 7.04 | 0.44% |
| DA + XBID 44 | 221,533.67 | +2,641.93 | 66.47 | -70.48 | 4.16% | 7.04 | 0.44% |
| DA + XBID 45 | 221,540.15 | +2,648.41 | 66.47 | -70.48 | 4.16% | 7.04 | 0.44% |

**DA only is the matched comparison for adding XBID.**
Against DA only, the three-seed XBID median changed operating profit by €+2,645.40, +1.21%, and absolute imbalance by -70.48 MWh, -51.46%.
Against DA + IDA1–3, the three-seed XBID median changed operating profit by €-2,638.76, -1.18%, and absolute imbalance by -42.28 MWh, -38.88%.
The all-auction comparison also changes access to IDA1, IDA2 and IDA3.

Across the three XBID seeds, monthly operating profit had a median of €221,537.14 (minimum €221,533.67, maximum €221,540.15). Monthly absolute imbalance had a median of 66.47 MWh (minimum 66.47, maximum 66.47).

## Realized cash and physical dispatch

| Strategy | Auction cash (€) | XBID cash (€) | Imbalance cash (€) | Fees (€) | Wear (€) | Surplus (MWh) | Shortfall (MWh) | Throughput (MWh) | Final battery (MWh) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DA only | 247,808.45 | 0.00 | -25,400.98 | 0.00 | 3,515.74 | 0.03 | 136.92 | 234.11 | 0.350 |
| DA + IDA1–3 | 247,730.17 | 0.00 | -19,634.32 | 0.00 | 3,919.96 | 0.00 | 108.75 | 261.03 | 2.000 |
| DA + XBID 43 | 247,683.30 | -11,587.73 | -11,089.33 | 0.00 | 3,469.10 | 0.00 | 66.47 | 231.01 | 0.350 |
| DA + XBID 44 | 247,683.30 | -11,591.20 | -11,089.33 | 0.00 | 3,469.10 | 0.00 | 66.47 | 231.01 | 0.350 |
| DA + XBID 45 | 247,683.30 | -11,584.72 | -11,089.33 | 0.00 | 3,469.10 | 0.00 | 66.47 | 231.01 | 0.350 |

| Strategy | Actual EFC for month | Maximum daily EFC | Days above 2 EFC | Terminal SoC (%) |
|---|---:|---:|---:|---:|
| DA only | 23.411 | 1.242 | 0 | 7.00 |
| DA + IDA1–3 | 26.103 | 1.327 | 0 | 40.00 |
| DA + XBID 43 | 23.101 | 1.347 | 0 | 7.00 |
| DA + XBID 44 | 23.101 | 1.347 | 0 | 7.00 |
| DA + XBID 45 | 23.101 | 1.347 | 0 | 7.00 |

One equivalent full cycle (EFC) equals AC charge plus discharge energy divided by twice the battery capacity. Daily values follow the Europe/Rome delivery calendar.

## Simulated execution

| Seed | Requested (MWh) | Sold (MWh) | Bought (MWh) | Unfilled (MWh) | Volume filled (%) | Full requests | Partial requests | Unfilled requests |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 43 | 173.300 | 48.525 | 99.075 | 25.700 | 85.17 | 969 | 29 | 61 |
| 44 | 173.300 | 48.525 | 99.075 | 25.700 | 85.17 | 969 | 29 | 61 |
| 45 | 173.300 | 48.525 | 99.075 | 25.700 | 85.17 | 969 | 29 | 61 |

| Seed | Gross sale cash (€) | Gross purchase cash (€) | Net XBID cash (€) | XBID fees (€) |
|---:|---:|---:|---:|---:|
| 43 | +6,690.77 | -18,278.50 | -11,587.73 | 0.00 |
| 44 | +6,668.17 | -18,259.37 | -11,591.20 | 0.00 |
| 45 | +6,712.10 | -18,296.83 | -11,584.72 | 0.00 |

Requested volume sums whole-lot requests at successive decisions. An unfilled residual can produce another request at the next decision. The execution proxy samples prior accepted opposite-side offers from the current session and preceding hour. Each selected leg is retired, including its unused tail. The source documents historical awards and does not establish contemporaneous executable depth.

## Scope and provenance

All arms use continuous greedy battery execution against their own binding positions. Daily auction plans apply the two-EFC cap and 40% midnight SoC minimum. The XBID adviser and physical controller can use additional cycling. Actual throughput wear is charged in every arm.

The deterministic PV replacement and the Chronos-2 feature selections were produced retrospectively. Chronos inputs use assumed gate availability and the stored market revisions. Closed-loop auction orders can differ as battery states diverge.

The price audit matched every unpublished current and future auction curve used in the attempt logs to the Chronos-2 median request for that exact gate, delivery day and cutoff. All five arms used the same forecast archive and the same 31 DA price requests. Previously published auctions enter later gates at their observed clearing price.

The seed range measures sensitivity to simulated counterparty selection for this single realized month. The audit reconstructs marginal fees trade by trade in submission-month order. For each successful auction solve it checks future-plan throughput against the remaining daily budget, including already realized throughput and the locked forecast projection to the planning boundary. An infeasible reoptimization can retain a previously audited plan. The audit records such fallbacks separately.

[Daily comparison](daily_comparison.png) · [Monthly metrics](monthly_metrics.csv) · [Daily metrics](daily_metrics.csv) · [Seed ranges](seed_summary.csv) · [Independent audit](independent_audit.json)
