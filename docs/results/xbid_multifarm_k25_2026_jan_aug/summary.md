# Four-farm XBID results

2026-01-01 through 2026-08-17 · NORD · K25 adviser with greedy real-time dispatch.

Each farm trades either day-ahead alone (DA) or DA plus IDA1, IDA2 and IDA3 (four auctions). Profit includes imbalance settlement, fees and battery wear. Wear is the modeled AC throughput charge. Internal equivalent full cycles (EFC) measure efficiency-adjusted battery throughput divided by twice nominal capacity.

Absolute imbalance sums the magnitude of the quarter-hour settlement deviations. The two percentages divide absolute imbalance or curtailed energy by the farm’s curated PV generation before curtailment. Each table uses full-period energy totals. Each bar shows the full-period total, except profit, which is divided by installed PV AC power (€/MW installed).

For XBID, each table entry is the median of three full-period seed results (43, 44, 45). Each XBID bar shows the median of the three full-period seed totals. Daily imbalance can exceed 100% of PV when generation is low.

## Farm 1

Installed PV AC power was **0.9533 MW**. Total curated PV generation was **640.29 MWh** over 229 delivery days.

| Strategy | Profit after wear (€) | Absolute imbalance (MWh) | Imbalance / PV | Curtailment (MWh) | Curtailment / PV | Wear (€) | Internal EFC |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 74,981.43 | 54.72 | 8.55% | 30.27 | 4.73% | 2,140.19 | 284.64 |
| DA + XBID | 76,269.25 | 22.81 | 3.56% | 16.14 | 2.52% | 2,115.53 | 281.36 |
| Four auctions | 83,620.82 | 42.80 | 6.68% | 26.77 | 4.18% | 2,288.56 | 304.37 |
| Four auctions + XBID | 83,963.80 | 20.22 | 3.16% | 14.62 | 2.28% | 2,266.13 | 301.39 |

![Period comparison for farm 1](farm_1_period_comparison.png)

## Farm 345

Installed PV AC power was **1.5246 MW**. Total curated PV generation was **1,238.17 MWh** over 229 delivery days.

| Strategy | Profit after wear (€) | Absolute imbalance (MWh) | Imbalance / PV | Curtailment (MWh) | Curtailment / PV | Wear (€) | Internal EFC |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 120,487.45 | 95.93 | 7.75% | 281.63 | 22.75% | 2,882.82 | 287.55 |
| DA + XBID | 127,107.85 | 48.21 | 3.89% | 204.81 | 16.54% | 2,852.31 | 284.51 |
| Four auctions | 132,584.74 | 81.29 | 6.57% | 286.76 | 23.16% | 2,988.83 | 298.13 |
| Four auctions + XBID | 139,258.31 | 46.39 | 3.75% | 200.68 | 16.21% | 2,914.59 | 290.73 |

![Period comparison for farm 345](farm_345_period_comparison.png)

## Farm 901

Installed PV AC power was **4.1600 MW**. Total curated PV generation was **5,019.28 MWh** over 229 delivery days.

| Strategy | Profit after wear (€) | Absolute imbalance (MWh) | Imbalance / PV | Curtailment (MWh) | Curtailment / PV | Wear (€) | Internal EFC |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 553,394.87 | 459.26 | 9.15% | 248.28 | 4.95% | 5,634.97 | 281.04 |
| DA + XBID | 569,413.76 | 258.84 | 5.16% | 122.26 | 2.44% | 5,578.79 | 278.24 |
| Four auctions | 590,547.68 | 360.36 | 7.18% | 241.71 | 4.82% | 6,007.32 | 299.61 |
| Four auctions + XBID | 599,048.31 | 246.55 | 4.91% | 128.19 | 2.55% | 5,931.99 | 295.85 |

![Period comparison for farm 901](farm_901_period_comparison.png)

## Farm 910

Installed PV AC power was **6.6380 MW**. Total curated PV generation was **7,815.55 MWh** over 229 delivery days.

| Strategy | Profit after wear (€) | Absolute imbalance (MWh) | Imbalance / PV | Curtailment (MWh) | Curtailment / PV | Wear (€) | Internal EFC |
|---|---:|---:|---:|---:|---:|---:|---:|
| DA | 900,847.97 | 962.53 | 12.32% | 298.19 | 3.82% | 13,240.52 | 264.14 |
| DA + XBID | 911,884.25 | 378.13 | 4.84% | 143.84 | 1.84% | 12,946.07 | 258.27 |
| Four auctions | 958,066.30 | 771.52 | 9.87% | 274.16 | 3.51% | 14,064.47 | 280.58 |
| Four auctions + XBID | 961,837.94 | 371.18 | 4.75% | 147.40 | 1.89% | 13,640.65 | 272.13 |

![Period comparison for farm 910](farm_910_period_comparison.png)
