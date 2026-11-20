# Four-farm K25 period comparisons with best-price XBID execution

2026-01-01 through 2026-08-17, Italian NORD.

The second and fourth columns reprice the recorded DA + XBID and four-auction + XBID requests using the highest eligible bids for sales and the lowest eligible asks for purchases. Both use full eligible depth for up to one hour. Profit and absolute imbalance use the resulting fills and settlement. Curtailment and wear come from the original fixed dispatch. XBID values are medians across seeds 43, 44 and 45, calculated after summing over the full period.

| Farm | PV AC (MW) | Battery (MWh) | Max discharge (MW) | DA + XBID profit after wear (€) | DA + XBID absolute imbalance (MWh) | Four auctions + XBID profit after wear (€) | Four auctions + XBID absolute imbalance (MWh) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.95328 | 0.75 | 0.5 | 76,727.43 | 22.81 | 84,312.56 | 20.22 |
| 345 | 1.5246 | 1 | 0.5 | 128,466.15 | 48.23 | 140,524.09 | 46.59 |
| 901 | 4.16 | 2 | 1 | 574,071.00 | 259.00 | 602,155.90 | 246.73 |
| 910 | 6.638 | 5 | 2.5 | 920,847.85 | 378.52 | 967,921.95 | 371.78 |

## Farm 1

Installed PV 0.95328 MW AC  ·  Battery 0.75 MWh  ·  Maximum battery discharge 0.5 MW

![Farm 1 results](farm_1_period_comparison.png)

## Farm 345

Installed PV 1.5246 MW AC  ·  Battery 1 MWh  ·  Maximum battery discharge 0.5 MW

![Farm 345 results](farm_345_period_comparison.png)

## Farm 901

Installed PV 4.16 MW AC  ·  Battery 2 MWh  ·  Maximum battery discharge 1 MW

![Farm 901 results](farm_901_period_comparison.png)

## Farm 910

Installed PV 6.638 MW AC  ·  Battery 5 MWh  ·  Maximum battery discharge 2.5 MW

![Farm 910 results](farm_910_period_comparison.png)
