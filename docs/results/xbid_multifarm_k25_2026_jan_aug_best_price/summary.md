# Four-farm K25 period comparisons with best-price XBID execution

2026-01-01 through 2026-08-17, Italian NORD.

The second and fourth columns reprice the recorded DA + XBID and four-auction + XBID requests using the highest eligible bids for sales and the lowest eligible asks for purchases. Both use full eligible depth for up to one hour. Profit and absolute imbalance use the resulting fills and settlement. Curtailment and wear come from the original fixed dispatch. XBID values are medians across seeds 43, 44 and 45, calculated after summing over the full period. Percentages use total realized PV energy before curtailment.

| Farm | PV AC (MW) | Battery (MWh) | Max discharge (MW) | DA + XBID profit after wear (€) | DA + XBID absolute imbalance (% of PV) | Four auctions + XBID profit after wear (€) | Four auctions + XBID absolute imbalance (% of PV) | DA days first (%) | DA + XBID days first (%) | Four auctions days first (%) | Four auctions + XBID days first (%) |
|---|---:|---:|---:|---:|---:|---:|---:| ---: | ---: | ---: | ---: |
| 1 | 0.95328 | 0.75 | 0.5 | 76,727.43 | 3.56 | 84,312.56 | 3.16 | 26 (11.4%) | 61 (26.6%) | 72 (31.4%) | 104 (45.4%) |
| 345 | 1.5246 | 1 | 0.5 | 128,466.15 | 3.90 | 140,524.09 | 3.76 | 20 (8.7%) | 70 (30.6%) | 20 (8.7%) | 127 (55.5%) |
| 901 | 4.16 | 2 | 1 | 574,071.00 | 5.16 | 602,155.90 | 4.92 | 32 (14.0%) | 60 (26.2%) | 37 (16.2%) | 101 (44.1%) |
| 910 | 6.638 | 5 | 2.5 | 920,847.85 | 4.84 | 967,921.95 | 4.76 | 42 (18.3%) | 50 (21.8%) | 57 (24.9%) | 85 (37.1%) |

Daily wins count how often a strategy ranks first over the 229 Italian delivery days for each farm. Strategies are ranked by daily profit after wear among all four. For each XBID strategy we take the median daily profit across the three archived execution seeds after best-price repricing. Profits tied to the cent share first place, so percentages can sum above 100%. [Daily profits and winners](daily_profit_winners.csv)

## Farm 1

Installed PV 0.95328 MW AC  ·  Battery 0.75 MWh  ·  Maximum battery discharge 0.5 MW

Total PV production before curtailment 640.29 MWh  ·  Modeled POI limits 0.95328 MW import / 0.95328 MW export

![Farm 1 results](farm_1_period_comparison.png)

## Farm 345

Installed PV 1.5246 MW AC  ·  Battery 1 MWh  ·  Maximum battery discharge 0.5 MW

Total PV production before curtailment 1,238.17 MWh  ·  Modeled POI limits 1.5246 MW import / 1.5246 MW export

![Farm 345 results](farm_345_period_comparison.png)

## Farm 901

Installed PV 4.16 MW AC  ·  Battery 2 MWh  ·  Maximum battery discharge 1 MW

Total PV production before curtailment 5,019.28 MWh  ·  Modeled POI limits 4.16 MW import / 4.16 MW export

![Farm 901 results](farm_901_period_comparison.png)

## Farm 910

Installed PV 6.638 MW AC  ·  Battery 5 MWh  ·  Maximum battery discharge 2.5 MW

Total PV production before curtailment 7,815.55 MWh  ·  Modeled POI limits 6.638 MW import / 6.638 MW export

![Farm 910 results](farm_910_period_comparison.png)

## Battery wear assumptions

All four farms use **6,000 equivalent full cycles** as the reference life. Anhui Lvwo Energy’s product brochure specifies at least 6,000 cycles at 100% depth of discharge to 80% retained capacity for its 280 Ah lithium iron phosphate (LFP) cell. The study adopts that cell specification as a proxy for the modeled batteries. [Lvwo product brochure, 280 Ah cell table, p. 12](https://www.lvwo-energy.com/Content/upload/PDF/2020543126/Container-energy-storage-system.pdf#page=12)

The replacement value is **€60.15 per kWh of nominal battery capacity**. BloombergNEF’s 2025 Battery Price Survey reports a global average of **US$70/kWh for stationary-storage packs**. The study converts this at the ECB reference rate on 9 December 2025 (€1 = US$1.1637) and assumes zero salvage value and zero additional replacement costs. [BloombergNEF 2025 survey](https://about.bnef.com/insights/clean-transport/lithium-ion-battery-pack-prices-fall-to-108-per-kilowatt-hour-despite-rising-metal-prices-bloombergnef/) · [ECB exchange rate, 9 December 2025](https://eur-lex.europa.eu/eli/C/2025/6387/oj/eng)

Spreading that pack value over 6,000 cycles, with 94.87% efficiency in each direction, gives **€5.006 per MWh of AC throughput** (€0.005006/kWh). Each MWh charged and each MWh discharged incurs this rate. Huawei’s separate LUNA2000 warranty provides context for daily cycling duty in the auction model. [Huawei 2 MWh warranty, regional operating conditions, p. 6](https://www.sig.energy/wp-content/uploads/2024/12/luna2000-2.0mwh-warranty.pdf#page=6) · [Study’s daily cycling assumption](../../daily_cycle_limit.md)
