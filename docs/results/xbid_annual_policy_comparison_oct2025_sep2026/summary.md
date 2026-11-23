# Annual XBID trading policy comparison for a PV and battery system

1 October 2025 through 30 September 2026 · Italian NORD · 365 delivery days

The **Mixed imbalance aware trader** earned **€1,451,114.00** (**€218,607/MW AC PV/year**) with absolute imbalance of **2.36%** and curtailment of **4.48%** of PV production before curtailment.

| XBID policy | Annual net profit (€) | Net profit (€/MW AC PV/year) | Absolute imbalance (MWh) | Imbalance (% of PV) | Curtailed PV (MWh) | Curtailment (% of PV) | Battery wear (€) | Equivalent full cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy imbalance minimizer | 1,362,927.60 | 205,322 | 677.02 | 6.46% | 218.84 | 2.09% | 45,415.45 | 302.4 |
| Adapted myopic rolling intrinsic trader | 1,446,917.99 | 217,975 | 1,289.44 | 12.31% | 330.80 | 3.16% | 62,133.43 | 413.7 |
| Mixed imbalance aware trader | 1,451,114.00 | 218,607 | 246.80 | 2.36% | 469.02 | 4.48% | 70,720.46 | 470.9 |

The Mixed imbalance aware trader earned €88,186 more (6.47%) than the greedy imbalance minimizer and reduced absolute imbalance by 63.5%. Curtailment rose from 2.09% to 4.48% of PV production, and the battery used 168.5 more equivalent full cycles. Compared with the adapted myopic rolling intrinsic trader, it earned €4,196 more and reduced absolute imbalance by 80.9%.

## Modeled system and battery specifications

The plant has **6.638 MW of installed AC PV capacity** and a modeled grid connection of **6.638 MW in either direction**. Total realized PV production before curtailment was **10,478.98 MWh**.

| Battery parameter | Simulation assumption |
|---|---:|
| Nameplate energy capacity | 5.00 MWh |
| Maximum AC charging and discharging power | 2.50 MW in each direction |
| Nominal energy-to-power duration | 2 hours |
| Operating state-of-charge range | 7–93% of nameplate capacity |
| Stored energy at the operating limits | 0.35–4.65 MWh |
| Usable energy within the operating limits | 4.30 MWh |
| Charge and discharge efficiency | 94.87% each |
| AC round-trip efficiency | 90.00% |
| Self-discharge | 0% per hour |

The battery starts each quarterly replay at **2.50 MWh (50% state of charge)**. At each XBID optimization, the end of the battery planning horizon has a soft target of **2.50 MWh**, with a **€150/MWh** penalty for absolute deviation from the target.

## Annual results

![Annual comparison of curtailment, battery wear, absolute imbalance and normalized net profit for the three XBID policies](annual_comparison.png)

## Quarterly results

State of charge carries forward across deliveries within each quarterly replay. Quarterly percentages use that quarter’s PV production before curtailment. Quarterly profits are shown in thousands of euros.

![Quarterly comparison of curtailment, battery wear, absolute imbalance and net profit for the three XBID policies](quarterly_comparison.png)

## Policy definitions

- **Greedy imbalance minimizer.** Uses the forecast dispatch residual and recoverable curtailment to size XBID corrections. Eligible buys and sells fill against the best available proxy prices.
- **Adapted myopic rolling intrinsic trader.** Uses dynamic programming to optimize trades jointly across currently open products using the visible price and depth proxy, PV forecast, auction commitments and battery state. The optimizer accounts for the effect of each delivery on later battery state. Each trading decision values the current snapshot of prices and liquidity. A per-product guard limits forecast imbalance to the range between zero and the no-trade forecast imbalance.
- **Mixed imbalance aware trader.** Combines trade cash flow and the same imbalance guard with a planning reward of €500 for each MWh of forecast absolute imbalance reduced relative to the no-trade plan.

All three policies use stepped DA and IDA1 bids, quantity orders in IDA2 and IDA3, and the same forecast models.

## XBID liquidity and trading assumptions

- **15-minute validity.** The replay uses previously executed GME trades as a proxy for executable depth. A trade can supply proxy liquidity only for its own delivery product, during the same open trading phase, and only after its execution timestamp. It expires 15 minutes after execution. The 15 minutes are a replay assumption about how long a historical trade remains informative about available liquidity.
- **Linear depth decay.** At age $a$ minutes, the visible fraction of the recorded volume is $\max(0, 1-a/15)$. A trade five minutes old contributes two thirds of its recorded volume before rounding, one ten minutes old contributes one third, and one 15 minutes old contributes zero. The replay rounds the remaining depth down to whole 0.025 MWh lots, equivalent to 0.1 MW over a delivery quarter. The recorded price stays fixed as the depth decays.
- **Best-price fills.** The farm buys against the lowest eligible proxy asks and sells against the highest eligible proxy bids. A historical offer record is retired after one simulated fill. Once a group is used on one side, its opposite-side records are excluded to avoid counting the same historical liquidity twice.
- **Two-hour adjustment horizon.** Every 15 minutes, the trader can adjust only open delivery products starting after the decision cutoff and at most two hours ahead, subject to each product’s gate. The short window limits how far out the trader can act on PV and dispatch forecasts that may drift before delivery. Battery planning still carries existing commitments through local midnight or through the end of the last eligible product if the trading window crosses midnight.

[Liquidity decay implementation](../../../scripts/run_xbid_quantile_backstop.py) · [Matching and market gates](../../../src/simulation/xbid_market.py) · [Trading and battery planning horizons](../../../src/simulation/xbid_control.py)

## Accounting and battery wear

Net profit includes auction and XBID cash flows, realized Terna imbalance settlement, modeled battery wear, and applicable transaction fees. The additional €0.10/MWh XBID surcharge was applied after the replay to all executed buy and sell volume. Annual profit per MW divides by installed AC PV capacity. Absolute imbalance sums the magnitude of each quarter-hour’s deviation from the final binding position. Both annual energy percentages divide by total realized PV production before curtailment.

The battery wear model charges €15.017 per MWh of AC charging plus discharging throughput. It uses an illustrative reference life of 2,500 cycles at 80% depth of discharge to 80% residual capacity. Equivalent full cycles divide annual AC throughput by 10 MWh, twice the battery’s nameplate capacity.

[Annual results from the audited replay](annual_results.csv) · [Quarterly results from the audited replay](quarterly_results.csv)
