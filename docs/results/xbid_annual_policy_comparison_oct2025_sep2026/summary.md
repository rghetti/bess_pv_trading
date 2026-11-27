# Annual XBID trading policy backtest for a PV+battery system

Simulations go from 1 October 2025 through 30 September 2026 · Italian NORD bidding zone· 365 delivery days 
Real 15-min resolution pv production data,and a colocated simulated BESS with linear throughput wear. 
Updating weather forecasts and neural models are used to predict pv production using only information available at each decision step (auction or xbid trader)

| XBID policy | Annual net profit (€) | Net profit (€/MW AC PV/year) | Absolute imbalance (MWh) | Imbalance (% of PV) | Curtailed PV (MWh) | Curtailment (% of PV) | Battery wear (€) | Equivalent full cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy imbalance minimizer | 1,362,927.60 | 205,322 | 677.02 | 6.46% | 218.84 | 2.09% | 45,415.45 | 302.4 |
| Adapted myopic rolling intrinsic trader | 1,446,917.99 | 217,975 | 1,289.44 | 12.31% | 330.80 | 3.16% | 62,133.43 | 413.7 |
| Mixed imbalance aware trader | 1,451,114.00 | 218,607 | 246.80 | 2.36% | 469.02 | 4.48% | 70,720.46 | 470.9 |

The asset owner participates in the Day-ahead auction and the three intraday auctions for the next delivery day while adjusting current positions to jointly optimize profit and imbalances.

## Modeled system and battery specifications

The plant has **6.638 MW of installed AC PV capacity** and a modeled grid connection of **6.638 MW in either direction**.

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

The battery starts the replay at **2.50 MWh (50% state of charge)**. 

## Annual results

![Annual comparison of curtailment, battery wear, absolute imbalance and normalized net profit for the three XBID policies](annual_comparison.png)

## Quarterly results

State of charge carries forward across deliveries within each quarterly replay. Quarterly percentages use that quarter’s PV production before curtailment. Quarterly profits are shown in thousands of euros.

![Quarterly comparison of curtailment, battery wear, absolute imbalance and net profit for the three XBID policies](quarterly_comparison.png)

## Policy definitions

- **Greedy imbalance minimizer.** Uses the forecast dispatch residual and recoverable curtailment to size XBID corrections. Eligible buys and sells fill against the best available proxy prices.
- **Adapted myopic rolling intrinsic trader.** Uses dynamic programming to optimize trades jointly across currently open products using the visible price and depth proxy, PV forecast, auction commitments and battery state. The optimizer accounts for the effect of each delivery on later battery state. Each trading decision values the current snapshot of prices and liquidity. A per-product guard limits forecast imbalance to the range between zero and the no-trade forecast imbalance.
- **Mixed imbalance aware trader.** Combines trade cash flow and the same imbalance guard.

All three policies use the same auction participation model and the same forecast models. Auction prices are forecasted using neural models with historical informations strictly available at each gate cutoff.

## XBID liquidity and trading assumptions

- **15-minute validity.** The replay uses previously executed GME trades as a proxy for executable depth. A trade can supply proxy liquidity only for its own delivery product, during the same open trading phase, and only after its execution timestamp. It expires 15 minutes after execution. The 15 minutes are a replay assumption about how long a historical trade remains informative about available liquidity.
- **Linear depth decay.** At age $a$ minutes, the visible fraction of the recorded volume is $\max(0, 1-a/15)$. A trade five minutes old contributes two thirds of its recorded volume before rounding, one ten minutes old contributes one third, and one 15 minutes old contributes zero. The replay rounds the remaining depth down to whole 0.025 MWh lots, equivalent to 0.1 MW over a delivery quarter. The recorded price stays fixed as the depth decays.
- **Best-price fills.** The farm buys against the lowest eligible proxy asks and sells against the highest eligible proxy bids. A historical offer record is retired after one simulated fill. Once a group is used on one side, its opposite-side records are excluded to avoid counting the same historical liquidity twice.
- **Two-hour adjustment horizon.** Every 15 minutes, the trader can adjust only open delivery products starting after the decision cutoff and at most two hours ahead, subject to each product’s gate. The short window limits how far out the trader can act on PV and dispatch forecasts that may drift before delivery. Battery planning still carries existing commitments through local midnight or through the end of the last eligible product if the trading window crosses midnight.



## Simulation solve times

Timing percentiles use all 365 delivery days. Auction runtimes are the recorded elapsed solve times, grouped by delivery date. XBID runtimes are grouped by the Italian local date of the decision cutoff. The daily total adds auction and XBID solve times for each day. It excludes auction model building, input preparation, file writes and physical execution.

| Trader | Timing metric | Samples | P50 | P90 | P95 | P99 |
|---|---|---:|---:|---:|---:|---:|
| Greedy imbalance minimizer | All solves (s per day) | 365 | 3.726 | 5.655 | 6.468 | 8.405 |
| Adapted myopic rolling intrinsic trader | All solves (s per day) | 365 | 4.999 | 6.896 | 7.774 | 9.425 |
| Mixed imbalance aware trader | All solves (s per day) | 365 | 4.933 | 6.963 | 7.574 | 9.155 |
| Greedy imbalance minimizer | Auction solves (s per day) | 365 | 3.221 | 5.170 | 5.989 | 7.661 |
| Adapted myopic rolling intrinsic trader | Auction solves (s per day) | 365 | 3.170 | 5.089 | 5.927 | 7.574 |
| Mixed imbalance aware trader | Auction solves (s per day) | 365 | 3.114 | 5.115 | 5.867 | 7.305 |
| Greedy imbalance minimizer | Auction solve (s per invocation) | 1,809 | 0.013 | 2.293 | 3.100 | 4.917 |
| Adapted myopic rolling intrinsic trader | Auction solve (s per invocation) | 1,809 | 0.013 | 2.259 | 3.087 | 4.774 |
| Mixed imbalance aware trader | Auction solve (s per invocation) | 1,809 | 0.013 | 2.217 | 3.036 | 4.830 |
| Greedy imbalance minimizer | XBID solve (ms per solved cutoff) | 34,988 | 4.633 | 9.202 | 9.840 | 10.973 |
| Adapted myopic rolling intrinsic trader | XBID solve (ms per solved cutoff) | 34,988 | 19.468 | 30.607 | 33.300 | 37.648 |
| Mixed imbalance aware trader | XBID solve (ms per solved cutoff) | 34,988 | 18.924 | 30.275 | 32.236 | 37.179 |

XBID per-cutoff percentiles include only cutoffs where a solve ran. The greedy policy records the sum of its Gurobi stage runtimes. The two dynamic programming policies record elapsed time inside the selected solver routine. These timings reflect the original concurrent replays and exclude work outside the timed calls, including forecast preparation, liquidity matching and settlement.

## Accounting and battery wear

Net profit includes auction and XBID cash flows, realized Terna imbalance settlement, modeled battery wear, and applicable transaction fees. An additional €0.10/MWh XBID transaction fee was applied to all executed buy and sell volume. Annual profit per MW divides by installed AC PV capacity. Absolute imbalance sums the magnitude of each quarter-hour’s deviation from the final binding position. Both annual energy percentages divide by total realized PV production before curtailment.

The battery wear model charges €15.017 per MWh of AC charging plus discharging throughput. It uses an illustrative reference life of 2,500 cycles at 80% depth of discharge to 80% residual capacity and an illustrative replacement cost of around 300k€. The estimate is based on commercial LFP battery specifications and a stationary battery cost survey of 2025 

