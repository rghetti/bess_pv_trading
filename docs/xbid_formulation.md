# Farm 910 intraday continuous corrections

At each quarter-hour start the farm has two decisions on different clocks. For the quarter already starting, it follows the signed grid commitment with the battery and available PV. For future quarters that are still open on MI-XBID, it can sell forecast surplus or buy back an expected shortfall. A forecast battery dispatch estimates how much energy the farm can deliver after accounting for the commitments on either side of each quarter. Only simulated executions change the commercial position.

**How does the farm choose a trade?** First it chooses a signed MWh quantity for each open product from the forecast dispatch. Then it shuffles all eligible historical opposite-side records for that product and takes their available quantities in that order. Prices determine the cash on each fill. A buyback reduces an existing sale, so it can pay off even when its immediate cash flow is negative. [Two trades from the July run](#two-simulated-trades-from-the-four-auction-run) · [Order sizing](#from-feasible-dispatch-to-a-signed-order) · [Matching rules](#which-historical-records-can-supply-a-simulated-fill)

The July 2026 NORD **all-auctions comparison** pairs a DA + IDA1 + IDA2 + IDA3 baseline with the same auction participation plus XBID under execution seeds 43, 44 and 45 (`all_auctions_xbid_43`, `all_auctions_xbid_44`, `all_auctions_xbid_45`). Each arm uses the same inputs and physical tracking policy, carries its own SOC and ledger across days, and replans its later auctions from its own state. This measures the incremental effect of adding continuous corrections to a farm already trading all four auctions. The separate DA-only comparison applies XBID to a day-ahead-only position. Its results answer a different participation question. [Experiment configuration](../configs/research/xbid_farm910_july.yaml) · [Participation arms](../scripts/run_xbid_participation.py)

The two July configurations at the 6,000-cycle wear rate both trade products starting within two hours. The short-horizon adviser limits battery planning to those delivery starts and values inventory at Italian midnight only when midnight is within two hours of the decision. The all-day adviser plans through local midnight, extending through the last open next-day product if its delivery ends later, and values 50% SOC at the final modeled boundary of every solve. The equations below describe the short-horizon policy. The first July study used the all-day adviser with a higher wear charge. [Two-hour configuration](../configs/research/xbid_farm910_july.yaml) · [All-day configuration](../configs/research/xbid_farm910_july_all_day.yaml) · [Original July comparison](results/xbid_farm910_july_2026_four_auctions/summary.md)

Auction planning uses the cached gate-specific **Chronos-2** price forecasts. The trading adviser uses forecast PV from farm 910's selected `four_cycle_tcn_core_029` neural model. Its weather issue must have been available by the decision time. The neural artifact was selected after July, so the model selection itself is retrospective. Physical delivery uses the curated PV series. Auction and imbalance settlement use historical prices, and each XBID fill uses the price of its sampled historical counterparty. [Study configuration](../configs/research/xbid_farm910_july.yaml) · [Archived input receipt](results/xbid_farm910_july_2026/preflight.json)

## July results under the two-hour policy

With the revised wear charge and adviser, adding XBID to DA raised median July operating profit by **€1,612.39** and reduced absolute imbalance by **32.23 MWh (21.43%)**. Adding XBID to all four auctions lowered median profit by **€368.93** and reduced absolute imbalance by **2.63 MWh (2.17%)**. All three seeds gave the same direction of profit change in each comparison. [Revised July benchmark and all eight trajectories](results/xbid_farm910_july_2026_two_hour_6000efc/summary.md)

For the four-auction seed with median profit, XBID improved imbalance settlement by €2,910.76 and reduced wear by €894.65. Net XBID purchases cost €2,428.67, and reoptimized auctions earned €1,745.66 less. All four-auction trajectories ended with the same 2.00 MWh in the battery. [Matched cash and energy differences](results/xbid_farm910_july_2026_two_hour_6000efc/paired_monthly_deltas.csv)

## July results with the all-day adviser at the same wear rate

Restoring both the day-long battery plan and the 50% end-state valuation reduced July absolute imbalance from **118.20 to 54.78 MWh** for DA + XBID and from **118.77 to 56.01 MWh** for four auctions + XBID. Curtailment increased from **4.86 to 8.91 MWh** and from **5.36 to 9.95 MWh**, respectively. All figures are medians over the same three seeds. The DA-only and four-auction no-XBID controls reproduced their bids and realized dispatch exactly. [All-day results and comparison at equal wear](results/xbid_farm910_july_2026_all_day_6000efc/summary.md)

The all-day battery plan saw provisional IDA3 quantities at 1,170 decision times in each four-auction XBID trajectory. None belonged to a directly tradable product at those cutoffs. The adviser applied the 50% target at midnight in 2,793 solves per seed and at a later boundary in 180. In this comparison the physical look-ahead and the timing of the inventory target changed together. [Four-auction audit](results/xbid_farm910_july_2026_all_day_6000efc/four_auction_audit.json)

## Archived July results across auction strategies

All eight trajectories use the same 1,597.75 MWh of realized PV. Four auctions means DA, IDA1, IDA2 and IDA3. [DA monthly ledger](results/xbid_farm910_july_2026/monthly_metrics.csv) · [Four-auction monthly ledger](results/xbid_farm910_july_2026_four_auctions/monthly_metrics.csv)

| Strategy | Operating profit | Absolute imbalance (MWh) | Imbalance as % of PV | Curtailment (MWh) |
|---|---:|---:|---:|---:|
| DA only | €218,891.74 | 136.95 | 8.57% | 25.66 |
| DA + XBID, seed 43 | €221,537.14 | 66.47 | 4.16% | 7.04 |
| DA + XBID, seed 44 | €221,533.67 | 66.47 | 4.16% | 7.04 |
| DA + XBID, seed 45 | €221,540.15 | 66.47 | 4.16% | 7.04 |
| Four auctions | €224,175.90 | 108.75 | 6.81% | 31.35 |
| Four auctions + XBID, seed 43 | €224,966.28 | 61.88 | 3.87% | 11.51 |
| Four auctions + XBID, seed 44 | €224,984.27 | 61.92 | 3.88% | 11.51 |
| Four auctions + XBID, seed 45 | €224,951.22 | 61.92 | 3.88% | 11.51 |

Across the three seeds, adding XBID to DA increased median profit by €2,645.40 and reduced median absolute imbalance by 51.46%. Adding XBID to all four auctions increased median profit by €790.38 and reduced median absolute imbalance by 43.06%. Ending battery inventory was 0.35 MWh in each DA strategy and 2.00 MWh in each four-auction strategy.

### Wear and equivalent cycles

Let $C$ and $D$ be the accumulated AC MWh actually charged and discharged. For this 5 MWh battery the replay reports $N_{\rm AC}=(C+D)/10$. The lifetime reference uses energy inside the cells, so $N_{\rm int}=(\eta_c C+D/\eta_d)/10$. Both denominators use nominal capacity. Repeat optimizations and traded MWh do not increase either count. The final column reprices exactly the same archived dispatch at the new coefficient. Reoptimizing auctions and XBID at that coefficient can also change the underlying dispatch.

| Archived strategy | AC EFC | Internal EFC | Wear booked | Same dispatch at new rate |
|---|---:|---:|---:|---:|
| DA only | 23.4111 | 23.3900 | €3,515.74 | €1,171.91 |
| DA + XBID, each of seeds 43, 44, 45 | 23.1006 | 23.0799 | €3,469.10 | €1,156.37 |
| Four auctions | 26.1028 | 26.0692 | €3,919.96 | €1,306.65 |
| Four auctions + XBID, seed 43 | 25.3142 | 25.2818 | €3,801.54 | €1,267.18 |
| Four auctions + XBID, each of seeds 44, 45 | 25.2713 | 25.2389 | €3,795.09 | €1,265.03 |

All eight archived trajectories stayed below two actual AC EFC on each day. The largest daily total was 1.347 AC EFC. These counts use the realized charge and discharge columns in the two monthly ledgers above.

## What happens at a decision

Let $\tau$ be the start of the current quarter and $j$ a future 15-minute delivery product. Measure commercial quantities in MWh. A sale is positive, a purchase negative, and positive grid flow is export. The binding position $B_j(\tau)$ sums quantities already submitted under the study's guaranteed-fill auction convention and all earlier executed XBID corrections for that exact product. An unsubmitted IDA3 plan can enter the advisory target as a forecast $F_j$; it contributes zero to $B_j$. A forecast sale in another quarter cannot settle the imbalance in $j$. The battery connects the quarters physically by carrying energy forward.

1. At $\tau$, the previous quarter's effective realized PV and the resulting simulated SOC have become available. The replay uses metered PV where available and the configured reconstruction and night-zero rules for designated intervals. The controller locks the greedy tracking target and retained charge, discharge and curtailment instructions for the current quarter. At quarter end, physical execution uses the observed interval-average PV to implement that tracking policy within battery and grid limits. The forecast and realized trajectories can therefore diverge.
2. For the trading decision, take the latest eligible deterministic PV forecast at $\tau$. Use its current-quarter value to project the locked tracking policy to the end of this quarter. Start the advisory optimization from that **projected** SOC in the next quarter. The current quarter's eventual observation enters the following decision. A six-hour publication lag is assumed for weather issues in this study.
3. Plan battery and PV dispatch for all scored quarters with delivery starts after $\tau$ and at or before $\tau+2$ hours. The optimizer chooses battery power and PV utilization even in the commercially closed quarters. Only open products in that horizon can receive an order. A single projected SOC trajectory links them. With no open product or no usable plan, the decision issues no corrections.
4. Book each simulated fill immediately at its own price. At the next quarter-hour, reconstruct the position from the updated ledger and repeat with the then-observed SOC. All eligible products are evaluated from the same advisory solve at a cutoff. There is no separate battery re-solve between fills at that cutoff. [Decision and order logic](../src/simulation/xbid_control.py) · [Physical observation and settlement](../src/simulation/continuous.py)

## Deterministic advisory optimization

**Information and horizons.** Let $i$ denote the quarter starting at the actual information cutoff $\tau$. Its end is $\tau+h$, where $h=0.25$ hours. The MPC has one deterministic forecast scenario with probability one. Its ordered quarter indices are $J_\tau=\{k,\ldots,H\}$, with $k=i+1$ starting at $\tau+h$. The full window has eight future delivery starts, from $\tau+15$ through $\tau+120$ minutes, truncated at the end of the scored study. The product starting exactly two hours ahead needs its full 15-minute energy balance. Its closing SOC boundary is therefore at $\tau+135$ minutes. Only the following subset can receive orders:

$$
T_\tau=\{j\in J_\tau: 0<s_j-\tau\le 2\text{ h},\;
             \text{MI-XBID is open for }j\text{ at }\tau\},
$$

where $s_j$ is the delivery start. All model inputs are fixed using information as of **$\tau$**, although the solver's first battery state represents **$\tau+h$**. For the current quarter the binding target is $B_i/h$ MW and the retained controller commands are already fixed. To construct the projected state, the replay runs its greedy tracking law once with current-quarter **forecast** PV, the observed start-of-quarter energy $E_i$, the retained commands, and the target $B_i/h$. Denote its resulting clipped battery flows by $c_i^{\rm proj},d_i^{\rm proj}$. The initial energy supplied to the MPC is

$$
\widehat E_k=(1-\sigma)^h E_i+h\left(\eta_c c_i^{\rm proj}
                                         -d_i^{\rm proj}/\eta_d\right).
$$

At $\tau+h$ the replay advances the actual battery with the same locked policy and effective realized PV for quarter $i$. This gives the next *observed* state, which can differ from $\widehat E_k$. Forecast PV is AC power from the latest eligible weather issue. The forecast provider verifies issue and availability timestamps against $\tau$; the assumed weather publication lag is six hours and completed-quarter telemetry has zero additional lag. [Current-quarter projection](../src/simulation/xbid_control.py) · [Physical tracking law](../src/simulation/replay.py)

**Inputs and decision variables.** $V_j\ge0$ is forecast mean available PV in MW. The signed inputs $B_j,F_j\in\mathbb R$ are MWh of binding positions and provisional IDA3 quantities respectively. $S_j=B_j+F_j$ is the planning position. An unavailable or inapplicable $F_j$ equals zero. For every $j\in J_\tau$, the solver chooses charge/discharge powers $c_j,d_j\ge0$ in AC MW, charging-mode indicator $z_j\in\{0,1\}$, PV utilization $0\le u_j\le1$, signed grid power $g_j$ in MW, and excess/shortfall $a_j,b_j\ge0$ in MWh. It chooses stored energy $E_j$ at each boundary, including $H+1$. When a midnight target applies, the model also has a nonnegative absolute-deviation variable in MWh. The signed order is constructed **after** the solver returns a usable physical plan.

**Farm physics.** With $P_b=2.5$ MW, $P_{\rm exp}=P_{\rm imp}=6.638$ MW, nameplate energy $E_{\rm nom}=5$ MWh, $\eta_c=\eta_d=\sqrt{0.90}$, and hourly standing-loss parameter $\sigma=0$, the constraints are

$$
\begin{aligned}
E_k &= \widehat E_k, &
0.35 &\le E_j\le4.65 && (j=k,\ldots,H+1),\\
0 &\le c_j\le P_b z_j, &
0 &\le d_j\le P_b(1-z_j) && (j\in J_\tau),\\
E_{j+1} &= (1-\sigma)^h E_j+h(\eta_c c_j-d_j/\eta_d) &&&& (j\in J_\tau),\\
g_j &= u_j V_j+d_j-c_j, &
-P_{\rm imp}&\le g_j\le P_{\rm exp} && (j\in J_\tau).
\end{aligned}
$$

If $V_j=0$, the implementation fixes $u_j=1$ because the forecast grid balance then does not identify a PV setpoint. Both battery powers may be zero. The binary mode excludes simultaneous positive charge and discharge. The grid balance permits a net import, including charging from the grid. The adopted SOC and connection ratings are study assumptions. The month's starting SOC is 50% (2.5 MWh); later days inherit the previous dispatch. The auction optimizer also has a local-day limit of two equivalent full cycles and a 40% (2 MWh) end-of-day planning floor. The cycle limit is scoped to auctions. The XBID adviser uses the SOC box above and a soft terminal penalty; its input supplies no additional hard end-of-horizon equality or floor. [Shared battery equations](../src/optimization/physical.py) · [Study configuration](../configs/research/xbid_farm910_july.yaml)

**Absolute deviations and objective.** Let $G_j=h g_j$ be planned net grid energy in MWh and write $[x]_+=\max(x,0)$. The exact linear representation used by the model is

$$
\begin{aligned}
a_j-b_j &= G_j-S_j,\\
0\le a_j &\le [hP_{\rm exp}-S_j]_+,\qquad
0\le b_j \le [hP_{\rm imp}+S_j]_+.
\end{aligned}
$$

If both $a_j,b_j$ were positive, subtracting their minimum from both preserves their difference and strictly lowers the objective. Hence their minimizing sum is $|G_j-S_j|$. Let $m$ be the next midnight in Europe/Rome. If $\tau<m\le\tau+2\text{ h}$ and the modeled boundaries contain $m$, introduce $v\ge E(m)-2.5$ and $v\ge 2.5-E(m)$, and set $C_m=50v$. Otherwise $C_m=0$. With $w_k=25$ and $w_j=1$ for $j>k$, the mixed-integer linear program minimizes this cost in euros

$$
\min\quad
500\sum_{j=k}^{H}w_j(a_j+b_j)
+c_{\rm wear}\sum_{j=k}^{H} h(c_j+d_j)
+C_m.
$$

The **K25** weight applies to quarter $k$, the first future physical quarter, even though it is gate-closed at $\tau$. One MWh of its absolute deviation carries a €12,500 planning weight. Subsequent quarters use €500/MWh. The midnight term equals €50 per MWh of absolute deviation from 2.5 MWh. At 21:45 local, midnight is 135 minutes away and carries zero weight, even though it is the end of the final modeled product. At 22:00 the term activates at midnight and the plan can extend beyond it. At 23:45 midnight coincides with the *projected initial state*, so its value is fixed during the solve. The rates for actual grid imports and advisory import cost are zero in July. With a positive import fee the model would add $c_{\rm imp}\sum_j h[-g_j]_+$. The objective excludes XBID revenue, trading fees, curtailment charges and realized imbalance prices.

The 6,000-cycle reference is a proxy for full nominal internal-energy cycles at 100% depth to 80% residual capacity. A full internal cycle requires $E_{\rm nom}/\eta_c$ AC MWh in and supplies $E_{\rm nom}\eta_d$ AC MWh out. BloombergNEF's 2025 stationary-storage pack price of \$70/kWh gives $70/1.1637=60.153$ €/kWh at the publication-date ECB exchange rate. The 5 MWh pack costs €300,764.80. Spreading this across $6000\times5\times(1/\eta_c+\eta_d)=60{,}083.28$ AC MWh gives **€5.005799 per MWh of AC charge plus discharge** in auction planning, advisory planning and realized wear. The throughput model assigns one replacement cost to cycling over the reference lifetime. The separate linear-SOH model also accounts for calendar aging and changes in available capacity. [SOH calibration and sources](linear_soh_calibration.md) · [Coefficient calculation](../src/optimization/degradation.py)

The archived July comparison used the same pack price and a reference of 2,500 cycles at 80% depth, yielding €15.017397/MWh. Its adviser planned through the remainder of the day and extended through a later open product when necessary. It valued 50% SOC at the final modeled boundary of every solve. The advisory solver uses a ten-second limit and a relative MIP gap target of $10^{-4}$. A validated time-limited incumbent can determine the orders. [Advisory model and validation](../src/optimization/mpc.py)

**Realized dispatch.** At delivery the greedy tracker works from the binding grid target, the effective realized PV, the retained commands and the actual SOC. It first releases scheduled curtailment when needed, selects feasible battery power to close the remaining tracking error, and curtails excess PV beyond the ability to charge. Where possible it reduces discharge or increases charge to recover curtailed PV while preserving grid flow. The battery energy update and connection protections apply to that dispatched outcome. The MPC setpoints supply the forecast calculation only. [Realized control](../src/simulation/replay.py)

The equal-weight all-day study sets $w_j=1$ for every forecast quarter, including the first one after the projected current quarter. Each MWh of absolute forecast imbalance therefore costs €500 in any quarter. The first-quarter priority is the only change to the advisory objective relative to the all-day K25 study. Both use the same throughput charge and the same 50% SOC valuation at the end of each solve. [Equal-weight configuration](../configs/research/xbid_farm910_july_all_day_equal_weight.yaml)

## Auction gates and the provisional IDA3 order

For delivery day $D$, the study issues auction submissions 15 minutes before the formal gate. Signed quantities become binding at the study submission time under its guaranteed auction-fill assumption. Clearing prices and auction cash enter the ledger on publication. At each participating gate the farm reoptimizes available auction decisions, carrying forward its own physical SOC and binding positions, including earlier XBID fills. Forecasts of later auction decisions can change. A canceled gate is skipped. The historical July inputs identify the July 13 IDA3 and July 16 IDA1 cancellations. [Auction engine](../src/simulation/continuous.py) · [Configured auction calendar](../configs/standard.yaml)

| Auction | Study submission, Rome time | Formal gate | Result time used in the replay | Delivery products |
|---|---|---|---|---|
| DA | 11:45 on $D-1$ | 12:00 | 13:30 on $D-1$ (study assumption) | All of $D$ |
| IDA1 | 14:45 on $D-1$ | 15:00 | 15:30 on $D-1$ | All of $D$ |
| IDA2 | 21:45 on $D-1$ | 22:00 | 22:30 on $D-1$ | All of $D$ |
| IDA3 | 09:45 on $D$ | 10:00 | 10:30 on $D$ | 12:00 through 23:45 on $D$ |

After the IDA2 solve has submitted, the saved plan contains the forecast signed IDA3 quantity for each eligible afternoon product. In the four-auction XBID arm this becomes $F_j$ while IDA3 is scheduled and unsubmitted. The controller evaluates the source snapshot for the product's own delivery date and enforces its information cutoff. Outside the eligible afternoon set, on a recorded IDA3 cancellation, and once IDA3 becomes binding, $F_j=0$. No fee, cash or actual delivery obligation arises from $F_j$. At a shared timestamp, auction submission events precede physical-control and XBID decisions. At **09:45** that ordering puts the submitted IDA3 quantity into $B_j$ and removes the forecast from $F_j$, although the price may still be unknown. [Provisional-position rules](../src/simulation/realtime_control.py) · [Event ordering](../src/simulation/events.py)

With the two-hour physical window, the last cutoff before the 09:45 submission is 09:30 and its last delivery start is 11:30. The earliest IDA3 product starts at noon. **No provisional IDA3 quantity enters the two-hour morning battery plan or order calculation on this July timetable.** Submitted IDA3 quantities enter as binding commitments as soon as their products come into the window. Noon first enters at 10:00, during the afternoon XBID pause, and reopens for trading at 10:30. The earlier day-long planner could already reserve energy at 09:30 for a provisional 13:00 sale, so the archived numbers include that possible indirect effect. [GME phase timetable](https://www.mercatoelettrico.org/Portals/0/Documents/en-US/20260113DTF03rev14MPE_en.pdf)

## From feasible dispatch to a signed order

For each $j\in T_\tau$, take the *solved* values of $G_j,u_j,c_j,d_j$. The baseline residual, curtailed PV, headroom, recoverable PV and unconstrained order are respectively

$$
\begin{aligned}
R_j &=G_j-S_j,                         & K_j &=h(1-u_j)V_j,\\
H_j^{\rm grid} &=[hP_{\rm exp}-G_j]_+, &
A_j &=\min(K_j,H_j^{\rm grid}),\\
Y_j &=G_j+A_j,                          & D_j &=Y_j-S_j=R_j+A_j .
\end{aligned}
$$

These are all MWh. $Y_j$ is forecast grid energy after releasing as much planned curtailment as the connection allows **with the battery trajectory held fixed**. To see why it is physically attainable *under the forecast*, fix $c_j,d_j$ and choose a release $\alpha\in[0,A_j]$. For $V_j>0$, the revised utilization $u'_j=u_j+\alpha/(hV_j)$ lies in $[0,1]$ because $\alpha\le K_j$. Grid energy rises by exactly $\alpha$ and stays below the export limit because $\alpha\le H_j^{\rm grid}$. SOC is unchanged. For $V_j=0$, $K_j=A_j=0$. The policy uses the upper endpoint $\alpha=A_j$ to size its order. This incorporates the opportunity to sell forecast PV that the advisory plan would curtail to track the existing position.

At an exact optimum of this deterministic adviser, a strict shortfall $R_j<0$ implies $A_j=0$. If both $-R_j$ and $A_j$ were positive, increasing PV utilization by the equivalent of $\min(-R_j,A_j)$ MWh would reduce the imbalance penalty at that quarter and preserve every battery state, power bound and other objective term. This explains the two common order patterns: sell PV that was curtailed to track the existing sale, or buy back a deficit that remains after available PV has been used. The implemented arithmetic also handles numerical tolerances and a usable incumbent.

A full fill must also protect the commercial connection limits against later changes to the provisional IDA3 plan. Define $L_j=-hP_{\rm imp}-B_j$ and $U_j=hP_{\rm exp}-B_j$. Let $\ell=0.025$ MWh be the tradable lot (0.1 MW for PT15), and write $\operatorname{clip}(x,l,r)=\min(r,\max(l,x))$. The exact sequence is

$$
\widetilde D_j=\operatorname{clip}(D_j,L_j,U_j),\qquad
q_j=\operatorname{sgn}(\widetilde D_j)\,\ell
        \left\lfloor |\widetilde D_j|/\ell\right\rfloor .
$$

The implementation adds $10^{-10}$ to the lot count before flooring to handle floating-point representations of exact lots. A positive $q_j$ requests a farm sale; a negative $q_j$ requests a farm purchase. A zero request submits nothing. For an initially feasible binding position, $0\in[L_j,U_j]$. Thus $q_j$ is equivalently the solution to the **one-sided nearest feasible lot** problem

$$
\min_{x\in\ell\mathbb Z}|D_j-x|
\quad\text{subject to}\quad
L_j\le x\le U_j,\qquad
\min(0,D_j)\le x\le\max(0,D_j).
$$

On the segment from $0$ to $D_j$, distance to $D_j$ decreases monotonically as the magnitude of $x$ increases. Clipping selects the furthest allowable correction along that segment; flooring gives its largest whole-lot magnitude. For instance, a desired sale of 0.023 MWh submits zero even though rounding to the nearest unrestricted lot would submit 0.025 MWh. The no-overshoot condition is part of this policy. No price rank or expected cash benefit enters the size calculation. [Order construction](../src/simulation/xbid_control.py) · [Lot rounding](../src/simulation/xbid_market.py)

**What the correction can achieve.** Let $f_j$ be the signed quantity that actually fills at this cutoff. Before new facts arrive the binding position becomes $B_j+f_j$; the contemporaneous planning position becomes $S_j+f_j$. If the adviser kept $u_j$ and both battery powers unchanged, the resulting *planning* error would be $R_j-f_j$. If it instead released $\alpha$ MWh of curtailed PV, the error would be

$$
e_j(\alpha,f_j)=G_j+\alpha-(S_j+f_j)=R_j+\alpha-f_j,\qquad 0\le\alpha\le A_j .
$$

With full recoverable release this is exactly $D_j-f_j$. The closest forecast match using *only* release and unchanged battery powers uses $\alpha^*=\operatorname{clip}(f_j-R_j,0,A_j)$; it achieves zero exactly when $f_j\in[R_j,D_j]$. Since the fill lies between zero and $q_j$ and $q_j$ lies between zero and $D_j$, $|D_j-f_j|\le |D_j|$ under these assumptions. Without limiting commercial bounds, a full fill leaves less than one lot of error against $Y_j$; a thin archive pool or a binding connection limit may leave more.

This formula measures error against the *same release and same forecast* before and after the trade. If $F_j\ne0$, error against the immediately **binding** position is $e_j(\alpha,f_j)+F_j$. Subsequent auctions can revise $F_j$, realized PV can differ, and the greedy tracker can choose a different battery action. Consequently the inequality for $|D_j-f_j|$ gives no monotonic guarantee for realized absolute imbalance, profit, battery throughput or curtailment. Joint optimization over quotes and battery controls would be a different decision problem. In this replay the MPC first finds physical controls under fixed $S_j$; the order rule and the execution model then map that plan to a revised ledger.

## Repeated trades for one delivery quarter

A 15:00 delivery product can receive orders at 13:00, 13:15, 13:30, 13:45, 14:00 and 14:15 in the ordinary July afternoon session. Its gate closes at 14:30. Every decision rebuilds the binding position for that product from auction commitments and all prior net XBID fills. A partial fill changes the next calculation by the filled amount. The unfilled remainder expires at that cutoff.

For example, in the all-day, 6,000-cycle DA + XBID run (seed 43), the July 2 08:45 product had an initial binding sale of 0.30792 MWh. The simulated 06:45 sale of 0.175 MWh raised the position to 0.48292 MWh. The 08:00 sale of 0.125 MWh for the same product raised it to 0.60792 MWh. [All-day July execution results](results/xbid_farm910_july_2026_all_day_6000efc/summary.md)

## Worked example at 13:00 CEST on 8 July 2026

The following numbers are **illustrative**, chosen to show both sides of the market. The gate calendar and the farm's 6.638 MW export limit are the study inputs. At 13:00, the delivery quarters starting at 13:00, 13:15 and 13:30 have closed. Eligible starts run from 13:45 through 15:00, inclusive. The forecast plan begins at 13:15, so the battery can reserve energy for two closed quarters before the first tradable one. Under the configured six-hour lag, the day's 06:00 UTC weather issue becomes available at 14:00 CEST, after this decision. [July market timetable](https://www.mercatoelettrico.org/Portals/0/Documents/en-US/20260113DTF03rev14MPE_en.pdf)

| Delivery start, CEST | Binding export | Planned export | Planned curtailment | Recoverable PV | Desired trade | Requested trade |
|---|---:|---:|---:|---:|---:|---:|
| 13:45 | 0.800 | 0.800 | 0.230 | 0.230 | +0.230 | +0.225 |
| 14:00 | 0.800 | 0.655 | 0.000 | 0.000 | −0.145 | −0.125 |

All entries after the first column are MWh. Maximum quarter-hour export is $6.638\times0.25=1.6595$ MWh. For 13:45 the available headroom is $1.6595-0.800=0.8595$ MWh. The forecast battery plan can track the original position exactly by curtailing 0.230 MWh. Releasing that PV supports a 0.225 MWh sale after rounding. Suppose the sampled historical **bids** are 0.100 MWh at €80/MWh followed by 0.200 MWh at €78/MWh. The simulator fills 0.100 and 0.125 MWh. Gross cash is $0.100\times80+0.125\times78=€17.75$. The updated export commitment is **1.025 MWh**, leaving a forecast 0.005 MWh surplus if the recoverable PV is released. The second record's unused 0.075 MWh retires.

For 14:00 the expected shortfall is 0.145 MWh and the plan already uses all forecast PV. The 0.125 MWh buy request is the largest whole-lot amount within that shortfall. Suppose the only sampled historical **offers** are 0.075 MWh at €82/MWh and 0.025 MWh at €84/MWh. The farm buys only 0.100 MWh, spends €8.25 before fees and reduces its binding export commitment to **0.700 MWh**. Expected deliverable export of 0.655 MWh leaves a 0.045 MWh deficit. The unfilled 0.025 MWh of the request creates no commitment. At 13:15 the farm can reassess the 14:00 product using new information and unused eligible records. The 13:45 product reaches its gate at 13:15 and cannot receive another trade.

## Two simulated trades from the four-auction run

Both trades below come from seed 43 on **2 July 2026**. Times are local. The prices and record sizes come from the accepted-trade archive. The fills and cash describe what the farm did in the replay. [Source records and decision quantities](results/xbid_farm910_july_2026_four_auctions/execution_examples.csv)

| Decision → delivery | Binding sale before | Planned export | Recoverable PV | Signed request | Signed fills at €/MWh | Binding sale after |
|---|---:|---:|---:|---:|---|---:|
| 06:15 → 08:15 | 0.1606 | 0.1606 | 0.1486 | +0.125 | +0.025 at 120.00, +0.100 at 130.00 | 0.2856 |
| 19:15 → 21:15 | 0.5802 | 0.0228 | 0 | −0.550 | −0.025 at 171.00, −0.125 at 165.99, −0.400 at 170.99 | 0.0302 |

At 06:15 the planned grid export already covered the sale. The adviser found 0.1486 MWh of PV that could also be exported, rounded the request to 0.125 MWh and collected **€16.00**. The eligible historical bids totaled 17.5 MWh. At 19:15 the deficit was 0.5573 MWh. The adviser bought back 0.550 MWh for **€93.42**, leaving a small positive sale. The last sampled sell record had 1.275 MWh of historical volume. Taking 0.400 MWh completed the request, so the proxy retired the record's remaining 0.875 MWh. Each position in the final column is the commitment immediately after that decision. Later cutoffs can revise it again.

## Which historical records can supply a simulated fill

GME organizes continuous order books by product and bidding zone. A live sale could hit accessible bids at or above a chosen limit, subject to available quantity and time priority. The public archive exposes the outcome of other participants' orders. It records award side, price, quantity and a match timestamp, but does not reconstruct the book visible at a past decision instant. **This replay uses an accepted award as a proxy for one possible counterparty at the recorded price.** It makes no limit-price choice, assumes the sampled quantity can still be used within the lookback, and assigns historical price and size jointly. A sell at a negative price pays cash; a buy at a negative price earns cash before fees. [GME matching rules, Article 54](https://gme.mercatoelettrico.org/Portals/0/Documents/en-us/20250101_Testo_Integrato_ME_En.pdf) · [Public data dictionary](https://www.mercatoelettrico.org/en-us/Home/Results/Electricity/MI/MI-XBID/Download/Download?valore=TuttoXBID)

For a July delivery day $D$, phase I runs from 15:30 inclusive to 21:40 exclusive on $D-1$. Phase II opens at 22:30 on $D-1$. A product starting before noon remains in phase II until 30 minutes before its own start. For a product starting at or after noon, phase II ends at 09:40 on $D$, and phase III runs from 10:30 until 30 minutes before delivery. **At 09:45 the afternoon products are already paused, while eligible morning products remain open.** At that decision, 10:15 is exactly at its gate and 10:30 can still trade. At 10:30 a reopened noon product is calendar-eligible but has no earlier award in its just-opened phase. A late-evening decision can include next-day products once their relevant phase has opened. All eligibility checks use the delivery product's own calendar and Rome local time. [GME phase timetable](https://www.mercatoelettrico.org/Portals/0/Documents/en-US/20260113DTF03rev14MPE_en.pdf)

For each request, the simulator applies these rules.

1. Select NORD PT15 records for the exact delivery start. A positive farm sale consumes a historical **buy** leg (a bid). A negative farm purchase consumes a historical **sell** leg (an offer).
2. For active phase opening time $a$, include award times $e$ satisfying $\max(a,\tau-60\text{ min})\le e<\tau$. An award exactly 60 minutes old can qualify; one stamped exactly at the decision cannot. A previous phase's records cannot cross a closure into a reopened book. July archive award quantities are in MW; multiply by 0.25 hours to obtain MWh.
3. Generate a reproducible uniform permutation of eligible, unretired opposing records. The draw depends on the arm's seed, decision time, product start and farm side. Each record has equal selection probability in the permutation, independent of its volume or price. Work through that ordering until the request is satisfied or the records run out. At each record fill the smaller of remaining order lots and that record's awarded lots. Book the signed fill times that record's price.
4. Retire the **entire selected record** immediately, even following a partial use. At equal product, award time and price the archive may show both local sides of the same trade and supplies no common exchange execution ID. The first selected side locks the entire group to that historical side for the rest of this arm. Other unused records on that side can still be selected once. The lock can exclude independent opposing trades sharing the timestamp and price; it prevents claiming both legs as independent simulated counterparties.
5. Preserve genuine multiple awards of one order. Same-source occurrences with identical economic fields receive distinct occurrence ordinals. Overlapping copies from different archive sources use the greatest within-source multiplicity, with a deterministic source tie-break. Retirement and side locks persist across quarter-hour updates and replay resumes. Each execution seed runs a separate counterfactual trajectory with its own consumption state. [Pool construction, sampling and checkpoints](../src/simulation/xbid_market.py)

### The fill recursion in lots

At cutoff $\tau$ let $\mathcal C_j$ be the filtered set of historical opposing records defined above after applying all prior row retirements and mirror-group locks **within this replay arm**. If $q_j=0$ or $\mathcal C_j$ is empty, $f_j=C_j^{\rm XBID}=0$. Otherwise set $s=\operatorname{sgn}(q_j)$, $n_0=|q_j|/\ell$ and draw a uniform permutation $\pi$ of $\mathcal C_j$ using the seed, cutoff, delivery product and farm side. The code derives a SHA-256 key for that tuple and seeds PCG64 from its first 128 bits. A record $r$ has historical price $p_r$ in €/MWh and nonnegative integer capacity $m_r=Q_r^{\rm MW}/0.1$ in lots. For successive records until $n_t=0$ or exhaustion,

$$
k_t=\min(n_{t-1},m_{\pi_t}),\qquad
n_t=n_{t-1}-k_t,\qquad
f_{j,t}=s\ell k_t,\qquad
C_{j,t}=p_{\pi_t} f_{j,t}.
$$

The execution bars future use of *all* $m_{\pi_t}$ lots from that selected occurrence. A final partial assignment produces $k_t$ filled lots and $m_{\pi_t}-k_t$ retired unused lots. It also locks the product/time/price group to the historical side just consumed. Both updates persist even when an overlapping lookback contains the same record again. Summing gives $f_j=\sum_t f_{j,t}$, gross cash $C_j^{\rm XBID}=\sum_t C_{j,t}$, and outstanding unfilled request magnitude $\ell n_{\rm end}$. That remainder expires without a cash or position entry. For $f_j\ne0$, $C_j^{\rm XBID}/f_j$ is the volume-weighted execution price. The sampling scheme randomizes which records appear first; the archive price and quantity stay paired. [Sampling and retirement](../src/simulation/xbid_market.py)

## Delivery, cash and evidence

At delivery the greedy target for product $j$ is $B_j^{\rm final}/h$, including every fixed auction quantity and simulated fill. With realized net grid power $g_j^{\rm real}$, the signed imbalance is $h g_j^{\rm real}-B_j^{\rm final}$. The replay settles that signed MWh against the realized NORD imbalance price. It books auction quantities at their respective clearing prices, each XBID fill at its own source award price, applies the modeled transaction fees and deducts throughput wear. The €500/MWh advisory penalty and the soft terminal penalty influence the plan but are absent from realized settlement cash. Volumes, absolute imbalance, curtailment and cash can therefore move in different directions across arms. [Continuous settlement and ledger](../src/simulation/continuous.py) · [Fee accounting](../src/transaction_fees.py)

In ledger notation, let $T_j^a$ be the signed quantity of auction $a$ for product $j$, $p_j^a$ its actual publication price, and $f_{jmt}$ the signed XBID fill at decision $m$, historical record $t$, with archive price $p_{jmt}$. At settlement,

$$
\begin{aligned}
B_j^{\rm final}&=\sum_a T_j^a+\sum_{m,t}f_{jmt}, &
I_j &= h g^{\rm real}_j-B_j^{\rm final},\\
C_j^{\rm market}
&=\sum_a p_j^aT_j^a+\sum_{m,t}p_{jmt} f_{jmt}+p_j^{\rm imb} I_j .
\end{aligned}
$$

Here $p_j^{\rm imb}$ is the realized single imbalance price. The first term is auction cash, the second XBID execution cash, the third imbalance settlement. Subtract accrued transaction fees, realized charge-plus-discharge AC wear and any configured import cost to obtain operating profit; the July import charge and ex-post imbalance penalty are both zero. Unsubmitted provisional quantities contribute to none of these ledger terms. Positive cash is a receipt and negative cash is a payment.

Each XBID arm writes `csv/xbid_decisions.csv` with observed and projected SOC, forecast vintage and availability, solver outcome and counts of provisional orders in the advisory and tradable horizons. For the revised policy it also records the number of modeled quarters, the exact inventory-target boundary, its forecast SOC and its planning cost. `csv/xbid_provisional_ida3.csv` gives product-level IDA2 source cutoffs and signed quantities. `csv/xbid_requests.csv` records the binding position, provisional order, forecast grid MWh, recoverable curtailment, signed intent, rounded request, available proxy volume and fill. `csv/xbid_fills.csv` links each simulated trade to its archive leg, original event time, side, price, quantity, occurrence, mirror group and fee. [Controller output definitions](../src/simulation/xbid_control.py)

To run both revised July comparisons, set `DATA_ROOT` to the project data directory. The matched launcher prepares the common inputs once, runs eight distinct trajectories and verifies a copy of the integrated all-auction control for the second report. All arms use the revised wear charge. The command allows up to eight workers and two solver threads per worker. Omitting `--run` performs the input checks alone. Revision `d3a88848` contains the archived policy.

```bash
python scripts/run_xbid_participation.py --data-root "$DATA_ROOT" --comparison matched --workers 8 --run
```

For the all-day adviser with the same wear rate, select its archived horizon and end-state settings explicitly.

```bash
python scripts/run_xbid_participation.py --config configs/research/xbid_farm910_july_all_day.yaml --data-root "$DATA_ROOT" --comparison matched --workers 8 --run
```

To reproduce the equal-weight comparison, use `configs/research/xbid_farm910_july_all_day_equal_weight.yaml` with the same command. For farm 910 in July, removing the first-quarter premium reduced median four-auction XBID profit by €232.86 and absolute imbalance by 2.15 MWh relative to K25. Against four auctions alone, the equal-weight adviser gained €1,386.44 and avoided 67.54 MWh of absolute imbalance. [July results and matched-seed comparisons](results/xbid_farm910_july_2026_all_day_6000efc_equal_weight/summary.md)
