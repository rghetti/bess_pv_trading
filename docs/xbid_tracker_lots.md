# Farm 910 · July 2026 · XBID orders sized with the greedy tracker

This experiment chooses signed XBID increments directly. Each candidate changes the commitments that the greedy tracker will try to deliver. The archived adviser optimized a future battery dispatch and converted its residual and recoverable curtailment into orders. Both replays dispatch the real battery with the same greedy policy and reoptimize subsequent participating auctions from their own realized state.

## One decision, from forecast to order

Consider a single adviser invocation at time $t$, the start of an Italian delivery quarter. The decision is a vector of orders submitted **now** for several future products. Repeat this calculation at the next quarter-hour with updated state, positions, forecasts and eligible historical volume. This is receding-horizon control over **commercial positions**. Battery charge and discharge are outputs of the greedy controller embedded in the calculation.

### The clocks

| Quantity | What it controls in the July study |
|---|---|
| 15 minutes | Time between decisions and duration $h=0.25$ h of a delivery product. |
| Three hours forward | Candidate delivery starts satisfy $t<s_j\le t+3\,\mathrm{h}$. Gates and available volume further restrict the orders. |
| One hour backward | An eligible historical print at $u$ must satisfy $\max(t-1\,\mathrm{h},o_j)\le u<t$, where $o_j$ is the opening of the product’s current phase. |
| Physical planning horizon | The physical rollout starts at $t+h$. Its last boundary is the later of the next Italian midnight and the end of the last open product in the three-hour trading window, restricted to delivery intervals covered by the study. |

Let $\mathcal O_t$ be the set of covered future product starts within three hours whose session is open **at decision time** $t$. Let $m(t)$ denote the next midnight in Europe/Rome. When $\mathcal O_t$ is nonempty, the terminal time, the set of modeled quarter starts, and the number of future quarters are

$$
T_t=\max\!\left(m(t),\max_{s\in\mathcal O_t}(s+h)\right),\qquad
H_t=\{t+h,t+2h,\ldots,T_t-h\},\qquad
N_t=\frac{T_t-t}{h}-1.
$$

The locked quarter $[t,t+h)$ is projected separately. Every subsequent quarter in $H_t$ contributes forecast imbalance, wear and curtailment and carries the battery state forward, including quarters with no available trades. The 50% SOC penalty is applied **once**, at $T_t$. A product’s session being open is enough to determine $T_t$, even if the historical pool contains zero usable lots for it. Actually trading requires at least one usable lot. If $\mathcal O_t$ is empty, the adviser skips the solve and the real-time tracker continues operating.

The commercial window contains at most twelve future starts. In July the thirty-minute gate closes exactly thirty minutes before delivery, so at quarter-hour decision times the earliest possible start is $t+45$ minutes and at most ten starts are open. At the other end, a product starting exactly three hours ahead delivers for another fifteen minutes. The current solve can submit orders only for opportunities available now. It assumes zero additional orders at future decision times. Fifteen minutes later the adviser revisits that assumption with the updated book, commitments and state.

These are recorded cutoffs from the July 2 DA + XBID trajectory, seed 45. All times are local Italian time. The counts in the second column reflect the phase and gate before applying the historical liquidity filter.

| Decision time $t$ | Open product starts within 3 h | Future physical rollout | $N_t$ |
|---|---:|---|---:|
| 00:00 | 10 | 00:15 to 00:00 next day | 95 |
| 10:00 | 5 | 10:15 to 00:00 next day | 55 |
| 12:00 | 10 | 12:15 to 00:00 next day | 47 |
| 21:30 | 10 | 21:45 to 00:45 next day | 12 |
| 21:45 | 6 | 22:00 to 00:00 next day | 8 |
| 22:30 | 10 | 22:45 to 01:45 next day | 12 |

At noon the farm could change positions only for starts from 12:45 through 15:00. The effect of those orders on battery inventory could still improve or worsen its ability to deliver an evening commitment. At 21:30, tomorrow’s 00:30 product was still open and extends this solve through 00:45. At 21:45 the evening auction suspension excludes tomorrow’s products, leaving midnight as the endpoint. At 22:30 tomorrow’s products reopen. The shortened July 1–15 replay includes delivery through July 15 at 23:45 and ends at midnight entering July 16. Its July 15 evening adviser can only trade the remaining July 15 products.

For example, at **09:30** in July a 12:00 product is 2½ hours ahead and can still trade in phase II. At **10:00** that product is suspended for IDA3, so even a 09:35 trade cannot supply a new simulated fill. At **10:30** phase III opens and only prints from the new phase can be matched. With the strict historical cutoff, a print at 10:30 first becomes usable at a later decision. [Product calendar and matching](../src/simulation/xbid_market.py) · [Adviser entry point](../src/simulation/xbid_control.py)

### Known inputs and signed trade increments

For future interval $j$, write $B_j$ for already binding signed energy in MWh. Positive means a net sale, negative a net purchase. It includes all submitted auction quantities for that delivery quarter and earlier XBID fills. Denote by $A_j$ the incremental IDA3 order anticipated in the latest eligible IDA2 plan. It applies only to IDA3-eligible products if the farm participates in IDA3, that auction is available, and its order has yet to be submitted. The DA-only trajectory has $A_j=0$. Denote the cutoff-specific forecast of available PV power by $v_j$ in MW. It uses farm 910’s selected neural model, **four_cycle_tcn_core_029**, and weather vintages available by the cutoff. Model selection was retrospective. Physical delivery uses curated realized generation.

**Across midnight.** Each quarter inherits the market phase and auction ledger of **its own delivery date**. For delivery date $D$, phase III opens at 10:30 on $D$ and covers delivery from noon to midnight that day. On the evening before $D$, early-morning products of $D$ can trade in their own phase I (15:30–21:40) and then in phase II (from 22:30), subject to the gate and available lots. Thus one decision can see phase III for a product delivered tonight and phase I or II for a product delivered tomorrow. [GME technical timetable, section 3](https://www.mercatoelettrico.org/Portals/0/Documents/en-US/20260113DTF03rev14MPE_en.pdf)

In the four-auction replay, DA, IDA1 and IDA2 for $D$ are submitted at 11:45, 14:45 and 21:45 respectively on $D-1$. The replay assumes guaranteed execution of these auction quantities. Each quantity is binding at submission, including the interval before its price is published. Before IDA2 submission, the next-day baseline consists of DA, IDA1 and prior XBID fills. The adviser assumes no future IDA2 increment in this solve. After submission it includes the actual signed IDA2 increment. Provisional IDA3 quantities from the IDA2 plan only cover afternoon delivery, so they contribute zero to the next-day early-morning quarters reachable in this three-hour window. [Binding-position calculation](../src/simulation/continuous.py) · [Auction schedule](../src/markets.py)

For example, take the July 3 **00:30–00:45** product in the four-auction trajectory, seed 45. Figures are signed MWh as seen by the July 2 evening decisions, before any new order at the listed cutoff.

| Cutoff on July 2 | Product phase | DA | IDA1 | IDA2 | Prior net XBID fills | Binding position $B_j$ |
|---|---|---:|---:|---:|---:|---:|
| 21:30 | I for July 3 | +1.6595 | 0 | Pending | 0 | +1.6595 |
| 22:30 | II for July 3 | +1.6595 | 0 | −0.9595 | −0.7000 | 0 |

At 21:30 the farm bought 0.7000 MWh for this product. IDA2 then bought back the remaining 0.9595 MWh at its submission. At 22:30 both purchases are part of the starting position. The session is open at that instant, but the strict earlier-print rule gives zero executable phase-II lots until a subsequent decision observes eligible prints.

Let $U_j^b$ and $U_j^s$ count the lots that the farm can respectively **buy** and **sell** at this cutoff. Buying uses historical sell-side awards and selling uses buy-side awards. Counts reflect the replay’s single-use and mirror-group rules. Both bounds are zero for closed or out-of-window products.

The Gurobi decision is the signed integer $n_j$, with lot size $L=0.025$ MWh, equivalent to 0.1 MW over one quarter. The new order and its two relevant positions are

$$
x_j=L n_j,\qquad B_j^{\rm new}=B_j+x_j,\qquad Q_j=B_j+x_j+A_j.
$$

$B_j^{\rm new}$ is the binding position **if the order fills**. $Q_j$ is the forecast position used to estimate future dispatch. A submitted position of 0.513 MWh plus one sale lot becomes 0.538 MWh. Existing positions retain their original precision.

The constraints are

$$
-U_j^b\le n_j\le U_j^s,\qquad
-hP^{\rm imp}\le B_j+Ln_j\le hP^{\rm exp}.
$$

$P^{\rm imp}$ and $P^{\rm exp}$ are the positive import and export ratings of the shared point of interconnection. The binding-position restriction is independent of the uncertain $A_j$. With a single signed integer the farm chooses at most one direction per product per decision. At a later cutoff, the farm can adjust that same product again, including reversing an earlier fill. [Provisional IDA3 calculation](../src/simulation/realtime_control.py) · [Integer bounds and model](../src/optimization/xbid_tracker.py)

## How a candidate order produces a physical trajectory

### Initial condition

The current quarter’s grid target and retained actuator commands have already been issued. Starting from observed battery energy at $t$, run the actual greedy controller once for this quarter using its **forecast** PV. Its closing internal energy is $E_1$, the initial state of the first optimizable future quarter. Every candidate trade vector uses this same $E_1$. At settlement the current quarter is independently dispatched using its realized curated PV, so realized closing energy can differ from $E_1$.

### Greedy dispatch in every future quarter

Use positive grid power for export. Set the forecast grid tracking target to $r_j=Q_j/h$ MW. Let $[z]_+=\max(z,0)$, $P$ be the battery’s AC power rating, $E_{\min},E_{\max}$ its internal energy bounds, $\eta_c,\eta_d$ its one-way efficiencies, and $\sigma$ its fractional hourly self-discharge. Retained energy at the start of the battery transition is $\bar E_j=(1-\sigma)^h E_j$.

For farm 910, nominal capacity is **5 MWh**, $E_{\min}=0.35$ and $E_{\max}=4.65$ MWh, $P=2.5$ MW, and $P^{\rm imp}=P^{\rm exp}=6.638$ MW. Both one-way efficiencies are $\sqrt{0.9}$ and $\sigma=0$. Each trajectory begins July at 50% SOC, while subsequent optimization steps start from that trajectory’s carried state. The two-EFC daily constraint applies in auction planning; the real-time tracker in this study has no additional daily cycle cap. [Study configuration](../configs/research/xbid_farm910_july_tracker_lots_3h.yaml) · [Farm and battery parameters](../configs/standard.yaml)

The tracker first absorbs the surplus $[v_j-r_j]_+$ or supplies the deficit $[r_j-v_j]_+$ as far as its power and stored energy permit. Its charge $c_j^0$, discharge $d_j^0$, curtailed PV $k_j^0$ and resulting grid flow $g_j^0$ are all in MW:

$$
\begin{aligned}
c_j^0 &= \min\left([v_j-r_j]_+,P,\frac{[E_{\max}-\bar E_j]_+}{h\eta_c}\right),\\
d_j^0 &= \min\left([r_j-v_j]_+,P,\frac{[\bar E_j-E_{\min}]_+\eta_d}{h}\right),\\
k_j^0 &= \min\big(v_j,[v_j-r_j]_+-c_j^0\big),\\
g_j^0 &= v_j-k_j^0+d_j^0-c_j^0 .
\end{aligned}
$$

These equations give the net result of the configured greedy policy, including releasing scheduled curtailment and using charge headroom to recover PV. The charge and discharge terms cannot both be positive. A negative grid target can cause grid charging; the cap $k_j^0\le v_j$ ensures only actual forecast PV can be spilled. The retained auction commands enter the current-quarter projection. Under this tracker’s recovery rules, future net dispatch for the fixed-throughput battery is determined by target, PV and state as above. The parity tests compare this simplification with the execution routine using nonzero retained commands.

The physical connection protection also applies when a provisional IDA3 quantity pushes the forecast target beyond the rating. Let $a_j=[-P^{\rm imp}-g_j^0]_+$ be excess import, $b_j=[g_j^0+a_j-P^{\rm exp}]_+$ excess export, and $m_j=\min(d_j^0,b_j)$. The protected flows and state transition are

$$
\begin{aligned}
c_j&=c_j^0-a_j, &d_j&=d_j^0-m_j, &k_j&=k_j^0+b_j-m_j,\\
g_j&=g_j^0+a_j-b_j, &
E_{j+1}&=\bar E_j+h\eta_c c_j-hd_j/\eta_d .
\end{aligned}
$$

Thus excess import reduces charge. Excess export first reduces discharge and then increases PV curtailment. Model imbalance is $I_j=hg_j-Q_j$ MWh. A negative value is a shortfall. Once the lot vector is chosen, these equalities determine every subsequent state. The adviser cannot preserve battery energy in a closed quarter by inventing a different discharge command. [Physical tracker](../src/simulation/replay.py) · [MILP graph and independent replay](../src/optimization/xbid_tracker.py)

## What the optimizer values

The first objective minimizes the following planning cost in euros over all modeled quarters $H_t$:

$$
J_1=500\sum_{j\in H_t}|I_j|
+w h\sum_{j\in H_t}(c_j+d_j)
+50\left|E_T-2.5\right|,
\qquad w\simeq5.005799\;\mathrm{EUR/MWh}.
$$

The three terms price absolute imbalance in MWh, AC battery throughput in MWh, and internal stored-energy deviation in MWh. At a 6,000-cycle reference lifetime, charging 1 AC MWh and later discharging 1 AC MWh costs about €10.01 in wear. The soft 2.5 MWh target is 50% of nominal capacity and is valued at the final boundary of this solve, which can be after midnight. Missing the target by 0.1 MWh costs €5. The €500 imbalance weight and €50 inventory value guide planning; realized profit uses the actual settlement ledger. The July import fee is zero. [Battery wear calibration](linear_soh_calibration.md)

The second objective minimizes $J_2=h\sum_j k_j$, total forecast curtailed PV in MWh, while retaining the first-stage outcome. The third minimizes $J_3=L\sum_j |n_j|$, the gross MWh of **new orders at this cutoff**, while retaining the first two outcomes. Old trades do not count toward $J_3$. These secondary objectives matter when two different commercial positions yield the same primary planning cost.

**Selling otherwise curtailed PV.** Suppose forecast PV in a quarter is 1 MW, the battery is full, the binding sale is 0.15 MWh, there is no provisional position, and four sale lots are available. With no trade the forecast target is 0.6 MW. The tracker exports 0.15 MWh and spills 0.10 MWh. Selling four lots raises the target to 1 MW. The tracker exports 0.25 MWh with zero spill. The states, wear and imbalance are identical under both choices, so the curtailment objective selects the sale. This example illustrates a decision rule and uses no realized July trade.

**Buying before a later shortage.** Suppose the battery can deliver 0.50 AC MWh above its lower bound, PV is zero, and two future commitments require 0.50 and 0.30 MWh. Only the earlier of these two products is open for an order now. Without a purchase, the greedy tracker uses the available battery for the earlier commitment and misses 0.30 MWh in the later quarter. Buying back 12 lots for the earlier product lets it deliver 0.20 and then 0.30 MWh. With sufficient opposite-side liquidity, both paths discharge the same total energy and finish at the same SOC. The purchase saves €150 in forecast imbalance cost. The optimal adjustment can therefore occur in a quarter that would have had zero tracking error on its own.

Every forecast quarter has primary weight one. The archived K25 multiplier affected a model that could optimize first-quarter battery dispatch. Here the first future quarter is already past its July gate and its initial state is fixed. Multiplying its imbalance by 25 would add a constant across admissible trades.

## How Gurobi solves and validates a decision

The optimizer represents each tracker minimum and maximum as a piecewise-linear equality. For example, suppose $y=\min(a,b)$, with finite bounds $a_L,a_U,b_L,b_U$. When the bounds overlap, a binary $z$ selects the branch:

$$
y\le a,\quad y\le b,\quad
y\ge a-(a_U-b_L)z,\quad
y\ge b-(b_U-a_L)(1-z).
$$

If the bounds establish the ordering, the implementation substitutes the smaller expression directly. Absolute values in minimized objectives use linear epigraphs. This is a mixed-integer **linear** program for the deterministic fixed-capacity tracker. Gurobi represents battery states and powers as variables linked by these equalities; it cannot choose them independently of the trades.

The three objectives are solved sequentially with **one shared ten-second advisory budget per decision** and a relative MIP gap of $10^{-4}$. After a certified primary solve the model caps $J_1$ at the validated incumbent plus €0.000001. After a certified second solve it caps $J_2$ at the validated incumbent plus $10^{-8}$ MWh. Certification means Gurobi’s optimal status at the configured numerical and gap tolerances. Total elapsed time can slightly exceed ten seconds during solver return and independent validation.

The zero-order vector supplies a feasible benchmark whenever the existing commitments permit it. For each candidate incumbent, round and check its integer lots, enforce both directional bounds, and rerun all quarters with the actual greedy execution routine. Compare charge, discharge, curtailment, grid exchange, imbalance, SOC and primary cost. A worse-than-baseline primary candidate or an invalid candidate is discarded. On a timeout, the adviser can retain a validated incumbent or a previously validated stage. If only the zero-order baseline survives, it issues zero. When all feasible increments are fixed at zero, or the zero solution attains zero primary cost and zero curtailment, the entire hierarchy can be certified directly. Thus a logged plan can be feasible for trading without all three objectives having optimality certificates. [Solver and fallback behavior](../src/optimization/xbid_tracker.py) · [Exhaustive and dispatch-parity tests](../tests/unit/test_xbid_tracker_solver.py)

## From chosen orders to realized profit

The match engine receives the signed lot increments. It samples eligible historical opposite-side award legs in seeded order and uses each sampled leg’s observed price. Only filled MWh enter the ledger. The adviser evaluates energy, wear and inventory without a transaction-price objective. For example, a buyback may reduce expected imbalance enough to win the optimization even if its actual fill price ultimately makes the trade unprofitable. Chronos-2 prices enter the **auction** optimizer. The XBID award prices and the realized imbalance price enter **settlement**.

At delivery, the binding position consists of submitted auction quantities and actual prior XBID fills for that quarter. The executed greedy tracker sees curated realized PV and the carried physical state. Its signed realized imbalance is actual grid MWh minus the final binding position. Subsequent auctions and XBID decisions use the resulting commitments and state. The study compares profit after wear, absolute imbalance, realized curtailment, fees and equivalent full cycles against matched controls. The commercial window, decision variables and assumed future dispatch differ from the archived two-hour residual adviser, so this benchmark measures their combined effect. [Replay and trade booking](../src/simulation/xbid_control.py) · [Independent benchmark audit](../scripts/report_xbid_tracker_benchmark.py)

## Replay and benchmark

The active benchmark covers **July 1–15, 2026 inclusive**, farm 910. It continues all six trajectories from their saved daily checkpoints. A fresh reproduction of that same study uses the following command from this checkout in the bess environment.

```bash
PYTHONPATH=src python scripts/run_xbid_tracker_benchmark.py \
  --config configs/research/xbid_farm910_july01_15_tracker_lots_3h.yaml \
  --data-root /home/rghetti/bess_pv_trading --workers 6 --run
```

The output directory is `outputs/xbid_participation/farm_910/july01_15_2026_tracker_lots_3h/`. Add `--resume` to continue an existing short run. The benchmark scores historical controls on those same fifteen delivery dates. The archived XBID adviser originally retained access to July 16 products on the evening of July 15, which matters when interpreting the last day.

### Original full-month specification

The original July 1–31 configuration remains reproducible with the following command.

```bash
PYTHONPATH=src python scripts/run_xbid_tracker_benchmark.py \
  --data-root /home/rghetti/bess_pv_trading --workers 6 --run
```

Omit `--run` for input preparation alone. Use `--resume` with the same configuration to restore interrupted trajectories. The launcher runs DA + XBID and four auctions + XBID for execution seeds 43, 44 and 45. It writes each arm's orders, decisions, fills, realized dispatch and settlement under `outputs/xbid_participation/farm_910/july_2026_tracker_lots_3h/`. Both no-XBID controls and the earlier XBID variants are taken from frozen July runs.

To reproduce the benchmark tables from completed ledgers, use the audited K25 roots for DA and four-auction participation. The optional equal-weight package adds a second historical XBID reference.

```bash
JULY=outputs/xbid_participation/farm_910
PYTHONPATH=src python scripts/report_xbid_tracker_benchmark.py \
  "$JULY/july_2026_tracker_lots_3h" "$JULY/july_2026_all_day_6000efc" \
  "$JULY/july_2026_all_day_6000efc_four_auctions_xbid" \
  docs/results/xbid_farm910_july_2026_tracker_lots_3h \
  --equal-weight docs/results/xbid_farm910_july_2026_all_day_6000efc_equal_weight
```
