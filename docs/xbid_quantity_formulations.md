# Quantity and stepped bidding for PV+BESS in NORD

## Design and information sets

This is a $2\times5$ closed-loop comparison per farm. The auction choice is quantity bids at all four gates or price steps at DA and IDA1 with quantities at IDA2 and IDA3. Cross either choice with auction-only delivery, two-hour K25, the remaining-day K25 extension, rolling intrinsic DP, and the PV reservation policy. Four farms and 273 Italian delivery days, January 1 through September 30, 2026, give 40 trajectories. Sixteen stepped trajectories come from the initial study. The extension adds 20 quantity trajectories and four remaining-day stepped trajectories. [Original study and data provenance](da_ida1_xbid_2026.md)

The rolling intrinsic report documents the market-data assumptions, the Bellman formulation, the audited Farm 1 comparison and the plan for validating execution as more data arrives. [Rolling intrinsic report](xbid_rolling_intrinsic_report.md)

At event time $\tau$, the available information $\mathcal F_\tau$ includes the simulated battery state after completed quarters, awarded trades, pending orders, issued PV and price forecasts, and eligible prior XBID prints. Decisions use their own run's state and event history. Let $B_j(\tau)$ be signed binding energy for delivery quarter $j$, with sales positive. The state includes the fee account and the historical liquidity consumed by that trajectory. XBID execution and auction clearing update the portfolio before subsequent decisions. Any provisional IDA3 quantity can influence the forecast dispatch target. It does not bind until submission under the quantity convention.

The same inputs, calendar, plant, fees, degradation, and state-of-charge limits apply to all new arms. The older annual quantity/K25 archive is a descriptive reference on the shared dates through September 28. Those runs inherited SOC from October 2025 and used exact planned delivery, a daily 40% planned SOC floor, a two-EFC auction limit, and a different wear calibration. Their K25 revised contracts within two hours. Its physical planning horizon already extended through the day. [Archived manifest and audit](../../bess_pv_trading_xbid_assets/outputs/xbid_multifarm/annual_k25_pv_poi/report/audit.json)

## Physical and settlement model

Write $a_j,c_j,d_j,s_j,g_j$ for available PV, AC battery charge, AC battery discharge, curtailed PV, and grid export, all measured in MWh per quarter. With duration $\Delta_j$, hourly self-discharge $\sigma$, and efficiencies $\eta_c,\eta_d$,

$$
e_{j+1}=(1-\sigma)^{\Delta_j}e_j+\eta_c c_j-d_j/\eta_d,\qquad
g_j=a_j-s_j+d_j-c_j.
$$

The model imposes $\underline e\le e_j\le\bar e$, $0\le s_j\le a_j$, and $-P^{\rm in}\Delta_j\le g_j\le P^{\rm out}\Delta_j$. A binary mode $u_j$ imposes $0\le c_j\le u_jP^{\rm bat}\Delta_j$ and $0\le d_j\le(1-u_j)P^{\rm bat}\Delta_j$. The auction model constrains net commercial positions to the connection rating. The same measured starting battery state is projected to the first modeled delivery time using retained actions and eligible PV forecasts. Delivery uses the common greedy commitment tracker and realized PV, with curtailment and battery actions clipped to physical bounds. [Optimization model](../src/optimization/model.py) · [Replay](../src/simulation/continuous.py)

After clearing and trading, imbalance is $i_j=g_j-B_j$. Define $x^+=\max(x,0)$, $x^-=\max(-x,0)$. Signed settlement is $\lambda^+_ji_j^+-\lambda^-_ji_j^-$, where $\lambda^+,\lambda^-$ come from the pinned delivery-price archive. Cash profit sums auction and XBID revenue and this settlement, less transaction fees, import fees and throughput wear. The auction planning penalty is $500|i_j|$ euros per modeled quarter. The benchmark books historical imbalance cash at delivery. Starting and ending energy are reported separately from realized profit. [Settlement and costs](../src/optimization/model.py)

## Auction formulations

At gate $a$ and product $j$, the quantity formulation chooses $q_{aj}\in\mathbb R$ before clearing. A submitted quantity binds immediately under the replay's full-fill convention. The historical clearing price $\pi^{\rm real}_{aj}$ enters cash only when published. Planning uses the eligible Chronos-2 median curve for each remaining auction and deterministic PV. The optimizer chooses the whole schedule jointly and submits just the current gate's quantities. Later auction solves can change only future orders. This arm retains the original point-planner submission and publication behavior within the matched study's physical and accounting assumptions.

In the stepped formulation, the current DA or IDA1 offer specifies nonnegative volumes $v^+_{ajk},v^-_{ajk}$ at candidate limit prices $p_{ajk}$. Each product is restricted to one side. The set of available steps includes rounded Chronos-2 q20, q50 and q80 and the applicable aggressive endpoint for that side. For a clearing price $\pi^s_{aj}$,

$$
A^s_{aj}=\sum_k v^+_{ajk}\mathbf1\{\pi^s_{aj}\ge p_{ajk}\}
        -\sum_k v^-_{ajk}\mathbf1\{\pi^s_{aj}\le p_{ajk}\}.
$$

Equality uses full marginal fill. Phase and historical price bounds follow the dated study configuration. Offer volumes are common across the clearing scenarios. An action conditioned on a published result may differ after publication. Intertemporal feasibility follows the battery bounds on every modeled path, and eligible subsequent auction quantities enter the scenario model at price medians. Each new solve takes the latest eligible price and PV vintage at its actual gate. At publication the replay applies the observed price to the submitted curve and books just the awarded quantity. The stepped replay also updates physical plans around publication. [Price paths and auction inputs](../src/simulation/auction_step_policy.py)

DA and IDA1 each use 32 equal-weight antithetic price paths and one deterministic PV path. Scenario $s$ uses the median plus scaled Gaussian disturbances with exponential temporal dependence fitted on October–December 2025 residuals. The q10–q90 interval determines the Gaussian-equivalent scale, with a floor. If $\Pi_s$ denotes planning profit inclusive of the modeled costs, DA maximizes
$$
0.8\sum_s w_s\Pi_s -0.2\operatorname{CVaR}_{0.9}(-\Pi),
\qquad
\operatorname{CVaR}_{\alpha}(L)=\min_z\left\{z+\frac{1}{1-\alpha}\sum_s w_s(L_s-z)^+\right\}.
$$
IDA1, IDA2 and IDA3 maximize expected planning profit. IDA2 and IDA3 use only point prices and signed quantities in both formulations. Comparisons of stepped and quantity arms measure the joint effect of the offer format, DA/IDA1 uncertainty and risk modeling, and the publication update schedule. [Auction objective](../src/optimization/model.py) · [Chronos scenario construction](../src/simulation/da_contingent_inputs.py)

## XBID execution and feasible revisions

At cutoff $\tau$, let $\mathcal O_\tau$ contain contracts open under the dated session rules. A prior print must be in that session, for that exact contract and opposite side, and strictly earlier than $\tau$ by fewer than 60 minutes. For original depth $L$ lots and age $x$ minutes the visible depth is $\lfloor L(1-x/60)\rfloor$. One lot is 0.025 MWh. Buys take the cheapest asks first and sells the highest bids. Ties follow oldest print and then canonical record order. Matching supports partial delivery of an order, retires the selected legs, and suppresses opposing mirrors. Only filled MWh update binding positions and execution cash.

For pending stepped awards with possible range $[A_j^-,A_j^+]$, a proposed fill $z_j$ must satisfy
$$
-P^{\rm in}\Delta_j\le B_j+z_j+A_j^-,\qquad
B_j+z_j+A_j^+\le P^{\rm out}\Delta_j .
$$
The pool uses historical executions as a liquidity proxy. Prices printed at different times can appear simultaneously in the proxy, including apparent crossed spreads. This limits interpretation as attainable live profit. [Matcher](../src/simulation/xbid_market.py) · [Controller](../src/simulation/xbid_control.py)

### Auction only and the two K25 horizons

Auction only fixes every XBID revision to zero. K25 solves a deterministic dispatch MILP from the end of the locked quarter. It projects through the remaining delivery day and through the last tradable product where the common two-hour window crosses midnight. With advisory target $H_j$ equal to the committed energy plus any eligible provisional IDA3 plan, the essential loss is
$$
500\sum_{j}w_j|g_j-H_j|
 + k_{\rm wear}\sum_j(c_j+d_j)
 + k_{\rm in}\sum_j g_j^-
 +50|e_{\rm end}-0.5E_{\rm nominal}|,
\quad w_{\rm first}=25,\ w_{\rm later}=1.
$$
K25 targets the modeled grid residual plus recoverable curtailment, $g_j-H_j+\min(s_j,(P^{\rm out}\Delta_j-g_j)^+)$. It clips the proposal to current position limits, rounds toward zero to whole lots, and matches. Price determines execution priority. The advisory quantity comes from the tracking plan.

Two-hour K25 intersects $\mathcal O_\tau$ with $\tau<t_j\le\tau+2\mathrm h$. Full-day K25 intersects $\mathcal O_\tau$ with $\tau<t_j<m(\tau)$, where $m$ is the next Europe/Rome midnight. The locked quarter is excluded. Near midnight the original two-hour policy can reach into tomorrow; the full-day variant ends at midnight with the end-of-day inventory target. Report these boundary decisions when interpreting the horizon effect. [Adviser objective](../src/optimization/mpc.py) · [Order calculation](../src/simulation/xbid_control.py)

### Rolling intrinsic with backward induction

The action is signed integer lots $n_j$ from the visible ladders for all currently open products of today and tomorrow. Closed intervening quarters participate with zero orders. Let $T_j(e,H_j+\ell n_j)$ be the greedy controller's predicted end energy, grid exchange and throughput. Let $C_j(n_j)$ be execution cash integrated along the current depth ladder. The contribution of a candidate is
$$
V_j(e)=\max_{n_j\in\mathcal N_j(e)}
\big[C_j(n_j)-F'_\tau\ell|n_j|-k_{\rm in}g_j^-
-k_{\rm wear}(c_j+d_j)+V_{j+1}(T^e_j(e,H_j+\ell n_j))\big].
$$
The terminal value is the negative inventory-target loss. During the backward pass the forecast mismatch must stay between zero and the no-trade mismatch in each quarter, with the interval's lower and upper limits ordered numerically. The approximation uses 51 regular energy knots plus the no-trade boundary energy, then selects whole lots at the actual projected state. It forward-checks the resulting portfolio and uses the no-order reference on failed feasibility or lack of improvement. Trading uses current ladder prices. The backward index runs over delivery quarters. At the next XBID event the algorithm recomputes against fresh observations. [Implementation](../src/optimization/xbid_intrinsic.py) · [Schaurecker et al.](https://doi.org/10.1016/j.apenergy.2026.128550)

### PV reservation prices

At the cutoff, for each delivery quarter take the latest **own-gate** Chronos-2 issue with timestamp at or before the cutoff. Own-gate means, for example, the IDA2 forecast issued for IDA2. Select separately by delivery product. Write its rearranged quantiles $p_{20,j},p_{50,j},p_{80,j}$. These are auction-price proxies for future replacement energy. Observed XBID ladder prices determine actual execution, and directional Terna prices determine actual imbalance settlement.

This policy considers trade prefixes on the side of the revised commercial mismatch $a_j-H_j$, including zero lots. For each prefix $n$, it rolls the greedy PV+BESS tracker forward and values
$$
W(n)=\sum_{k\ge j}[p_{20,k}i_k(n)^+-p_{80,k}i_k(n)^-
 - k_{\rm wear}(c_k(n)+d_k(n))-k_{\rm in}g_k(n)^-]
 +\eta_d p_{50,\rm last}e_{\rm end}(n).
$$
Choose the prefix maximizing $C_j(n)-F_\tau(\ell|n|)+W(n)-W(0)$, where $F_\tau$ uses the current fee tier. Zero lots wins a tie. The cutoff processes product revisions in delivery order and propagates the projected battery state. The threshold reflects battery losses, physical limits, forecast replacement prices, and the option to keep the current position. [Reservation implementation](../src/simulation/xbid_reservation.py) · [Finnah and Gönsch](https://doi.org/10.1016/j.ijpe.2021.108155)

## Scoring

Use stepped minus quantity with the same continuous policy, and remaining-day minus two-hour K25 within each auction formulation. Each comparison pairs the same farms and delivery dates. Report settled profit, cash by venue, directional and absolute imbalance, curtailment, battery wear and throughput, requested and filled XBID MWh, and the mean profit over the worst tenth of delivery days. Percentage profit differences divide by the stated reference profit. The audit reconciles offers, fills, settlement and physical state, and the results report uses both the new extension outputs and the existing audited stepped ledgers. [Matched comparison launcher](../scripts/run_xbid_quantity_comparison.py)
