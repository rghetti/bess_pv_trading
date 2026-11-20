# Price-contingent auctions with XBID corrections

## Decisions and timing

For the Farm 1 Q1 comparison, keep the evolving deterministic neural PV forecast, 32 correlated clearing-price trajectories at the active auction, and continuous greedy delivery. At DA, IDA1, IDA2 and IDA3, choose one offer per eligible delivery product. The quantities at the price steps are the decision variables. Start with the pilot's own-gate q20, q50 and q80 price levels and its aggressive endpoint. At each later cutoff, reoptimize from the actual booked positions, updated forecasts and projected battery state.

Write sales as positive MWh. For auction a, product j and price trajectory s, the simulated award is

$$
A_{ajs}=\sum_k u^{sell}_{ajk} f^{sell}(p_k,\pi_{ajs})
       -\sum_k u^{buy}_{ajk} f^{buy}(p_k,\pi_{ajs}).
$$

Sell steps fill above their limit and buy steps fill below theirs. At equality use the same marginal-fill assumption across comparisons. The coefficients are known for each sampled trajectory. The step volumes are common across trajectories and retain the existing bid-side and volume restrictions. Later decisions may depend on a published award. At publication evaluate the stored offer against the historical price and book its realized award and cash exactly once. Retain future-auction point-price recourse initially, then rebuild the 32 branches at the next auction's own cutoff. This keeps the scenario count per solve bounded.

IDA3 needs its own price-law calibration on eligible afternoon products and an award-to-delivery handoff. The pilot's existing tree builders cover DA, IDA1 and IDA2. Its calibration routine assumes full 96-quarter training days, and the matched calibration directory used by the pilot contains DA-to-IDA3, IDA1-to-IDA3 and IDA2-to-IDA3 pairs but lacks the IDA3 own-gate pair. Verify own-gate quantiles and assemble historical own-gate errors before enabling stepped IDA3. After its publication, run a hard physical replan with the awarded afternoon position before its first delivery. Already issued controls stay locked.

## Binding positions and the next correction

For each product j, retain one binding position B in MWh, consisting of booked auction awards, binding quantity orders under the existing booking convention, and filled XBID trades, with each increment counted once. Store pending price curves separately. Also retain observed SOC, the current locked action and which historical XBID legs have already been consumed. A prior IDA2 solution's provisional IDA3 quantity is a planning estimate. Replace it as newer information arrives and retire it when IDA3 clears.

At XBID cutoff t, choose a signed integer number of lots n for each open product. One lot L is 0.025 MWh. The same order applies in every scenario indistinguishable at t. Keep each side within its eligible volume and carry battery SOC through closed and illiquid quarters too. If a submitted step curve is pending during a tradable window, protect the connection against all possible awards of the stored curve using its minimum and maximum cumulative volumes. For a fully filled XBID correction the lower and upper tests are

$$
-hP^{imp}\le B_j+Ln_j+A^{min}_j,\qquad
B_j+Ln_j+A^{max}_j\le hP^{exp}.
$$

Enforce these bounds also before the trade, so partial fills remain feasible. Unsubmitted hypothetical orders do not reserve binding headroom. Auction suspensions and product-specific opening and closing times determine when this check can apply. Booking a fill updates B by its executed volume. A change in B can change the next auction's offer.

Use the existing tracker-lot solver to evaluate candidate corrections through its greedy battery rollout. Project the locked quarter with forecast PV and the issued controls. At delivery the controller tracks the binding position using realized PV. Scenario imbalance is delivered grid energy minus the relevant booked or scenario-specific position. Settle the realized imbalance once. Hard or average SOC can govern the auction scenario plan. Keep the XBID tracker and physical delivery hard in both arms. [Correction loop](../src/simulation/xbid_control.py) · [Tracker formulation](../src/optimization/xbid_tracker.py)

## Valuing a later opportunity to trade

The first combined replay can use the existing XBID adviser unchanged after clearing. This measures the value of *executing* corrections alongside stepped auctions. To make the auction aware of that opportunity, introduce a continuation value conditional on the candidate award, projected SOC, time until delivery and remaining auction opportunities. A practical estimate is the incremental downstream value of enabling XBID, obtained from matched training rollouts with identical later-auction and greedy policies. Estimate expected fillable volume by side, time to delivery and XBID phase, including zero-liquidity cases. Use prior data and evaluate on held-out delivery dates. A value indexed by SOC alone loses the distinction between a farm already long and one needing a buyback. A multi-product approximation should include the shape of the remaining net positions because neighboring quarters compete for battery energy.

A direct alternative samples later XBID prices and fill capacities conditional on information at each node. Given filled sales S and purchases U, add cash equal to sell price times S minus buy price times U, net of fees. Keep decisions shared until their inputs are observable. Score total profit once, including auctions, fills, residual imbalance settlement and wear. A mean/lower-tail-profit objective can retain the auction pilot's risk preference. When using an incremental continuation estimate alongside explicit later-auction planning, credit only the additional value of corrections. When simulating future fills explicitly, include their cash, battery effects and residual imbalance directly.

The tracker-lot solver currently prioritizes modeled imbalance and wear costs, then curtailment and gross volume. Historical fill prices enter realized accounting. A price-aware adviser is therefore a separate policy change. It could value a buyback at the expected execution cost versus the avoided shortfall and wear. Use only cutoff-available price estimates for sizing. The replay samples prior opposite-side award legs and retires sampled liquidity. These records support a price-taking execution proxy. Passive limit orders would additionally need an order-book and queue-fill model. [Matching implementation](../src/simulation/xbid_market.py) · [Current lot sizing](xbid_tracker_lots.md)

## Matched comparison

Start with Farm 1, hard SOC, the Q1 battery and costs, and a common tracker-lot policy and eligibility horizon. Cross fixed versus stepped orders at all four auctions with XBID off versus on. Reuse the same execution seeds across the XBID arms and reoptimize every later auction from that arm's own ledger. Compute the interaction as the stepped-minus-fixed profit difference with XBID enabled less the same difference with XBID disabled. Use the same comparison for absolute imbalance, curtailment, wear and tail-day profit. Include XBID buy/sell cash, fees, requested and filled MWh and ending inventory. Keep forecast variants, tie-fill policy, and terminal treatment matched. Then compare an XBID-aware auction objective against the same stepped policy with execution-only corrections to isolate the value of anticipating liquidity.

The existing Farm 1 K25 study provides historical context. Across 229 days, four-auction operating profit was €83,620.82 without XBID and €83,963.80 at the median execution seed with XBID. Absolute imbalance fell from 42.80 to 20.22 MWh. That study used a different horizon and auction policy from the proposed Q1 comparison. [Farm 1 results](results/xbid_multifarm_k25_2026_jan_aug/summary.md)

## Implemented Farm 1 replay

At each bidding cutoff the optimization branches on that auction's 32 equally weighted Chronos price paths. The three interior price levels for each quarter are its q20, median and q80. The two aggressive price limits also permit unconditional sales or purchases. The solver sizes common order volumes. After publication, it clears the stored offer at the actual price and replans from the booked position. Later auctions enter the current optimization at their available point forecasts and receive their own price paths at their actual cutoffs. Every sampled battery trajectory has hard SOC bounds. Each delivery quarter uses greedy tracking of the resulting auction and XBID position.

The XBID-aware variant values one future correction opportunity at the last open quarter-hour decision inside the configured XBID horizon. This was 75 minutes before delivery for typical December products and changed to 45 minutes when the archive calendar moved the gate closer to delivery. For each local quarter and trading side, December historical prints give the fraction of days with eligible volume, the median depth on those days and the mean of their lot-weighted prices. With probability \(p\), depth \(D\), residual magnitude \(r\), correction price \(c\), planned side-specific imbalance price \(b\), sign \(s=+1\) for surplus sales or \(-1\) for shortfall purchases, and planning penalty \(K\), the incremental value is

\[
p\min(D,r)\max(0,K+s(c-b)).
\]

Only future opportunities in an open phase after award publication receive this credit. The forecast credit can change the bid, but only executed trades and actual settlement enter replay cash. The approximation omits competition across quarters for liquidity and future execution price risk. The live correction adviser sizes lots using its existing imbalance, wear and curtailment priorities. All arms use the same retrospective neural PV artifact on deterministic forecast cycles.

Run the archived January comparison with the BESS interpreter, the common data checkout and an unused output directory. This command includes the original point planner, sampled fixed bids, DA-only and DA+IDA1 stepped policies, four stepped gates, and the XBID-aware policy. The full-grid and original controls use matched XBID seeds 43, 44 and 45. The two partial-curve policies use the first seed and a no-XBID control.

```bash
/home/rghetti/miniforge3/envs/bess/bin/python -Es scripts/run_price_steps_xbid.py \
  --data-root /home/rghetti/bess_pv_trading --output outputs/price_steps_xbid_jan01_14 --workers 3
/home/rghetti/miniforge3/envs/bess/bin/python -Es scripts/report_price_steps_xbid.py \
  outputs/price_steps_xbid_jan01_14 docs/results/price_steps_xbid_farm1_jan01_14_2026
```

Use `--run-prepared` to reuse the saved inputs and verified checkpoints. Each worker uses five solver threads and processes delivery days sequentially. The comparison includes realized earnings, curtailment, absolute and directional imbalance, settlement cash and their paired changes for identical dates and execution seeds.
