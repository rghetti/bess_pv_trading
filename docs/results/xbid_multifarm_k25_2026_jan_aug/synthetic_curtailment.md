# Curtailment during synthetic PV labels

2026-01-01 through 2026-08-17 · realized greedy dispatch · K25 adviser.

For each trajectory, the numerator sums realized curtailed MW times interval hours in quarters carrying the curated dataset’s synthetic_target flag. The denominator sums realized curtailment over all quarters. The expanded share also includes daylight quarters reconstructed by pvlib for retained exclusions. The two sets are disjoint. Nighttime zero labels contribute zero curtailed energy.

Controls are single trajectories. Each XBID entry is the median of the three corresponding full-period seed statistics. Percentages describe when curtailment occurred and do not estimate the effect of replacing a meter reading.

| Farm | Strategy | Total curtailed (MWh) | Synthetic label (MWh) | Synthetic share | Additional reconstruction (MWh) | Expanded share |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Four auctions | 26.77 | 0.49 | 1.83% | 0.00 | 1.83% |
| 1 | Four auctions + XBID | 14.62 | 0.29 | 1.98% | 0.00 | 1.98% |
| 1 | DA | 30.27 | 0.51 | 1.67% | 0.12 | 2.05% |
| 1 | DA + XBID | 16.14 | 0.32 | 2.00% | 0.08 | 2.48% |
| 345 | Four auctions | 286.76 | 0.81 | 0.28% | 8.87 | 3.38% |
| 345 | Four auctions + XBID | 200.68 | 0.43 | 0.22% | 3.57 | 2.00% |
| 345 | DA | 281.63 | 0.25 | 0.09% | 8.94 | 3.26% |
| 345 | DA + XBID | 204.81 | 0.32 | 0.16% | 3.51 | 1.87% |
| 901 | Four auctions | 241.71 | 12.43 | 5.14% | 0.16 | 5.21% |
| 901 | Four auctions + XBID | 128.19 | 0.35 | 0.27% | 0.00 | 0.27% |
| 901 | DA | 248.28 | 1.17 | 0.47% | 0.71 | 0.75% |
| 901 | DA + XBID | 122.26 | 0.27 | 0.22% | 0.00 | 0.22% |
| 910 | Four auctions | 274.16 | 112.90 | 41.18% | 0.03 | 41.19% |
| 910 | Four auctions + XBID | 147.40 | 63.98 | 43.42% | 0.03 | 43.44% |
| 910 | DA | 298.19 | 100.35 | 33.65% | 0.05 | 33.67% |
| 910 | DA + XBID | 143.84 | 61.60 | 42.82% | 0.67 | 43.29% |

[Individual trajectories, interval counts and source totals](synthetic_curtailment.csv)
