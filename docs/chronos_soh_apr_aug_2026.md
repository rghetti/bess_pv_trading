# April–August Chronos participation replays

The reviewed and measured configurations use the same pinned Chronos-2 gate forecasts,
market snapshot, four farms, participation profiles, reviewed neural PV forecasts,
linear SOH parameters and auction assumptions. Only the realized PV series differs.
The reviewed series includes the configured retrospective pvlib replacements; the
measured series reads raw AC power and fails on missing daylight observations. Both
apply the configured monthly nighttime zero policy. The price and PV model weights
and reviewed replacements are retrospective. Forecast prices do not include gas IGI.

`continuous_optimization.terminal_soc_percent_by_month` maps local delivery-month
strings to end-of-delivery-day targets. April through August use 20% of available
capacity, while unlisted months use `state.terminal_soc_percent`. The initial SOC
remains 50%. The implementation currently requires available-capacity SOH modeling,
grid tracking and a single-day horizon; it rejects other combinations. The energy
balance validation tolerance is 0.0002 MWh; the general physical and binary
validation tolerances are 0.00015 and 0.000015 respectively. Gurobi's own tolerances
remain unchanged.

Run `scripts/run_chronos_soh_participation.py` directly with either config to reuse
`outputs/chronos_soh_oct2025_aug2026/prices/chronos_forecasts.duckdb` and the pinned
market snapshot. Do not use the full pipeline launcher when two separate studies
should run concurrently: it also prepares and exports shared forecast files. Each
study uses its own output directory, lock, farm cache and run ID.
