# October 2025–August 2026 Chronos participation replays

Use `chronos_soh_curated_pv_oct2025_aug2026.yaml` and
`chronos_soh_measured_pv_oct2025_aug2026.yaml` for matched studies from
1 October 2025 to 28 August 2026, inclusive. The configured end-of-delivery-day
SOC target is 50% of available capacity through March and 20% from April through
August. Each study starts at 50% and uses the same pinned price forecasts and
market snapshot. The PV execution series is the only study input that differs.

The measured source contains eight missing night intervals on the autumn DST
transition for each farm, which the configured night policy sets to zero. The
measured study fails on missing daylight values. The reviewed study uses configured
counterfactual reconstructions. Model weights and market-data revisions are
retrospective. See `chronos_soh_apr_aug_2026.md` for the shared solver and price
assumptions. Use distinct run IDs and output roots for these full-period studies.
