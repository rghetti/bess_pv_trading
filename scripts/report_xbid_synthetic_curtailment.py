"""Attribute realized curtailment to the curated labels used in each completed replay."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path

import numpy as np
import pandas as pd


def attribute(batch, destination):
    periods = pd.read_csv(batch / "report/study_period_metrics.csv").set_index(["farm", "arm"])
    audit = json.loads((batch / "report/audit.json").read_text())
    if audit["status"] != "passed":
        raise ValueError("Expected audited trajectories")
    results = []
    for farm, group in periods.groupby(level="farm"):
        folder = batch / f"farm_{farm}"
        cfg = json.loads((folder / "json/study_config.json").read_text())
        view = (Path(cfg["_project_root"]) / cfg["forecast"]["curated_realized"]["dataset_root"]
                / f"farm_{farm}/modeling_views.parquet")
        with view.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        with (folder / "json/input_provenance.json").open("rb") as stream:
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
                if data.find(f'"modeling_view_sha256": "{digest}"'.encode()) < 0:
                    raise ValueError(f"Farm {farm} label checksum differs from replay")
        labels = pd.read_parquet(view, columns=["interval_start_utc", "synthetic_target", "night",
            "retained_prior_exclusion", "model_target_mw", "pvlib_historical_ghi_mw"]).set_index("interval_start_utc")
        labels.index = pd.to_datetime(labels.index, utc=True)
        for (_, arm), total in group.iterrows():
            d = pd.read_csv(folder / "runs" / arm / "csv/realized_dispatch.csv",
                            usecols=["start", "duration_hours", "curtailment_mw", "pv_ac_mw"])
            d.index = pd.to_datetime(d.pop("start"), utc=True)
            if not d.index.is_unique or not labels.index.is_unique or not d.index.isin(labels.index).all():
                raise ValueError(f"Incomplete one-to-one PV label match for {farm}/{arm}")
            l = labels.loc[d.index]
            synthetic = l.synthetic_target
            extra = l.retained_prior_exclusion & ~l.night
            assert not (synthetic & extra).any()
            expected_pv = l.model_target_mw.mask(extra, l.pvlib_historical_ghi_mw).mask(l.night, 0)
            np.testing.assert_allclose(d.pv_ac_mw, expected_pv, atol=1e-8)
            energy = d.curtailment_mw * d.duration_hours
            denominator = energy.sum()
            np.testing.assert_allclose(denominator, total.curtailment_mwh)
            narrow = energy[synthetic].sum()
            additional = energy[extra].sum()
            results.append(dict(farm=farm, arm=arm, strategy=arm.rsplit("_", 1)[0] if "_xbid_" in arm else arm,
                quarters=len(d), labeled_quarters=int(synthetic.sum()), extra_quarters=int(extra.sum()),
                total_curtailment_mwh=denominator, labeled_mwh=narrow, labeled_pct=100*narrow/denominator,
                extra_mwh=additional, combined_mwh=narrow+additional, combined_pct=100*(narrow+additional)/denominator))
    rows = pd.DataFrame(results)
    destination.mkdir(parents=True, exist_ok=True)
    rows.to_csv(destination / "synthetic_curtailment.csv", index=False)
    lines = ["# Curtailment during synthetic PV labels", "",
             f"{audit['start_date']} through {audit['end_date']} · realized greedy dispatch · K25 adviser.",
             "", "For each trajectory, the numerator sums realized curtailed MW times interval hours in quarters carrying "
             "the curated dataset’s synthetic_target flag. The denominator sums realized curtailment over all quarters. "
             "The expanded share also includes daylight quarters reconstructed by pvlib for retained exclusions. "
             "The two sets are disjoint. Nighttime zero labels contribute zero curtailed energy.",
             "", "Controls are single trajectories. Each XBID entry is the median of the three corresponding full-period "
             "seed statistics. Percentages describe when curtailment occurred and do not estimate the effect of replacing a meter reading.",
             "", "| Farm | Strategy | Total curtailed (MWh) | Synthetic label (MWh) | Synthetic share | Additional reconstruction (MWh) | Expanded share |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    strategies = {"da_only": "DA", "da_xbid": "DA + XBID", "all_auctions": "Four auctions",
                  "all_auctions_xbid": "Four auctions + XBID"}
    for (farm, key), s in rows.groupby(["farm", "strategy"]).median(numeric_only=True).iterrows():
        lines.append(f"| {farm} | {strategies[key]} | {s.total_curtailment_mwh:.2f} | {s.labeled_mwh:.2f} | "
                     f"{s.labeled_pct:.2f}% | {s.extra_mwh:.2f} | {s.combined_pct:.2f}% |")
    lines.extend(["", "[Individual trajectories, interval counts and source totals](synthetic_curtailment.csv)", ""])
    (destination / "synthetic_curtailment.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    attribute(args.batch, args.destination)
