"""Append September 2026 and the two approved full-day pvlib replacements to the curated replay."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from bess_pv_trading.config import load_config
from bess_pv_trading.forecasting.data.pv_curated_review import prepare_farm, sha256
from bess_pv_trading.forecasting.data.pv_reviewed_targets import apply_reviewed_targets

ROOT = Path(__file__).resolve().parents[1]
FARMS = (1, 345, 901, 910)
REPLACEMENTS = ("2026-09-12", "2026-09-22")


def extend(data_root, zarr_path):
    presets = ROOT / "configs/pv_experiments"
    cfg = load_config(presets / "curated_ghi_review.yaml")
    cfg["_project_root"] = str(data_root)
    cfg["inputs"]["zarr"] = str(zarr_path.resolve())
    settings = cfg["pv_curated_review"]
    settings["end_day_exclusive"] = "2026-10-01"
    settings["exclude_positive_night_farms"] = []
    review = load_config(presets / "reviewed_ghi_user_decisions.yaml")["pv_reviewed_ghi"]
    review["selections"] = {str(f): {} for f in FARMS}
    review["selections"]["910"]["full_days"] = list(REPLACEMENTS)
    grid = pd.date_range("2026-09-01", "2026-10-01", tz="Europe/Rome", freq="15min",
                         inclusive="left").tz_convert("UTC")
    parent = data_root / "data/farms/curated/reviewed_ghi_2025_to_2026_08"
    output = parent.with_name("reviewed_ghi_2025_to_2026_09")
    if output.exists():
        raise FileExistsError(output)
    original = json.loads((parent / "manifest.json").read_text())
    manifest = {"status": "prepared", "parent_dataset": str(parent),
                "parent_manifest_sha256": sha256(parent / "manifest.json"),
                "september_source": str(zarr_path.resolve()), "farms": {},
                "september_full_day_rules": review["selections"],
                "ghi_gap_fill": settings["ghi_gap_fill"], "training_started": False}
    with tempfile.TemporaryDirectory(dir=parent.parent) as tmp:
        staged = Path(tmp) / output.name
        staged.mkdir()
        for farm in FARMS:
            old_dir = parent / f"farm_{farm}"
            parent_hash = sha256(old_dir / "corpus.parquet")
            if parent_hash != original["farms"][str(farm)]["corpus_sha256"]:
                raise ValueError(f"Farm {farm} parent checksum mismatch")
            old = pd.read_parquet(old_dir / "corpus.parquet")
            _, raw, _, raw_hash, weather_hash = prepare_farm(cfg, farm)
            month = raw[raw.interval_start_utc.isin(grid)].reset_index(drop=True)
            if not pd.DatetimeIndex(month.interval_start_utc).equals(grid):
                raise ValueError(f"Farm {farm} missing or duplicate September intervals")
            month, _ = apply_reviewed_targets(month, farm, review)
            selected = month.delivery_day.isin(REPLACEMENTS) & (farm == 910)
            np.testing.assert_array_equal(month.synthetic_target, selected)
            if month.retained_prior_exclusion.any() or not np.isfinite(month.model_target_mw).all():
                raise ValueError(f"Farm {farm} has unresolved September targets")
            linear = month.ghi_raw_w_m2.interpolate(method="linear", limit_area="inside")
            np.testing.assert_allclose(month.satellite_ghi_input_w_m2, linear, rtol=0, atol=1e-9)
            # The prior UTC export also contained eight unscored September quarters.
            history = old[old.interval_start_utc < grid[0]]
            combined = pd.concat([history, month[history.columns]], ignore_index=True)
            view = combined[combined.split.ne("outside")].reset_index(drop=True)
            previous = pd.read_parquet(old_dir / "modeling_views.parquet")
            pd.testing.assert_frame_equal(view.iloc[:len(previous)], previous)
            if not view.interval_start_utc.is_unique or len(view) != len(previous) + len(grid):
                raise ValueError(f"Farm {farm} has an inconsistent extended view")
            folder = staged / f"farm_{farm}"
            folder.mkdir()
            combined.to_parquet(folder / "corpus.parquet", index=False)
            view.to_parquet(folder / "modeling_views.parquet", index=False)
            energy = month.loc[selected].groupby("delivery_day")[["measured_ac_raw_mw", "model_target_mw"]].sum() * .25
            manifest["farms"][str(farm)] = {
                "parent_corpus_sha256": parent_hash, "corpus_sha256": sha256(folder / "corpus.parquet"),
                "source_raw_sha256": raw_hash, "source_weather_sha256": weather_hash,
                "september_quarters": len(month), "replaced_quarters": int(selected.sum()),
                "interpolated_ghi_quarters": int(month.ghi_interpolated.sum()),
                "interpolated_ghi_on_replacements": int(month.loc[selected, "ghi_interpolated"].sum()),
                "replaced_day_energy_mwh": energy.rename(columns={"measured_ac_raw_mw": "metered",
                                                                  "model_target_mw": "curated"}).to_dict("index")}
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--zarr", type=Path, required=True)
    args = parser.parse_args()
    print(extend(args.data_root.resolve(), args.zarr))
