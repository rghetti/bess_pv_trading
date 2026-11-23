"""Benchmark causal, print-based forecasts of final-window NORD XBID VWAP."""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from xbid_prints import _sessions, print_database, register_prints

LEVELS = (0.1, 0.2, 0.5, 0.8, 0.9)
FEATURES = ("last_price", "vwap_15", "vwap_30", "momentum", "q10_30", "q90_30",
            "volatility_30", "volume_30", "prints_30", "last_print_age_minutes")


def prepare_panel(database, first, last, lead, target_minutes):
    starts = pd.date_range(pd.Timestamp(first, tz="Europe/Rome"),
                           pd.Timestamp(last + timedelta(days=1), tz="Europe/Rome"),
                           freq="15min", inclusive="left").tz_convert("UTC")
    records = []
    for product in starts:
        opening, close = [(o, c) for _, o, c in _sessions(product) if o < c][-1]
        issue = close - pd.Timedelta(minutes=lead)
        records.append((product, opening, issue, close - pd.Timedelta(minutes=target_minutes),
                        close, issue >= opening))
    panel = pd.DataFrame(records, columns=["product", "phase_open", "issue_time", "target_start",
                                           "target_available_at", "eligible"])
    with print_database(database) as conn:
        present = {r[0] for r in conn.execute("""
            SELECT DISTINCT file_day FROM source_file_days
            WHERE kind='electricity' AND file_day BETWEEN ? AND ?
        """, [first, last]).fetchall()}
        missing = sorted(set(starts.tz_convert("Europe/Rome").date) - present)
        if missing:
            raise ValueError(f"Missing XBID source days: {missing}")
        register_prints(conn, first, last)
        conn.register("panel", panel)
        out = conn.execute("""
            WITH stats AS (
                SELECT g.product, g.issue_time, g.target_start, g.target_available_at, g.eligible,
                    arg_max(p.price, p.event_time ORDER BY p.price)
                        FILTER (WHERE p.event_time < g.issue_time) AS last_price,
                    sum(p.price * p.mwh) FILTER (WHERE p.event_time < g.issue_time
                        AND p.event_time >= g.issue_time - INTERVAL '15 min')
                        / nullif(sum(p.mwh) FILTER (WHERE p.event_time < g.issue_time
                        AND p.event_time >= g.issue_time - INTERVAL '15 min'), 0) AS vwap_15,
                    sum(p.price * p.mwh) FILTER (WHERE p.event_time < g.issue_time)
                        / nullif(sum(p.mwh) FILTER (WHERE p.event_time < g.issue_time), 0) AS vwap_30,
                    quantile_cont(p.price, 0.1) FILTER (WHERE p.event_time < g.issue_time) AS q10_30,
                    quantile_cont(p.price, 0.9) FILTER (WHERE p.event_time < g.issue_time) AS q90_30,
                    stddev_pop(p.price) FILTER (WHERE p.event_time < g.issue_time) AS volatility_30,
                    coalesce(sum(p.mwh) FILTER (WHERE p.event_time < g.issue_time), 0) AS volume_30,
                    count(p.event_time) FILTER (WHERE p.event_time < g.issue_time) AS prints_30,
                    epoch(g.issue_time - max(p.event_time) FILTER (WHERE p.event_time < g.issue_time))
                        / 60 AS last_print_age_minutes,
                    sum(p.price * p.mwh) FILTER (WHERE p.event_time >= g.target_start)
                        / nullif(sum(p.mwh) FILTER (WHERE p.event_time >= g.target_start), 0) AS target,
                    count(p.event_time) FILTER (WHERE p.event_time >= g.target_start) AS target_prints
                FROM panel g LEFT JOIN prints p
                  ON g.eligible AND p.product = g.product
                  AND p.event_time >= greatest(g.phase_open, g.issue_time - INTERVAL '30 min')
                  AND p.event_time < g.target_available_at
                GROUP BY g.product, g.issue_time, g.target_start, g.target_available_at, g.eligible
            )
            SELECT *, vwap_15 - vwap_30 AS momentum
            FROM stats ORDER BY product
        """).df()
    for name in ("product", "issue_time", "target_start", "target_available_at"):
        out[name] = pd.to_datetime(out[name], utc=True)
    return out


def baseline_predictions(panel, train, test):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import QuantileRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    results = {}
    for name in ("last_price", "vwap_15"):
        residual = (train.target - train[name].combine_first(train.vwap_30)).dropna()
        if residual.empty:
            raise ValueError(f"No causal observations for {name}")
        anchor = test[name].combine_first(test.vwap_30).fillna(float(train.target.median()))
        results[name] = anchor.to_numpy()[:, None] + np.quantile(residual, LEVELS)[None, :]

    local = panel["product"].dt.tz_convert("Europe/Rome")
    previous = panel.assign(day=local.dt.date, clock=local.dt.strftime("%H:%M"),
                            revision=panel.target - panel.vwap_30)
    # Drop ambiguous repeated local slots on the DST transition.
    changes = previous.drop_duplicates(["day", "clock"], keep=False).set_index(["day", "clock"]).revision
    prior_slots = pd.MultiIndex.from_arrays([previous.day - timedelta(days=1), previous.clock])
    anchor = panel.vwap_30 + changes.reindex(prior_slots).to_numpy()
    anchor = anchor.combine_first(panel.vwap_30).fillna(float(train.target.median()))
    residual = train.target - anchor.loc[train.index]
    results["day_before_revision"] = anchor.loc[test.index].to_numpy()[:, None] + np.quantile(residual, LEVELS)[None, :]

    estimates = []
    for level in LEVELS:
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                              QuantileRegressor(quantile=level, alpha=0.01, solver="highs"))
        model.fit(train[list(FEATURES)], train.target)
        estimates.append(model.predict(test[list(FEATURES)]))
    results["linear_quantile"] = np.sort(np.column_stack(estimates), axis=1)
    return results


def chronos_predictions(panel, test, model_path, device, context_length, python):
    # The local Chronos environment does not need DuckDB, scikit-learn or PyArrow.
    with TemporaryDirectory(prefix="xbid_chronos_") as tmp:
        source, result = Path(tmp) / "panel.npz", Path(tmp) / "forecast.npy"
        np.savez(source, target=panel.target.to_numpy(dtype=np.float32),
                 features=panel[list(FEATURES)].to_numpy(dtype=np.float32),
                 feature_names=FEATURES, quantile_levels=LEVELS,
                 available_at=panel.target_available_at.dt.as_unit("us").astype("int64"),
                 issue_time=panel.issue_time.dt.as_unit("us").astype("int64"),
                 test_indexes=test.index.to_numpy())
        script = Path(__file__).with_name("xbid_chronos_forecast.py")
        subprocess.run([str(python), str(script), str(source), str(result), str(model_path),
                        device, str(context_length)], check=True)
        return np.load(result, allow_pickle=False)


def score(test, estimates, directory):
    paths, metrics = [], []
    for name, forecast in estimates.items():
        if forecast.shape != (len(test), len(LEVELS)) or not np.isfinite(forecast).all():
            raise ValueError(f"Invalid forecast outputs from {name}")
        outcomes = test.target.to_numpy()
        known = np.isfinite(outcomes)
        error = outcomes[known, None] - forecast[known]
        levels = np.asarray(LEVELS)
        pinball = np.maximum(levels * error, (levels - 1) * error).mean()
        quantiles = {f"q{round(level * 100)}": forecast[:, i] for i, level in enumerate(LEVELS)}
        paths.append(test[["product", "issue_time", "target_start", "target_available_at", "target", "target_prints"]]
                     .assign(model=name, **quantiles))
        metrics.append(dict(model=name, predicted_products=len(test), scored_products=int(known.sum()),
                            pinball_eur_per_mwh=pinball, mae_eur_per_mwh=abs(error[:, LEVELS.index(0.5)]).mean(),
                            coverage_q10_q90=((error[:, 0] >= 0) & (error[:, -1] <= 0)).mean()))
    pd.concat(paths).to_csv(directory / "forecasts.csv", index=False)
    pd.DataFrame(metrics).to_csv(directory / "metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--test-start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--lead", type=int, default=30)
    parser.add_argument("--target-minutes", type=int, default=15)
    parser.add_argument("--chronos-model", type=Path)
    parser.add_argument("--chronos-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--context-length", type=int, default=384)
    args = parser.parse_args()
    if not (args.start < args.test_start <= args.end and args.lead >= args.target_minutes > 0
            and args.context_length >= 16):
        parser.error("Require chronological dates, a target after feature prints, and adequate context")
    panel = prepare_panel(args.database, args.start, args.end, args.lead, args.target_minutes)
    split = pd.Timestamp(args.test_start, tz="Europe/Rome").tz_convert("UTC")
    test = panel[panel.eligible & panel["product"].ge(split)]
    if test.empty or test.target.notna().sum() == 0:
        parser.error("No eligible scored test products")
    train = panel[panel.eligible & panel["product"].lt(split)
                  & panel.target_available_at.le(test.issue_time.min())].dropna(subset=["target"])
    if len(train) < 16:
        parser.error("Insufficient observations known at the first test cutoff")
    estimates = baseline_predictions(panel, train, test)
    if args.chronos_model:
        estimates["chronos2_covariates"] = chronos_predictions(panel, test, args.chronos_model, args.device,
                                                              args.context_length, args.chronos_python)
    args.output.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(args.output / "panel.parquet", index=False)
    score(test, estimates, args.output)
    provenance = {"database": str(args.database.resolve()), "chronos_model": str(args.chronos_model.resolve())
                  if args.chronos_model else None, "training_start": str(args.start),
                  "test_start": str(args.test_start), "test_end": str(args.end), "training_labels": len(train),
                  "maximum_training_label_available_at": train.target_available_at.max().isoformat(),
                  "earliest_test_issue": test.issue_time.min().isoformat(), "lead_to_gate_minutes": args.lead,
                  "target_window_minutes": args.target_minutes, "context_length": args.context_length,
                  "features": FEATURES, "quantile_levels": LEVELS}
    (args.output / "run.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Scored {test.target.notna().sum()} of {len(test)} eligible contracts. Outputs in {args.output}")


if __name__ == "__main__":
    main()
