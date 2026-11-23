"""Run offline Chronos inference on a regular as-of XBID feature panel."""

import argparse
from pathlib import Path

import numpy as np


def predict(source, model_path, device, context_length):
    import torch
    from chronos import Chronos2Pipeline

    with np.load(source, allow_pickle=False) as archive:
        target = archive["target"]
        features = archive["features"]
        names = archive["feature_names"].tolist()
        levels = archive["quantile_levels"].tolist()
        resolved_at = archive["available_at"]
        issue_at = archive["issue_time"]
        indexes = archive["test_indexes"]
    torch.set_num_threads(2)
    model = Chronos2Pipeline.from_pretrained(str(model_path), device_map=device, local_files_only=True)
    forecasts = []
    for offset in range(0, len(indexes), 16):
        inputs = []
        for i in indexes[offset:offset + 16]:
            history = slice(max(0, i - context_length), i)
            labels = np.where(resolved_at[history] <= issue_at[i], target[history], np.nan)
            if np.isfinite(labels).sum() < 16:
                raise ValueError(f"Insufficient resolved Chronos context at product index {i}")
            visible = np.where((issue_at[history] <= issue_at[i])[:, None], features[history], np.nan)
            inputs.append({"target": labels, "past_covariates": dict(zip(names, visible.T)),
                           "future_covariates": dict(zip(names, features[i:i + 1].T))})
        quantiles, _ = model.predict_quantiles(inputs, prediction_length=1, quantile_levels=levels,
                                               context_length=context_length, batch_size=16, cross_learning=False)
        forecasts.extend(q.detach().cpu().numpy().reshape(-1, len(levels))[-1] for q in quantiles)
    return np.sort(np.asarray(forecasts), axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("device")
    parser.add_argument("context_length", type=int)
    args = parser.parse_args()
    np.save(args.output, predict(args.source, args.model, args.device, args.context_length))


if __name__ == "__main__":
    main()
