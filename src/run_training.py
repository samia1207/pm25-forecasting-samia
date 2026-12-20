"""
Role 2 - Lasso training and tuning for PM2.5 forecasting.

Run from the repository root:
    python -m src.run_training

The supplied fold files contain row_id values. Every fold gets a fresh
preprocessing pipeline, fitted only on that fold's training rows.
"""
from __future__ import annotations

import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline

from src.config import RESULTS, SEED, TARGET
from src.preprocessing import feature_columns, load_dataset, make_preprocessor
from src.splits import SCHEMES, load_folds

ALPHAS = [0.001, 0.01, 0.1, 1, 10]
FIT_INTERCEPTS = [True, False]
TOP_N = 3
MAX_ITER = 20000
TOL = 1e-4


def make_model(feature_cols: list[str], alpha: float, fit_intercept: bool) -> Pipeline:
    """Create a fresh preprocessing + Lasso pipeline for one fold."""
    return Pipeline([
        ("preprocessing", make_preprocessor(feature_cols, scale="standard")),
        ("lasso", Lasso(
            alpha=alpha,
            fit_intercept=fit_intercept,
            max_iter=MAX_ITER,
            tol=TOL,
            random_state=SEED,
        )),
    ])


def evaluate_configuration(
    df: pd.DataFrame,
    feature_cols: list[str],
    folds: list[tuple[list[int], list[int]]],
    alpha: float,
    fit_intercept: bool,
    scheme: str,
) -> dict:
    """Evaluate one parameter configuration on all supplied folds."""
    fold_rmses = []
    fit_times = []
    inference_times = []
    model_sizes = []
    total_train_rows = 0
    total_validation_rows = 0

    for fold_number, (train_ids, validation_ids) in enumerate(folds, start=1):
        train = df.loc[train_ids]
        validation = df.loc[validation_ids]

        X_train = train[feature_cols]
        y_train = train[TARGET].astype(float)
        X_validation = validation[feature_cols]
        y_validation = validation[TARGET].astype(float)

        model = make_model(feature_cols, alpha, fit_intercept)

        fit_start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - fit_start

        inference_start = time.perf_counter()
        predictions = model.predict(X_validation)
        inference_seconds = time.perf_counter() - inference_start

        rmse = float(np.sqrt(np.mean((y_validation.to_numpy() - predictions) ** 2)))
        model_size = len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))

        fold_rmses.append(rmse)
        fit_times.append(fit_seconds)
        inference_times.append(inference_seconds)
        model_sizes.append(model_size)
        total_train_rows += len(train)
        total_validation_rows += len(validation)

    return {
        "cv_strategy": scheme,
        "alpha": alpha,
        "fit_intercept": fit_intercept,
        "mean_rmse": float(np.mean(fold_rmses)),
        "std_rmse": float(np.std(fold_rmses, ddof=1)) if len(fold_rmses) > 1 else 0.0,
        "fold_rmses": ";".join(f"{value:.8f}" for value in fold_rmses),
        "fit_time_mean_s": float(np.mean(fit_times)),
        "fit_time_total_s": float(np.sum(fit_times)),
        "inference_time_mean_s": float(np.mean(inference_times)),
        "inference_time_total_s": float(np.sum(inference_times)),
        "model_size_mean_bytes": float(np.mean(model_sizes)),
        "n_folds": len(folds),
        "train_rows_total_across_folds": total_train_rows,
        "validation_rows_total_across_folds": total_validation_rows,
        "experiment_type": "grid_search",
    }


def neighboring_alphas(alpha: float) -> list[float]:
    """Return the immediate candidate alpha below/above the selected alpha."""
    position = ALPHAS.index(alpha)
    neighbors = []
    if position > 0:
        neighbors.append(ALPHAS[position - 1])
    if position < len(ALPHAS) - 1:
        neighbors.append(ALPHAS[position + 1])
    return neighbors


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("Loading shared dataset and past-only features...")
    df = load_dataset()
    feature_cols = feature_columns(df)

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' was not found.")
    if not feature_cols:
        raise ValueError("No numeric predictor columns were found.")
    if df.index.has_duplicates:
        raise ValueError("row_id index is not unique; fold lookup would be ambiguous.")

    print(f"Dataset rows: {len(df):,}")
    print(f"Predictor columns: {len(feature_cols)}")
    print(f"Predictors: {', '.join(feature_cols)}")

    all_records = []

    for scheme in SCHEMES:
        print(f"\n===== {scheme.upper()} CV =====")
        folds = load_folds(scheme)
        if not folds:
            raise ValueError(f"No folds found for strategy: {scheme}")

        # Keep test rows out of every training and validation fold.
        for train_ids, validation_ids in folds:
            if set(train_ids) & set(validation_ids):
                raise ValueError(f"Train/validation overlap found in {scheme} folds.")
            if "set" in df.columns:
                if (df.loc[train_ids, "set"] == "test").any():
                    raise ValueError(f"Future test rows found in {scheme} training fold.")
                if (df.loc[validation_ids, "set"] == "test").any():
                    raise ValueError(f"Future test rows found in {scheme} validation fold.")

        search_start = time.perf_counter()
        scheme_records = []

        # Full grid: 5 alpha values x 2 intercept settings = 10 configurations.
        for alpha in ALPHAS:
            for fit_intercept in FIT_INTERCEPTS:
                result = evaluate_configuration(
                    df, feature_cols, folds, alpha, fit_intercept, scheme
                )
                scheme_records.append(result)
                print(
                    f"alpha={alpha:<6} intercept={str(fit_intercept):<5} "
                    f"RMSE={result['mean_rmse']:.5f}"
                )

        search_seconds = time.perf_counter() - search_start

        # Rank the 10 configurations by mean validation RMSE.
        ranked = sorted(scheme_records, key=lambda row: row["mean_rmse"])
        top_keys = {
            (row["alpha"], row["fit_intercept"]) for row in ranked[:TOP_N]
        }

        for row in scheme_records:
            row["is_top_3"] = (
                row["alpha"], row["fit_intercept"]
            ) in top_keys
            row["search_time_s"] = search_seconds
            row["rank"] = next(
                i for i, ranked_row in enumerate(ranked, start=1)
                if (ranked_row["alpha"], ranked_row["fit_intercept"])
                == (row["alpha"], row["fit_intercept"])
            )
            all_records.append(row)

        # Robustness: test the immediate lower/higher alpha for EVERY top-3
        # configuration. Keep fit_intercept unchanged and retain the reference
        # configuration in the output, even when two checks use the same alpha.
        for selected in ranked[:TOP_N]:
            for adjacent_alpha in neighboring_alphas(selected["alpha"]):
                robust_result = evaluate_configuration(
                    df,
                    feature_cols,
                    folds,
                    adjacent_alpha,
                    selected["fit_intercept"],
                    scheme,
                )
                robust_result["experiment_type"] = "robustness_neighbor"
                robust_result["is_top_3"] = False
                robust_result["search_time_s"] = np.nan
                robust_result["rank"] = np.nan
                robust_result["robustness_reference_alpha"] = selected["alpha"]
                robust_result["robustness_reference_fit_intercept"] = selected["fit_intercept"]
                robust_result["robustness_direction"] = (
                    "lower" if adjacent_alpha < selected["alpha"] else "higher"
                )
                all_records.append(robust_result)

        print(f"Top 3 for {scheme}:")
        for rank, row in enumerate(ranked[:TOP_N], start=1):
            print(
                f"  {rank}. alpha={row['alpha']}, "
                f"fit_intercept={row['fit_intercept']}, "
                f"mean RMSE={row['mean_rmse']:.5f}"
            )

    output = pd.DataFrame(all_records)
    # Put the most useful identifying columns first.
    first_columns = [
        "cv_strategy", "experiment_type", "rank", "is_top_3",
        "alpha", "fit_intercept", "mean_rmse", "std_rmse", "fold_rmses",
        "search_time_s", "fit_time_mean_s", "fit_time_total_s",
        "inference_time_mean_s", "inference_time_total_s",
        "model_size_mean_bytes", "n_folds",
        "train_rows_total_across_folds", "validation_rows_total_across_folds",
        "robustness_reference_alpha", "robustness_reference_fit_intercept",
        "robustness_direction",
    ]
    output = output[
        [column for column in first_columns if column in output.columns]
        + [column for column in output.columns if column not in first_columns]
    ]

    output_path = RESULTS / "hyperparameters.csv"
    output.to_csv(output_path, index=False)

    print("\nTraining and tuning completed.")
    print(f"Saved: {output_path}")
    print(f"Total experiment rows: {len(output)}")
    print("Note: future test rows were not used for tuning or model selection.")


if __name__ == "__main__":
    main()
