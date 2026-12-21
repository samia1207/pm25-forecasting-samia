
from pathlib import Path
import sys
import platform
import warnings

import numpy as np
import pandas as pd
import sklearn

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error
)

# Ignore the specific empty-feature imputer warning
warnings.filterwarnings(
    "ignore",
    message="Skipping features without any observed values"
)

# Find the project root directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import load_dataset, feature_columns
from src.run_training import make_model
from src.config import TARGET
from src.splits import SCHEMES, load_folds

# Create the results directory if it does not exist
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

ALPHA = 0.1
FIT_INTERCEPT = True
RANDOM_SEED = 42
# ============================================================
# 1. LOAD DATASET AND CROSS-VALIDATION FOLDS
# ============================================================

print("Loading dataset...")

df = load_dataset()

# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"])

# Get the feature columns
FEATURES = feature_columns(df)

print(f"Dataset loaded: {df.shape}")
print(f"Number of features: {len(FEATURES)}")

# Load the three cross-validation strategies
folds_by_scheme = {}

for scheme in SCHEMES:
    folds_by_scheme[scheme] = load_folds(scheme)

    print(
        f"{scheme}: "
        f"{len(folds_by_scheme[scheme])} folds loaded"
    )


# ============================================================
# 2. EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    return {
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred) * 100
    }


# ============================================================
# 3. RUN CROSS-VALIDATION
# ============================================================

fold_results = []
all_predictions = []

for scheme, folds in folds_by_scheme.items():

    print(f"\nEvaluating {scheme} cross-validation...")

    for fold_number, (train_ids, val_ids) in enumerate(folds, start=1):

        train_data = df.loc[train_ids]
        val_data = df.loc[val_ids]

        # Safety check: the independent test set must not be used
        assert not (train_data["set"] == "test").any()
        assert not (val_data["set"] == "test").any()

        # Train the model
        model = make_model(
            FEATURES,
            alpha=ALPHA,
            fit_intercept=FIT_INTERCEPT
        )

        model.fit(
            train_data[FEATURES],
            train_data[TARGET]
        )

        # Generate predictions
        predictions = model.predict(val_data[FEATURES])

        # Calculate metrics
        metrics = calculate_metrics(
            val_data[TARGET],
            predictions
        )

        fold_results.append({
            "scheme": scheme,
            "fold": fold_number,
            "train_size": len(train_data),
            "validation_size": len(val_data),
            **metrics
        })

        # Save actual and predicted values
        for row_id, actual, predicted in zip(
            val_data.index,
            val_data[TARGET],
            predictions
        ):
            all_predictions.append({
                "scheme": scheme,
                "fold": fold_number,
                "row_id": row_id,
                "date": df.loc[row_id, "date"],
                "actual": actual,
                "predicted": predicted
            })

        print(
            f"  Fold {fold_number}: "
            f"RMSE = {metrics['RMSE']:.4f}"
        )

print("\nCross-validation completed!")
# ============================================================
# 4. CROSS-VALIDATION SUMMARY
# ============================================================

fold_results_df = pd.DataFrame(fold_results)

summary_results = []

for scheme, group in fold_results_df.groupby("scheme"):

    for metric in ["RMSE", "MAE", "R2", "MAPE"]:

        summary_results.append({
            "scheme": scheme,
            "metric": metric,
            "mean": group[metric].mean(),
            "std": group[metric].std(ddof=1)
        })

summary_df = pd.DataFrame(summary_results)

print("\nCross-validation summary:")
print(summary_df.round(4).to_string(index=False))


# ============================================================
# 5. BOOTSTRAP 95% CONFIDENCE INTERVALS
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)

bootstrap_results = []

for scheme, group in fold_results_df.groupby("scheme"):

    for metric in ["RMSE", "MAE", "R2", "MAPE"]:

        scores = group[metric].to_numpy()
        bootstrap_means = []

        for _ in range(10000):
            sample = rng.choice(
                scores,
                size=len(scores),
                replace=True
            )
            bootstrap_means.append(sample.mean())

        lower = np.percentile(bootstrap_means, 2.5)
        upper = np.percentile(bootstrap_means, 97.5)

        bootstrap_results.append({
            "scheme": scheme,
            "metric": metric,
            "ci_95_lower": lower,
            "ci_95_upper": upper
        })

bootstrap_df = pd.DataFrame(bootstrap_results)

print("\nBootstrap 95% confidence intervals:")
print(bootstrap_df.round(4).to_string(index=False))


# ============================================================
# 6. OPTIMISM GAPS
# ============================================================

mean_rmse = summary_df[
    summary_df["metric"] == "RMSE"
].set_index("scheme")["mean"]

random_rmse = mean_rmse["standard"]

optimism_df = pd.DataFrame([
    {
        "comparison": "Random - Temporal",
        "random_rmse": random_rmse,
        "other_rmse": mean_rmse["temporal"],
        "optimism_gap": random_rmse - mean_rmse["temporal"]
    },
    {
        "comparison": "Random - Spatial",
        "random_rmse": random_rmse,
        "other_rmse": mean_rmse["spatial"],
        "optimism_gap": random_rmse - mean_rmse["spatial"]
    }
])

print("\nOptimism gaps:")
print(optimism_df.round(4).to_string(index=False))

# ============================================================
# 7. TRAINING-SIZE EXPERIMENT
# ============================================================

print("\nRunning training-size experiment...")

# Use only development data (training + validation)
development_df = df[df["set"].isin(["training", "validation"])].copy()

# Chronological training pool: dates before 2024
training_pool = development_df[
    development_df["date"] < "2024-01-01"
].sort_values("date")

# Fixed validation period: year 2024
fixed_validation = development_df[
    (development_df["date"] >= "2024-01-01") &
    (development_df["date"] < "2025-01-01")
].copy()

print("Training pool:", len(training_pool))
print("Fixed validation:", len(fixed_validation))

training_size_results = []

fractions = [0.10, 0.25, 0.50, 0.75, 1.00]

for fraction in fractions:

    sample_size = int(len(training_pool) * fraction)

    # Select the earliest chronological portion
    subset = training_pool.iloc[:sample_size]

    model = make_model(
        FEATURES,
        alpha=ALPHA,
        fit_intercept=FIT_INTERCEPT
    )

    model.fit(
        subset[FEATURES],
        subset[TARGET]
    )

    predictions = model.predict(fixed_validation[FEATURES])

    metrics = calculate_metrics(
        fixed_validation[TARGET],
        predictions
    )

    training_size_results.append({
        "training_fraction": fraction,
        "training_size": len(subset),
        "validation_size": len(fixed_validation),
        **metrics
    })

    print(
        f"{fraction:.0%} of training data "
        f"({len(subset)} rows): "
        f"RMSE = {metrics['RMSE']:.4f}"
    )

training_size_df = pd.DataFrame(training_size_results)

print("\nTraining-size results:")
print(training_size_df.round(4).to_string(index=False))

# ============================================================
# 8. FINAL INDEPENDENT FUTURE TEST EVALUATION
# ============================================================

print("\nRunning final future test evaluation...")

# Train on all development data (training + validation)
final_train = df[
    df["set"].isin(["training", "validation"])
].copy()

# Keep the independent test data separate
final_test = df[df["set"] == "test"].copy()

assert len(final_test) > 0
assert final_train["date"].max() < final_test["date"].min()

print("Final training rows:", len(final_train))
print("Future test rows:", len(final_test))

# Train the final model
final_model = make_model(
    FEATURES,
    alpha=ALPHA,
    fit_intercept=FIT_INTERCEPT
)

final_model.fit(
    final_train[FEATURES],
    final_train[TARGET]
)

# Predict future PM2.5 values
y_test_pred = final_model.predict(final_test[FEATURES])

# Calculate final test metrics
test_metrics = calculate_metrics(
    final_test[TARGET],
    y_test_pred
)

print("\nIndependent future test results:")
for metric, value in test_metrics.items():
    print(f"{metric}: {value:.4f}")


# ============================================================
# 9. MONTHLY TEST RMSE
# ============================================================

test_predictions = final_test[
    ["date", "id", TARGET]
].copy()

test_predictions["y_pred"] = y_test_pred
test_predictions["month"] = test_predictions["date"].dt.to_period("M")

monthly_rmse = (
    test_predictions.groupby("month")
    .apply(
        lambda group: np.sqrt(
            mean_squared_error(
                group[TARGET],
                group["y_pred"]
            )
        ),
        include_groups=False
    )
    .reset_index(name="RMSE")
)

monthly_rmse["month"] = monthly_rmse["month"].astype(str)

print("\nMonthly future test RMSE:")
print(monthly_rmse.round(4).to_string(index=False))

# ============================================================
# 10. SAVE ALL RESULTS
# ============================================================

print("\nSaving evaluation results...")

# Prepare one combined results table
result_records = []

# Fold-level metrics
for record in fold_results:
    result_records.append({
        "result_type": "fold_metric",
        **record
    })

# Cross-validation summary
for record in summary_df.to_dict("records"):
    result_records.append({
        "result_type": "cv_summary",
        **record
    })

# Bootstrap confidence intervals
for record in bootstrap_df.to_dict("records"):
    result_records.append({
        "result_type": "bootstrap_ci",
        **record
    })

# Optimism gaps
for record in optimism_df.to_dict("records"):
    result_records.append({
        "result_type": "optimism_gap",
        **record
    })

# Training-size experiment
for record in training_size_df.to_dict("records"):
    result_records.append({
        "result_type": "training_size",
        **record
    })

# Independent future test metrics
for metric, value in test_metrics.items():
    result_records.append({
        "result_type": "future_test",
        "metric": metric,
        "value": value
    })

# Monthly RMSE
for record in monthly_rmse.to_dict("records"):
    result_records.append({
        "result_type": "monthly_test_rmse",
        **record
    })

# Save combined results
results_df = pd.DataFrame(result_records)

results_path = RESULTS_DIR / "role3_results.csv"
results_df.to_csv(results_path, index=False)

# Save actual and predicted values for CV
predictions_df = pd.DataFrame(all_predictions)

predictions_path = RESULTS_DIR / "role3_predictions.csv"
predictions_df.to_csv(predictions_path, index=False)

# Save future test predictions separately
test_predictions_path = RESULTS_DIR / "role3_test_predictions.csv"
test_predictions.to_csv(test_predictions_path, index=False)


# ============================================================
# 11. SAVE EXPERIMENT INFORMATION
# ============================================================

experiments_df = pd.DataFrame([{
    "model": "Lasso",
    "alpha": ALPHA,
    "fit_intercept": FIT_INTERCEPT,
    "bootstrap_random_seed": RANDOM_SEED,
    "python_version": platform.python_version(),
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "sklearn_version": sklearn.__version__,
    "operating_system": platform.platform(),
    "processor": platform.processor(),
    "development_rows": len(final_train),
    "future_test_rows": len(final_test),
    "development_start": str(final_train["date"].min().date()),
    "development_end": str(final_train["date"].max().date()),
    "test_start": str(final_test["date"].min().date()),
    "test_end": str(final_test["date"].max().date())
}])

experiments_path = RESULTS_DIR / "role3_experiments.csv"
experiments_df.to_csv(experiments_path, index=False)


# ============================================================
# 12. FINAL MESSAGE
# ============================================================

print("\nEvaluation completed successfully!")

print("\nFiles saved:")
print(results_path)
print(predictions_path)
print(test_predictions_path)
print(experiments_path)