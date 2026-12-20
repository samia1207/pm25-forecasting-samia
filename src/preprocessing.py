import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.config import DATA_PROCESSED, DATE_COL, TARGET
from src.features import build_features

GAS_COLS = ["NO2", "CO", "O3"]
# never inputs: target, row/fold bookkeeping, station id and coordinates
NOT_FEATURES = [TARGET, "row_id", "fold", "set", "id", "latitude", "longitude"]


def load_dataset():
    """Shared dataset + features. The index is row_id, so the fold files (row_id lists) work
    directly with .loc. Columns 'set' (training / validation / test) tells the final test rows."""
    df = pd.read_csv(DATA_PROCESSED, parse_dates=[DATE_COL])
    df = build_features(df).sort_values("row_id")
    return df.set_index("row_id", drop=False)


def feature_columns(df):
    return [c for c in df.select_dtypes("number").columns if c not in NOT_FEATURES]


def get_xy(df):
    cols = feature_columns(df)
    return df[cols], df[TARGET], df["id"]


def make_preprocessor(feature_cols, scale="standard"):
    """Fitted on the training fold only (use it inside the model Pipeline).
    NO2, CO, O3: median + missingness indicator (no forward-fill). Other columns: median.
    scale: 'standard', 'robust' or None (trees do not need scaling)."""
    gas = [c for c in feature_cols if c in GAS_COLS]
    other = [c for c in feature_cols if c not in GAS_COLS]
    gas_branch = FeatureUnion([
        ("median", SimpleImputer(strategy="median")),
        ("missing", MissingIndicator(features="all")),
    ])
    steps = [("prep", ColumnTransformer([
        ("gas", gas_branch, gas),
        ("other", SimpleImputer(strategy="median"), other),
    ]))]
    if scale == "standard":
        steps.append(("scale", StandardScaler()))
    elif scale == "robust":
        steps.append(("scale", RobustScaler()))
    return Pipeline(steps)