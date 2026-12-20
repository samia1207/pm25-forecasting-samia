from pathlib import Path

SEED = 42
N_SPLITS = 5

# columns of the shared dataset sent by the teacher
DATE_COL = "date"
TARGET = "target"      # daily PM2.5 in ug/m3

ROOT = Path(__file__).resolve().parents[1]
DATA_PROCESSED = ROOT / "data" / "processed" / "shared_cleaned_dataset.csv"
FOLDS = ROOT / "folds"     # folds_temporal.json, folds_spatial.json, folds_standard.json
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"