import json

from src.config import FOLDS
from src.preprocessing import load_dataset

SCHEMES = ["temporal", "spatial", "standard"]


def load_folds(scheme):
    """Folds made by the teacher. Returns a list of (train_row_ids, validation_row_ids).
    Use them with X.loc[ids] on the table from load_dataset()."""
    with open(FOLDS / f"folds_{scheme}.json") as f:
        folds = json.load(f)
    return [(x["train_indices"], x["validation_indices"]) for x in folds]


def check_folds():
    """Quick checks that the fold files are valid and never touch the test rows."""
    df = load_dataset()
    test_ids = set(df.index[df["set"] == "test"])
    for scheme in SCHEMES:
        print(f"\n{scheme}")
        for i, (tr, va) in enumerate(load_folds(scheme)):
            d_tr, d_va = df.loc[tr], df.loc[va]
            msg = f"  fold {i}: train {len(tr)}, val {len(va)}"
            assert not set(tr) & set(va), "train and validation overlap"
            assert not (set(tr) | set(va)) & test_ids, "test rows inside a fold"
            if scheme == "temporal":
                gap = (d_va["date"].min() - d_tr["date"].max()).days
                assert gap >= 2, "no one-day gap"   # a 1-day gap means one empty day in between
                msg += f", gap {gap - 1} day(s) between train end and validation start"
            if scheme == "spatial":
                assert not set(d_tr["id"]) & set(d_va["id"]), "a station is in both sets"
                msg += f", stations {d_tr['id'].nunique()} / {d_va['id'].nunique()}"
            print(msg, "-> ok")
    print(f"\ntest rows: {len(test_ids)} (from {df.loc[list(test_ids), 'date'].min().date()})")


if __name__ == "__main__":
    check_folds()