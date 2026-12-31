"""Run P2 explainability from the project root."""
from src.config import FIGURES, RESULTS
from src.splits import SCHEMES
from src.preprocessing import get_xy, load_dataset
from src.splits import load_folds
from src.explainability import lasso_pipe, run_explainability

def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    X, y, groups = get_xy(df)
    cols = list(X.columns)
    dev_ids = df.index[df["set"] != "test"]
    test_ids = df.index[df["set"] == "test"]
    folds = {s: load_folds(s) for s in SCHEMES}
    final = lasso_pipe(cols).fit(X.loc[dev_ids], y.loc[dev_ids])
    Xt, yt = X.loc[test_ids], y.loc[test_ids]
    pred_t = final.predict(Xt)
    run_explainability(X, y, cols, folds, final, Xt, yt, pred_t, df, test_ids, groups)

if __name__ == "__main__":
    main()