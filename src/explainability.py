import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import combinations, product
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FIGURES, RESULTS, SEED
from src.preprocessing import GAS_COLS, get_xy, load_dataset, make_preprocessor
from src.splits import load_folds

MODEL_ID, GROUP, ALPHA = "lasso_pm25", "G1", 0.1
SCHEMES = ["temporal", "spatial", "standard"]
RNG = np.random.default_rng(SEED)
warnings.filterwarnings("ignore", category=UserWarning)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def lasso_pipe(cols, indicator=True, log_target=False, alpha=ALPHA):
    if indicator:
        pre = make_preprocessor(cols, "standard")
    else:
        pre = Pipeline([("prep", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    pipe = Pipeline([("pre", pre), ("m", Lasso(alpha=alpha, fit_intercept=True, max_iter=20000,
                                              tol=1e-4, random_state=SEED))])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe

def run_explainability(X, y, cols, folds, final, Xt, yt, pred_t, df, test_ids, groups):
    RNG = np.random.default_rng(SEED)
    # ---------- 4. permutation importance + ranking stability ----------
    fi, imp = [], {}
    for s in SCHEMES:
        for i, (tr, va) in enumerate(folds[s]):
            m = lasso_pipe(cols).fit(X.loc[tr], y.loc[tr]); Xv, yv = X.loc[va], y.loc[va]
            base = rmse(yv, m.predict(Xv)); vals = {}
            for f in cols:
                inc = []
                for _ in range(5):
                    Xp = Xv.copy(); Xp[f] = RNG.permutation(Xp[f].values)
                    inc.append(rmse(yv, m.predict(Xp)) - base)
                vals[f] = float(np.mean(inc))
            imp[(s, i)] = pd.Series(vals)
            rk = imp[(s, i)].rank(ascending=False, method="min").astype(int)
            for f in cols:
                fi.append(dict(model_id=MODEL_ID, model_group=GROUP, cv_repetition=0, cv_fold=i,
                               method="permutation_temporal" if s == "temporal" else "permutation", is_mandatory=True,
                               feature=f, importance=vals[f], rank=int(rk[f]), cv_scheme=s))
    # standardized coefficients on the development fit
    names = [c for c in cols if c in GAS_COLS] + [f"{c}_missing" for c in cols if c in GAS_COLS] + [c for c in cols if c not in GAS_COLS]
    coef = pd.Series(final.named_steps["m"].coef_, index=names)
    crk = coef.abs().rank(ascending=False, method="min").astype(int)
    for f in names:
        fi.append(dict(model_id=MODEL_ID, model_group=GROUP, cv_repetition=0, cv_fold=-1, method="linear_coef",
                       is_mandatory=False, feature=f, importance=abs(coef[f]), rank=int(crk[f]), cv_scheme="dev_fit"))
    pd.DataFrame(fi).to_csv(RESULTS / "feature_importance.csv", index=False)
    print("coefficients (non-zero):", int((coef != 0).sum()), "of", len(coef))
    print(coef[coef != 0].sort_values(key=abs, ascending=False).round(3).head(12).to_string())

    def top(series, k=5):
        return set(series.sort_values(ascending=False).index[:k])
    def jac(a, b):
        return len(a & b) / len(a | b)
    stab = []
    for s in SCHEMES:
        pairs = list(combinations(range(5), 2))
        rho = [stats.spearmanr(imp[(s, i)], imp[(s, j)])[0] for i, j in pairs]
        jc = [jac(top(imp[(s, i)]), top(imp[(s, j)])) for i, j in pairs]
        stab.append(dict(model_group=GROUP, model_a=MODEL_ID, model_b=MODEL_ID, comparison_axis="across_folds",
                         spearman_rho=float(np.mean(rho)), jaccard_top5=float(np.mean(jc)),
                         rho_threshold_met=bool(np.mean(rho) > 0.8), jaccard_threshold_met=bool(np.mean(jc) > 0.6),
                         notes=f"{s}: mean over 10 fold pairs; min rho {min(rho):.2f}"))
    meanimp = {s: pd.concat([imp[(s, i)] for i in range(5)], axis=1).mean(axis=1) for s in SCHEMES}
    for a, b in combinations(SCHEMES, 2):
        r = stats.spearmanr(meanimp[a], meanimp[b])[0]; j = jac(top(meanimp[a]), top(meanimp[b]))
        stab.append(dict(model_group=GROUP, model_a=f"{MODEL_ID}_{a}", model_b=f"{MODEL_ID}_{b}",
                         comparison_axis="across_schemes", spearman_rho=float(r), jaccard_top5=float(j),
                         rho_threshold_met=bool(r > 0.8), jaccard_threshold_met=bool(j > 0.6),
                         notes="mean permutation importance over the 5 folds of each scheme"))
    pd.DataFrame(stab).to_csv(RESULTS / "ranking_stability.csv", index=False)
    print(pd.DataFrame(stab)[["comparison_axis", "model_a", "model_b", "spearman_rho", "jaccard_top5", "notes"]].round(3).to_string())
    for s in SCHEMES:
        print(s, "top5:", list(meanimp[s].sort_values(ascending=False).index[:5]), meanimp[s].sort_values(ascending=False).round(3).head(5).tolist())

    res = yt.values - pred_t
    # local cases: Lasso is additive, contribution = coefficient x standardized value
    Z = final.named_steps["pre"].transform(Xt)
    contrib = Z * final.named_steps["m"].coef_
    chosen = {}
    for name, lo, hi in [("low (<10)", 0, 10), ("medium (10-25)", 10, 25), ("high (25-50)", 25, 50), ("extreme (>50)", 50, 1e9)]:
        idx = np.where((yt.values >= lo) & (yt.values < hi))[0]
        target = np.median(yt.values[idx]); chosen[name] = idx[np.argmin(np.abs(yt.values[idx] - target))]
    chosen["largest error"] = int(np.argmax(np.abs(res)))
    cases = []
    for name, i in chosen.items():
        order = np.argsort(-np.abs(contrib[i]))[:3]
        cases.append(dict(case=name, date=df.loc[test_ids[i], "date"].date(), station=int(groups.loc[test_ids[i]]),
                          observed=round(float(yt.values[i]), 2), predicted=round(float(pred_t[i]), 2),
                          error=round(float(res[i]), 2),
                          top_contributions="; ".join(f"{names[j]} {contrib[i][j]:+.2f}" for j in order)))
    pd.DataFrame(cases).to_csv(RESULTS / "local_cases.csv", index=False)
    print(pd.DataFrame(cases).to_string())

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    t10 = meanimp["temporal"].sort_values(ascending=False).head(10)[::-1]
    sd = pd.concat([imp[("temporal", i)] for i in range(5)], axis=1).std(axis=1)[t10.index]
    ax[0].barh(t10.index, t10.values, xerr=sd.values, color="#1f77b4", capsize=3); ax[0].set_xlabel("RMSE increase when permuted (µg/m³)"); ax[0].set_title("(a) Permutation importance, temporal CV")
    c10 = coef[coef != 0].sort_values(key=abs, ascending=False).head(10)[::-1]
    ax[1].barh(c10.index, c10.values, color=["#d62728" if v < 0 else "#1f77b4" for v in c10.values]); ax[1].axvline(0, color="k", lw=.8)
    ax[1].set_xlabel("Standardized coefficient"); ax[1].set_title("(b) Lasso coefficients (development fit)"); plt.tight_layout(); plt.savefig(FIGURES / "fig_importance.png", dpi=200); plt.close()
