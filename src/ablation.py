import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats


from src.config import FIGURES, RESULTS, SEED
from src.preprocessing import (
    GAS_COLS,
    get_xy,
    load_dataset,
    make_preprocessor
)
from src.splits import load_folds

from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# Model configuration
MODEL_ID = "lasso_pm25"
GROUP = "G1"
ALPHA = 0.1
SCHEMES = ["temporal", "spatial", "standard"]

RNG = np.random.default_rng(SEED)

# Load project data
df = load_dataset()
X, y, groups = get_xy(df)

cols = list(X.columns)

dev_ids = df.index[df["set"] != "test"]
test_ids = df.index[df["set"] == "test"]

folds = {s: load_folds(s) for s in SCHEMES}

# Fit the final model
final = None
yt = y.loc[test_ids]
Xt = X.loc[test_ids]

def rmse(a, b):
    return float(np.sqrt(np.mean(
        (np.asarray(a) - np.asarray(b)) ** 2
    )))


def lasso_pipe(cols, indicator=True, log_target=False, alpha=ALPHA):

    if indicator:
        pre = make_preprocessor(cols, "standard")
    else:
        pre = Pipeline([
            ("prep", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ])

    pipe = Pipeline([
        ("pre", pre),
        ("m", Lasso(
            alpha=alpha,
            fit_intercept=True,
            max_iter=20000,
            tol=1e-4,
            random_state=SEED
        ))
    ])

    if log_target:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1
        )

    return pipe


def boot_ci(values, n=10000):
    values = np.asarray(values)

    means = RNG.choice(
        values,
        size=(n, len(values)),
        replace=True
    ).mean(axis=1)

    return (
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5))
    )
final = lasso_pipe(cols).fit(X.loc[dev_ids], y.loc[dev_ids])
pred_t = final.predict(Xt)

# ---------- 3. ablation (ablation.csv) ----------
fam = {
    "remove_AOD": [c for c in cols if c.startswith("AOD")],
    "remove_NO2_CO_O3": [c for c in cols if c.split("_")[0] in GAS_COLS],
    "remove_meteo": ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "temperature_celsius_diff1"],
    "remove_calendar": ["doy_sin", "doy_cos"],
    "remove_lags_rolling": [c for c in cols if any(t in c for t in ["_lag", "_roll", "_diff", "_rate"])],
}
for n_, c_ in fam.items():
    print(n_, len(c_), "features removed")
variants = [("feature_group", v, dict(cols=[c for c in cols if c not in f])) for v, f in fam.items()]
variants += [("preprocessing", "no_missing_indicator", dict(cols=cols, indicator=False)),
             ("preprocessing", "log1p_target", dict(cols=cols, log_target=True))]
abl, abl_fold = [], {}
for s in ["temporal", "spatial"]:
    def scores(kw):
        out = []
        for tr, va in folds[s]:
            c = kw["cols"]
            m = lasso_pipe(c, kw.get("indicator", True), kw.get("log_target", False), kw.get("alpha", ALPHA)).fit(X.loc[tr, c], y.loc[tr])
            out.append(rmse(y.loc[va], m.predict(X.loc[va, c])))
        return np.array(out)
    full = scores(dict(cols=cols))
    for i, v in enumerate(full):
        abl.append(dict(model_id=MODEL_ID, model_group=GROUP, ablation_axis="reference", variant="full", cv_scheme=s,
                        cv_fold=i, metric="rmse", value=v, delta_vs_full=0.0, delta_ci_lower=np.nan,
                        delta_ci_upper=np.nan, random_state=SEED, notes="all 30 features"))
    for axis, v, kw in variants:
        note = "alpha = 0.1 kept (not re-tuned)"
        if v == "log1p_target":   # alpha 0.1 is too weak on the log scale (predictions explode), so alpha is re-tuned on the same folds
            cand = {a: scores(dict(cols=cols, log_target=True, alpha=a)) for a in [0.001, 0.01, 0.1, 1, 10]}
            a_best = min(cand, key=lambda a: cand[a].mean()); sc = cand[a_best]
            note = f"alpha re-tuned on the same folds: best alpha = {a_best}; RMSE with alpha 0.1 = {cand[0.1].mean():.4g}"
            print(s, "log1p candidates:", {a: round(float(c.mean()), 4) for a, c in cand.items()})
        else:
            sc = scores(kw)
        d = sc - full; lo, hi = boot_ci(d); abl_fold[(s, v)] = (sc, d, lo, hi)
        for i in range(5):
            abl.append(dict(model_id=MODEL_ID, model_group=GROUP, ablation_axis=axis, variant=v, cv_scheme=s,
                            cv_fold=i, metric="rmse", value=sc[i], delta_vs_full=d[i], delta_ci_lower=np.nan,
                            delta_ci_upper=np.nan, random_state=SEED, notes=""))
        abl.append(dict(model_id=MODEL_ID, model_group=GROUP, ablation_axis=axis, variant=v, cv_scheme=s,
                        cv_fold=-1, metric="rmse", value=sc.mean(), delta_vs_full=d.mean(), delta_ci_lower=lo,
                        delta_ci_upper=hi, random_state=SEED,
                        notes="mean over 5 folds; CI = bootstrap of the 5 fold differences; " + note))
    abl.append(dict(model_id=MODEL_ID, model_group=GROUP, ablation_axis="reference", variant="full", cv_scheme=s,
                    cv_fold=-1, metric="rmse", value=full.mean(), delta_vs_full=0.0, delta_ci_lower=np.nan,
                    delta_ci_upper=np.nan, random_state=SEED, notes="mean over 5 folds"))
    print(s, "full", round(full.mean(), 4), {v: (round(abl_fold[(s, v)][1].mean(), 4), round(abl_fold[(s, v)][2], 3), round(abl_fold[(s, v)][3], 3)) for _, v, _ in variants})
pd.DataFrame(abl).to_csv(RESULTS / "ablation.csv", index=False)

# ---------- 5. error analysis on the future test ----------
res = yt.values - pred_t
bands = pd.cut(yt, [-np.inf, 10, 25, 50, np.inf], labels=["<10", "10-25", "25-50", ">50"])
eb = pd.DataFrame({"band": bands.values, "y": yt.values, "p": pred_t, "res": res}).groupby("band", observed=True).apply(
    lambda g: pd.Series({"n": len(g), "RMSE": rmse(g.y, g.p), "MAE": np.mean(np.abs(g.res)), "mean_residual": g.res.mean()}), include_groups=False)
print(eb.round(3).to_string())
st = pd.DataFrame({"id": groups.loc[test_ids].values, "y": yt.values, "p": pred_t}).groupby("id").apply(
    lambda g: pd.Series({"n": len(g), "RMSE": rmse(g.y, g.p)}), include_groups=False)
st = st[st.n >= 30].sort_values("RMSE")
print("stations n>=30:", len(st), "| best 3:", st.head(3).round(2).to_dict("index"), "| worst 3:", st.tail(3).round(2).to_dict("index"))


# ---------- 6. training-size study (to check the team's numbers) ----------
pool = df[(df["set"] != "test") & (df["date"] < "2024-01-01")]; val = df[(df["set"] != "test") & (df["date"] >= "2024-01-01")]
ts = []
for fr in [0.10, 0.25, 0.50, 0.75, 1.00]:
    sub = pool.iloc[: int(len(pool) * fr)]
    m = lasso_pipe(cols).fit(X.loc[sub.index], y.loc[sub.index]); ts.append((fr, len(sub), rmse(y.loc[val.index], m.predict(X.loc[val.index]))))
print("training size:", [(a, b, round(c, 4)) for a, b, c in ts], "| val rows", len(val))


# ---------- figures ----------
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Figure 5: Ablation study
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)

for a, s in zip(ax, ["temporal", "spatial"]):
    vs = [v for _, v, _ in variants]
    dm = [abl_fold[(s, v)][1].mean() for v in vs]
    lo = [abl_fold[(s, v)][1].mean() - abl_fold[(s, v)][2] for v in vs]
    hi = [abl_fold[(s, v)][3] - abl_fold[(s, v)][1].mean() for v in vs]

    a.barh(vs, dm, xerr=[lo, hi], color="#1f77b4", capsize=3)
    a.axvline(0, color="k", lw=.8)
    a.invert_yaxis()
    a.set_title(f"({'a' if s == 'temporal' else 'b'}) {s.capitalize()} CV")
    a.set_xlabel("ΔRMSE vs full model (µg/m³)")

plt.tight_layout()
plt.savefig(FIGURES / "fig_ablation.png", dpi=200)
plt.close()

# Figure 6: Error analysis
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))

ax[0].scatter(pred_t, yt.values, s=4, alpha=.25, color="#1f77b4")
lim = [0, 120]
ax[0].plot(lim, lim, "k--", lw=.8)
ax[0].set_xlim(0, 40)
ax[0].set_ylim(0, 120)
ax[0].set_xlabel("Predicted PM2.5 (µg/m³)")
ax[0].set_ylabel("Observed PM2.5 (µg/m³)")
ax[0].set_title("(a) Observed vs predicted, future test")

ax[1].bar(eb.index.astype(str), eb["mean_residual"], color="#1f77b4")

for i, (b, r) in enumerate(eb.iterrows()):
    ax[1].text(
        i, r["mean_residual"], f"n={int(r['n'])}",
        ha="center", va="bottom", fontsize=9
    )

ax[1].set_xlabel("Observed PM2.5 band (µg/m³)")
ax[1].set_ylabel("Mean residual, observed − predicted (µg/m³)")
ax[1].set_title("(b) Bias by PM2.5 level")

plt.tight_layout()
plt.savefig(FIGURES / "fig_errors.png", dpi=200)
plt.close()
