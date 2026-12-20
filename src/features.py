import numpy as np
import pandas as pd

from src.config import DATE_COL, TARGET

LAG_COLS = {TARGET: [1, 2, 3], "AOD": [1, 2, 3], "NO2": [1]}
ROLL_COLS = [TARGET, "AOD"]
DIFF_COLS = ["AOD", "temperature_celsius", "NO2"]


def station_features(g):
    """Features for one station. All of them use past days only (shift(1) first).
    Lags and differences stay empty when a day is missing. Rolling statistics use the days that
    really exist in the past window (no interpolation), otherwise they would be empty for most rows."""
    g = g.set_index(DATE_COL)
    # regular daily timeline: a missing day is a NaN row, so a lag never jumps over a gap
    full = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))
    out = pd.DataFrame(index=full.index)

    for c, lags in LAG_COLS.items():
        for k in lags:
            out[f"{c}_lag{k}"] = full[c].shift(k)

    for c in ROLL_COLS:
        past = full[c].shift(1)
        for w in (3, 7):
            out[f"{c}_roll{w}_mean"] = past.rolling(w, min_periods=1).mean()
            out[f"{c}_roll{w}_std"] = past.rolling(w, min_periods=2).std()
    out["AOD_roll7_max"] = full["AOD"].shift(1).rolling(7, min_periods=1).max()

    for c in DIFF_COLS:
        past = full[c].shift(1)
        out[f"{c}_diff1"] = past - past.shift(1)
    past_aod = full["AOD"].shift(1)
    out["AOD_rate3"] = (past_aod - past_aod.shift(3)) / 3

    doy = full.index.dayofyear
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # keep only the days that really exist in the data
    out = out.loc[g.index]
    out.index.name = DATE_COL
    return out


def build_features(df):
    """Adds the lag, rolling, difference and calendar features. Keeps every original column
    (including row_id) so the fold indices still point to the right rows."""
    df = df.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL]).dt.normalize()
    df = df.drop_duplicates(subset=["id", DATE_COL]).sort_values(["id", DATE_COL])
    parts = []
    for sid, g in df.groupby("id"):
        f = station_features(g)
        f["id"] = sid
        parts.append(f.reset_index())
    return df.merge(pd.concat(parts), on=["id", DATE_COL], how="left")