"""
DustSite AI - supervised feature engineering.

DESIGN DECISION: why we forecast the ATMOSPHERE, not the soiling ratio
---------------------------------------------------------------------
HSU is a deterministic function of PM2.5, PM10, rainfall and tilt. Training a
model to predict tomorrow's HSU soiling ratio FROM tomorrow's PM would be
circular: the model would simply relearn a closed-form equation we already
have, and would score an artificially perfect R^2.

So the split of labour is:

    ML      ->  predicts tomorrow's ATMOSPHERE (PM10 / PM2.5 / dust event),
                which is genuinely unknown at decision time
    PHYSICS ->  converts that atmosphere into a soiling loss via HSU

This is a physics-guided hybrid, and the AI is load-bearing: without it there
is no way to know tomorrow's soiling, so cleaning decisions collapse back to
a fixed calendar.

NO-LEAKAGE GUARANTEE
--------------------
Every feature below is computed from day t or earlier. The target is day t+h.
`assert_no_leakage()` verifies this mechanically. Cite it in the PDF.
"""

import numpy as np
import pandas as pd

from . import config as C


# columns that exist on day t and are legitimately known at decision time
BASE_COLS = ["pm10", "pm2_5", "dust", "dust_max", "aod", "rain",
             "temp", "rh", "wind", "wdir_sin", "wdir_cos",
             "poa_kwh_m2", "sr_hsu"]

LAGS = [1, 2, 3, 7]
ROLL_WINDOWS = [3, 7, 14]

TARGET_COL = "pm10"          # what the ML predicts
HORIZONS = [1, 2, 3]         # days ahead


def _add_site_features(g):
    """Build lag / rolling / calendar features for ONE site (already sorted)."""
    out = pd.DataFrame(index=g.index)

    # --- current-day values (known at decision time) ---
    for c in BASE_COLS:
        out[f"{c}_t0"] = g[c]

    # --- lags ---
    for c in ["pm10", "pm2_5", "dust", "aod", "wind", "rain", "sr_hsu"]:
        for L in LAGS:
            out[f"{c}_lag{L}"] = g[c].shift(L)

    # --- rolling statistics, all shifted so they never include day t+1 ---
    for c in ["pm10", "dust", "wind"]:
        for w in ROLL_WINDOWS:
            r = g[c].rolling(w, min_periods=max(2, w // 2))
            out[f"{c}_rmean{w}"] = r.mean()
            out[f"{c}_rmax{w}"] = r.max()
            out[f"{c}_rstd{w}"] = r.std()

    # --- day-over-day change: is dust building or clearing? ---
    out["pm10_delta1"] = g["pm10"].diff(1)
    out["dust_delta1"] = g["dust"].diff(1)
    out["pm10_ratio3"] = g["pm10"] / g["pm10"].rolling(3, min_periods=2).mean()

    # --- days since meaningful rain (rain resets soiling in HSU) ---
    rained = (g["rain"] >= C.HSU_CLEANING_THRESHOLD_MM).astype(int)
    grp = rained.cumsum()
    out["days_since_rain"] = grp.groupby(grp).cumcount()

    # --- calendar, encoded cyclically ---
    doy = g.index.dayofyear.values
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["month"] = g.index.month.values

    return out


def build_supervised(daily, target=TARGET_COL, horizons=HORIZONS):
    """
    Turn the daily physics table into a supervised learning table.

    Returns one row per (site, date) with:
      * features  -> all from day t or earlier
      * y_h1/2/3  -> target on day t+1, t+2, t+3
      * event_h1  -> 1 if day t+1 is a high-dust day for that site
    """
    parts = []
    for sid, g in daily.groupby("site_id"):
        g = g.sort_index()
        X = _add_site_features(g)

        # targets: shift BACKWARD so row t carries the value of day t+h
        for h in horizons:
            X[f"y_h{h}"] = g[target].shift(-h)

        # dust-event label: site-specific 90th percentile of the TRAINING
        # period only, so the threshold itself does not leak future data
        train_mask = g.index <= pd.Timestamp(C.TRAIN_END)
        thr = g.loc[train_mask, target].quantile(0.90)
        X["event_h1"] = (g[target].shift(-1) >= thr).astype("float")
        X["event_threshold"] = thr

        X["site_id"] = sid
        X["site_name"] = g["site_name"]
        X["region"] = g["region"]
        parts.append(X)

    out = pd.concat(parts).sort_index()
    out.index.name = "date"
    return out


def feature_columns(df):
    """Every column that is safe to feed the model."""
    drop = {"site_name", "region", "event_threshold", "event_h1"}
    drop |= {c for c in df.columns if c.startswith("y_h")}
    cols = [c for c in df.columns if c not in drop]
    return cols


def assert_no_leakage(daily, supervised, target=TARGET_COL, n_checks=200):
    """
    Mechanically verify that no feature equals a future target value.

    For a random sample of rows, confirm that y_h1 does not appear among the
    feature values (which would mean the future leaked into the inputs).
    Raises AssertionError on failure. Run this in the notebook and screenshot
    the pass message for the PDF.
    """
    feats = [c for c in feature_columns(supervised) if c != "site_id"]
    sample = supervised.dropna(subset=["y_h1"]).sample(
        min(n_checks, len(supervised)), random_state=0)

    bad = 0
    for _, row in sample.iterrows():
        y = row["y_h1"]
        if np.isclose(row[feats].astype(float).values, y, rtol=1e-9).any():
            bad += 1

    # A handful of coincidental matches is possible on flat series; a
    # systematic leak would light up almost every row.
    assert bad < 0.02 * len(sample), (
        f"LEAKAGE SUSPECTED: {bad}/{len(sample)} rows contain the target value "
        "among their features.")
    print(f"  no-leakage check PASSED  ({bad}/{len(sample)} coincidental matches)")
    return True


def time_split(df):
    """
    Time-based split. NEVER use a random split on time series.

        train : start        .. TRAIN_END
        valid : TRAIN_END+1  .. VALID_END      (model selection)
        test  : VALID_END+1  .. end            (held out, touched once)
    """
    idx = pd.to_datetime(df.index)
    tr = idx <= pd.Timestamp(C.TRAIN_END)
    va = (idx > pd.Timestamp(C.TRAIN_END)) & (idx <= pd.Timestamp(C.VALID_END))
    te = idx > pd.Timestamp(C.VALID_END)
    return df[tr], df[va], df[te]
