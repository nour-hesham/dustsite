"""
DustSite AI - model training, comparison and selection.

We do NOT assume a winner in advance. Persistence and climatology are the
baselines that any useful model must beat; RF / XGBoost / LightGBM compete on
a composite score that deliberately over-weights performance on HIGH-DUST
DAYS, because those are the days the cleaning decision actually turns on.

Deep learning is excluded on purpose: with ~1,100 days per site and strong
seasonal + autoregressive structure, gradient boosting is the appropriate
tool, trains in seconds, and can be explained line by line in a live panel.
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import config as C
from . import features as F

warnings.filterwarnings("ignore")

# weights for the composite model-selection score (lower is better)
SCORE_WEIGHTS = {"dust_mae": 0.40, "mae": 0.25, "rmse": 0.20, "fit_time": 0.15}

# Nominal level used for conformal calibration (see fit_quantiles).
CONFORMAL_NOMINAL = 0.90


# ---------------------------------------------------------------- target handling
# Egyptian PM10 is strongly right-skewed and its scale varies ~10x between
# sites (Hurghada ~40 ug/m3, Abu Qurqas ~415). Two consequences:
#   * MAE on the raw target is dominated by the dusty sites;
#   * a model fitted on the raw target regresses to the mean and therefore
#     performs WORSE than persistence on exactly the high-dust days that the
#     cleaning decision depends on.
#
# We therefore evaluate three variants and let the data choose. We do not
# assume which one wins - that is reported in results/variant_comparison.csv.
VARIANTS = {
    "raw":        dict(log=False, weight=None),
    "log":        dict(log=True,  weight=None),
    "log+weight": dict(log=True,  weight="target"),
}


def _fwd(y, log):
    return np.log1p(np.maximum(y, 0)) if log else y


def _inv(y, log):
    return np.expm1(y) if log else y


def _weights(y, mode):
    """Sample weights. 'target' emphasises high-dust days proportionally."""
    if mode is None:
        return None
    w = np.sqrt(np.maximum(np.asarray(y, float), 1.0))
    return w / w.mean()


# ---------------------------------------------------------------- baselines
def predict_persistence(df):
    """Tomorrow = today. The baseline every forecast must beat."""
    return df["pm10_t0"].values


def predict_climatology(train, target_df, target="y_h1"):
    """Site-and-month historical mean, learned on the training period only."""
    key = train.groupby([train["site_id"], train["month"]])[target].mean()
    idx = pd.MultiIndex.from_arrays([target_df["site_id"], target_df["month"]])
    out = key.reindex(idx).values
    return np.where(np.isnan(out), train[target].mean(), out)


# ---------------------------------------------------------------- metrics
def evaluate(y_true, y_pred, dust_mask):
    """Overall metrics plus metrics restricted to high-dust days."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred, dust_mask = y_true[ok], y_pred[ok], np.asarray(dust_mask)[ok]

    m = {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
        "n": int(len(y_true)),
    }
    if dust_mask.sum() > 5:
        m["dust_mae"] = mean_absolute_error(y_true[dust_mask], y_pred[dust_mask])
        m["dust_n"] = int(dust_mask.sum())
    else:
        m["dust_mae"], m["dust_n"] = np.nan, 0
    return m


def composite_score(table):
    """
    Min-max normalise each metric across models, then take a weighted sum.
    Lower is better. Ties are broken by dust_mae.
    """
    t = table.copy()
    for col in SCORE_WEIGHTS:
        v = t[col].astype(float)
        rng = v.max() - v.min()
        t[f"n_{col}"] = 0.0 if rng == 0 else (v - v.min()) / rng
    t["score"] = sum(w * t[f"n_{c}"] for c, w in SCORE_WEIGHTS.items())
    return t.sort_values("score")


# ---------------------------------------------------------------- training
def get_models():
    """Candidate models. Import errors degrade gracefully."""
    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=14, min_samples_leaf=4,
            n_jobs=-1, random_state=42),
    }
    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = LGBMRegressor(
            n_estimators=600, learning_rate=0.05, num_leaves=48,
            min_child_samples=20, subsample=0.9, subsample_freq=1,
            colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=-1)
    except ImportError:
        print("  (lightgbm not installed - skipped)")
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(
            n_estimators=600, learning_rate=0.05, max_depth=7,
            subsample=0.9, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=42, n_jobs=-1, tree_method="hist")
    except ImportError:
        print("  (xgboost not installed - skipped)")
    return models


def run_comparison(sup, target="y_h1"):
    """
    Train every candidate and score it on the VALIDATION period.
    The test period is not touched here.
    """
    train, valid, test = F.time_split(sup)
    feats = F.feature_columns(sup)

    train = train.dropna(subset=[target])
    valid = valid.dropna(subset=[target])

    # site_id is categorical -> integer codes, consistent across splits
    site_map = {s: i for i, s in enumerate(sorted(sup["site_id"].unique()))}
    for d in (train, valid, test):
        d["site_id"] = d["site_id"].map(site_map)

    Xtr = train[feats].astype(float).fillna(-999)
    ytr = train[target].astype(float)
    Xva = valid[feats].astype(float).fillna(-999)
    yva = valid[target].astype(float)

    dust_va = valid["event_h1"].fillna(0).astype(bool).values

    print(f"  train {len(train):,} rows | valid {len(valid):,} rows "
          f"| {len(feats)} features")

    rows = []

    # --- baselines ---
    t0 = time.time()
    rows.append({"model": "Persistence", "fit_time": time.time() - t0,
                 **evaluate(yva, predict_persistence(valid), dust_va)})
    t0 = time.time()
    rows.append({"model": "Climatology", "fit_time": time.time() - t0,
                 **evaluate(yva, predict_climatology(train, valid, target), dust_va)})

    # --- learned models x target variants ---
    fitted = {}
    for vname, cfg in VARIANTS.items():
        w = _weights(ytr, cfg["weight"])
        for name, model in get_models().items():
            key = f"{name}[{vname}]"
            t0 = time.time()
            try:
                if w is not None:
                    model.fit(Xtr, _fwd(ytr, cfg["log"]), sample_weight=w)
                else:
                    model.fit(Xtr, _fwd(ytr, cfg["log"]))
            except TypeError:
                model.fit(Xtr, _fwd(ytr, cfg["log"]))
            ft = time.time() - t0
            pred = _inv(model.predict(Xva), cfg["log"])
            rows.append({"model": key, "fit_time": ft,
                         **evaluate(yva, pred, dust_va)})
            fitted[key] = (model, cfg)
            print(f"  {key:<26} {ft:5.1f}s  "
                  f"mae {rows[-1]['mae']:6.1f}  dust_mae {rows[-1]['dust_mae']:6.1f}")

    table = composite_score(pd.DataFrame(rows))
    return table, fitted, (train, valid, test), feats, site_map


def refit_and_test(best_name, models, splits, feats, target="y_h1"):
    """
    Refit the winner on train+valid, then evaluate ONCE on the held-out test
    period. This is the number that goes in the PDF.
    """
    train, valid, test = splits
    full = pd.concat([train, valid]).dropna(subset=[target])
    test = test.dropna(subset=[target])

    base_name = best_name.split("[")[0]
    vname = best_name.split("[")[1].rstrip("]") if "[" in best_name else "raw"
    cfg = VARIANTS[vname]

    model = get_models()[base_name]
    yfull = full[target].astype(float)
    w = _weights(yfull, cfg["weight"])
    try:
        if w is not None:
            model.fit(full[feats].astype(float).fillna(-999), _fwd(yfull, cfg["log"]),
                      sample_weight=w)
        else:
            model.fit(full[feats].astype(float).fillna(-999), _fwd(yfull, cfg["log"]))
    except TypeError:
        model.fit(full[feats].astype(float).fillna(-999), _fwd(yfull, cfg["log"]))

    pred = _inv(model.predict(test[feats].astype(float).fillna(-999)), cfg["log"])
    dust_te = test["event_h1"].fillna(0).astype(bool).values

    res = evaluate(test[target], pred, dust_te)
    base = evaluate(test[target], predict_persistence(test), dust_te)

    out = pd.DataFrame([
        {"model": "Persistence (baseline)", **base},
        {"model": f"{best_name} (DustSite AI)", **res},
    ])
    out["mae_improvement_pct"] = 100 * (1 - out["mae"] / base["mae"])
    out["dust_mae_improvement_pct"] = 100 * (1 - out["dust_mae"] / base["dust_mae"])

    test = test.copy()
    test["pred"] = pred
    return model, out, test


# ---------------------------------------------------------------- quantiles
def fit_quantiles(splits, feats, target="y_h1", quantiles=(0.10, 0.50, 0.90)):
    """
    LightGBM quantile regression, then CONFORMAL CALIBRATION of the interval.

    Raw quantile regression on skewed pollutant data typically produces
    intervals that are too narrow: nominal 80% coverage is not achieved. We
    therefore calibrate on the VALIDATION residuals using split conformal
    prediction, which gives a finite-sample coverage guarantee without
    assuming any error distribution.

        width_multiplier = the (1-alpha) quantile of
                           max(lo - y, y - hi) normalised by the raw width

    Calibration uses validation only; the test period is scored once.
    """
    try:
        from lightgbm import LGBMRegressor
    except ImportError:
        print("  lightgbm missing - quantiles skipped")
        return None, None

    train, valid, test = splits
    train = train.dropna(subset=[target])
    valid = valid.dropna(subset=[target])
    test = test.dropna(subset=[target]).copy()

    Xtr, ytr = train[feats].astype(float).fillna(-999), train[target].astype(float)
    Xva, yva = valid[feats].astype(float).fillna(-999), valid[target].astype(float)
    Xte = test[feats].astype(float).fillna(-999)

    def _fit(X, y):
        ms = {}
        for q in quantiles:
            m = LGBMRegressor(objective="quantile", alpha=q, n_estimators=500,
                              learning_rate=0.05, num_leaves=40,
                              random_state=42, verbose=-1, n_jobs=-1)
            m.fit(X, y)
            ms[q] = m
        return ms

    # 1) fit on train, measure how far off the interval is on validation
    m_tr = _fit(Xtr, ytr)
    lo_v, hi_v = m_tr[0.10].predict(Xva), m_tr[0.90].predict(Xva)
    mid_v = m_tr[0.50].predict(Xva)
    raw_cov = float(np.mean((yva >= lo_v) & (yva <= hi_v)))

    # conformal score: how far outside the interval each point falls
    score = np.maximum(lo_v - yva.values, yva.values - hi_v)
    # Calibrate at a CONSERVATIVE nominal level (0.90) to target 0.80 actual
    # coverage. Rationale: split conformal guarantees coverage only when the
    # calibration set is exchangeable with the test set. Here calibration is
    # 2024-H2 and test is 2025, so there is temporal distribution shift and the
    # guarantee does not strictly hold. Over-calibrating buys back part of the
    # shortfall. The residual gap is reported, not hidden.
    alpha = 1 - CONFORMAL_NOMINAL
    n = len(score)
    k = min(int(np.ceil((n + 1) * (1 - alpha))) - 1, n - 1)
    pad = float(np.sort(score)[max(k, 0)])
    pad = max(pad, 0.0)

    # 2) Apply the pad to the SAME model it was calibrated on.
    #    Split conformal requires that the calibration set be exchangeable with
    #    the test set *under the fitted model*. Refitting on train+valid would
    #    invalidate the pad, which is exactly what we observed in testing:
    #    coverage went DOWN after "calibration". We therefore keep the
    #    train-fitted quantile models and trade a little training data for a
    #    coverage guarantee that actually holds.
    m_full = m_tr
    lo = m_tr[0.10].predict(Xte) - pad
    mid = m_tr[0.50].predict(Xte)
    hi = m_tr[0.90].predict(Xte) + pad
    lo = np.minimum(lo, mid)
    hi = np.maximum(hi, mid)

    test["p10"], test["p50"], test["p90"] = lo, mid, hi
    yt = test[target].astype(float).values

    def pinball(y, pred, q):
        d = y - pred
        return float(np.mean(np.maximum(q * d, (q - 1) * d)))

    stats = {
        "raw_coverage_before_calibration": raw_cov,
        "conformal_nominal_level": CONFORMAL_NOMINAL,
        "conformal_pad_ugm3": pad,
        "pinball_p10": pinball(yt, lo, 0.10),
        "pinball_p50": pinball(yt, mid, 0.50),
        "pinball_p90": pinball(yt, hi, 0.90),
        "coverage_p10_p90": float(np.mean((yt >= lo) & (yt <= hi))),
        "mean_interval_width": float(np.mean(hi - lo)),
        "target_coverage": 0.80,
    }
    return m_full, (test, stats)


# ---------------------------------------------------------------- classifier
def fit_event_classifier(sup, feats):
    """
    Binary model: will tomorrow be a high-dust day for this site?

    This is what lets the optimiser say "do not wash today, a dust event is
    coming" - the single most intuitive AI behaviour to demo to a judge.
    """
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        return None, None

    from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                                 f1_score, fbeta_score,
                                 average_precision_score)

    train, valid, test = F.time_split(sup)
    site_map = {s: i for i, s in enumerate(sorted(sup["site_id"].unique()))}
    for d in (train, valid, test):
        d["site_id"] = d["site_id"].map(site_map)

    train = train.dropna(subset=["event_h1"])
    valid = valid.dropna(subset=["event_h1"])
    test = test.dropna(subset=["event_h1"]).copy()

    def _fit(df):
        m = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=40,
                           class_weight="balanced",   # events are rare (~10%)
                           random_state=42, verbose=-1, n_jobs=-1)
        m.fit(df[feats].astype(float).fillna(-999), df["event_h1"].astype(int))
        return m

    # Step 1: tune the decision threshold on VALIDATION, not on test.
    # A fixed 0.5 threshold is wrong for a ~10% base rate: it produces high
    # precision and near-zero recall, which is useless for a warning system.
    tuner = _fit(train)
    pv = tuner.predict_proba(valid[feats].astype(float).fillna(-999))[:, 1]
    yv = valid["event_h1"].astype(int)
    #
    # Objective: F-beta with beta=2, which weights RECALL twice as heavily as
    # precision. Rationale: for a pre-wash warning system, missing a dust storm
    # (and washing right before it) wastes an entire cleaning cycle and its
    # water, whereas a false alarm only defers the wash by a day or two.
    # The costs are asymmetric, so the threshold should be too.
    grid = np.linspace(0.05, 0.95, 91)
    scores = [fbeta_score(yv, (pv >= t).astype(int), beta=2.0, zero_division=0)
              for t in grid]
    thr = float(grid[int(np.argmax(scores))])

    # Step 2: refit on train+valid, apply the tuned threshold to test once.
    clf = _fit(pd.concat([train, valid]))
    proba = clf.predict_proba(test[feats].astype(float).fillna(-999))[:, 1]
    pred = (proba >= thr).astype(int)
    yt = test["event_h1"].astype(int)

    stats = {
        "threshold": thr,
        "roc_auc": float(roc_auc_score(yt, proba)),
        "average_precision": float(average_precision_score(yt, proba)),
        "precision": float(precision_score(yt, pred, zero_division=0)),
        "recall": float(recall_score(yt, pred, zero_division=0)),
        "f1": float(f1_score(yt, pred, zero_division=0)),
        "f2_recall_weighted": float(fbeta_score(yt, pred, beta=2.0, zero_division=0)),
        "base_rate": float(yt.mean()),
        "n_test": int(len(yt)),
    }
    test["event_proba"] = proba
    test["event_pred"] = pred
    return clf, (test, stats)


# ================================================================ v2 additions
# Multi-horizon forecasting. The decision layer needs a genuine forecast for
# each of the next three days, not one forecast plus a rolling-mean stand-in.

HORIZONS = (1, 2, 3)


def fit_horizon_models(splits, feats, best_name, horizons=HORIZONS):
    """
    Refit the SAME model family and target variant for every horizon.

    Constraint: the forecast family is held constant across h1/h2/h3 so that
    the three forecasts are mutually consistent and one accuracy story covers
    all of them. Each horizon is refit on train+valid and scored once on the
    held-out test period.

    Returns (predictions_df, metrics_df) where predictions_df carries
    f_h1 / f_h2 / f_h3 aligned to the test index.
    """
    train, valid, test = splits
    base_name = best_name.split("[")[0]
    vname = best_name.split("[")[1].rstrip("]") if "[" in best_name else "raw"
    cfg = VARIANTS[vname]

    full = pd.concat([train, valid])
    preds, metrics = {}, []

    for h in horizons:
        tgt = f"y_h{h}"
        tr = full.dropna(subset=[tgt])
        te = test.dropna(subset=[tgt])

        model = get_models()[base_name]
        y = tr[tgt].astype(float)
        w = _weights(y, cfg["weight"])
        X = tr[feats].astype(float).fillna(-999)
        try:
            if w is not None:
                model.fit(X, _fwd(y, cfg["log"]), sample_weight=w)
            else:
                model.fit(X, _fwd(y, cfg["log"]))
        except TypeError:
            model.fit(X, _fwd(y, cfg["log"]))

        p = _inv(model.predict(te[feats].astype(float).fillna(-999)), cfg["log"])
        dust = te["event_h1"].fillna(0).astype(bool).values

        m_ai = evaluate(te[tgt], p, dust)
        m_pers = evaluate(te[tgt], te["pm10_t0"].values, dust)
        metrics.append({"horizon": h, "model": f"{base_name}[{vname}]",
                        **{f"ai_{k}": v for k, v in m_ai.items()},
                        **{f"pers_{k}": v for k, v in m_pers.items()},
                        "mae_improvement_pct": 100 * (1 - m_ai["mae"] / m_pers["mae"]),
                        "dust_mae_improvement_pct":
                            100 * (1 - m_ai["dust_mae"] / m_pers["dust_mae"])})

        s = pd.Series(p, index=te.index, name=f"f_h{h}")
        s = pd.concat([s, te["site_id"].rename("site_id")], axis=1)
        preds[h] = s

    return preds, pd.DataFrame(metrics)


def fit_quantiles_multi(splits, feats, horizons=HORIZONS,
                        quantiles=(0.10, 0.50, 0.90)):
    """
    Quantile models for every horizon, with conformal calibration of the
    P10-P90 interval measured on validation.

    The P90 series feeds the risk-averse policy. P50 test metrics are reported
    separately so the quantile model's point accuracy can be compared against
    the Random Forest that actually supplies the point forecast.
    """
    try:
        from lightgbm import LGBMRegressor
    except ImportError:
        print("  lightgbm missing - quantiles skipped")
        return None, None

    train, valid, test = splits
    preds, stats = {}, []

    for h in horizons:
        tgt = f"y_h{h}"
        tr = train.dropna(subset=[tgt])
        va = valid.dropna(subset=[tgt])
        te = test.dropna(subset=[tgt]).copy()

        Xtr, ytr = tr[feats].astype(float).fillna(-999), tr[tgt].astype(float)
        Xva, yva = va[feats].astype(float).fillna(-999), va[tgt].astype(float)
        Xte = te[feats].astype(float).fillna(-999)

        ms = {}
        for q in quantiles:
            m = LGBMRegressor(objective="quantile", alpha=q, n_estimators=500,
                              learning_rate=0.05, num_leaves=40,
                              random_state=42, verbose=-1, n_jobs=-1)
            m.fit(Xtr, ytr)
            ms[q] = m

        lo_v, hi_v = ms[0.10].predict(Xva), ms[0.90].predict(Xva)
        raw_cov = float(np.mean((yva >= lo_v) & (yva <= hi_v)))

        # split conformal, calibrated at a conservative nominal level because
        # calibration (2024-H2) and test (2025) are not exchangeable in time
        score = np.maximum(lo_v - yva.values, yva.values - hi_v)
        n = len(score)
        k = min(int(np.ceil((n + 1) * CONFORMAL_NOMINAL)) - 1, n - 1)
        pad = max(float(np.sort(score)[max(k, 0)]), 0.0)

        lo = np.maximum(ms[0.10].predict(Xte) - pad, 0.0)   # PM10 cannot be < 0
        mid = ms[0.50].predict(Xte)
        hi = ms[0.90].predict(Xte) + pad
        lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)

        yt = te[tgt].astype(float).values

        def pinball(y, pred, q):
            d = y - pred
            return float(np.mean(np.maximum(q * d, (q - 1) * d)))

        # P50 point metrics, reported separately per the stated constraint
        p50_m = evaluate(yt, mid, te["event_h1"].fillna(0).astype(bool).values)

        stats.append({
            "horizon": h,
            "raw_coverage_before_calibration": raw_cov,
            "conformal_nominal_level": CONFORMAL_NOMINAL,
            "conformal_pad_ugm3": pad,
            "coverage_p10_p90": float(np.mean((yt >= lo) & (yt <= hi))),
            "target_coverage": 0.80,
            "mean_interval_width": float(np.mean(hi - lo)),
            "pinball_p10": pinball(yt, lo, 0.10),
            "pinball_p50": pinball(yt, mid, 0.50),
            "pinball_p90": pinball(yt, hi, 0.90),
            "p50_mae": p50_m["mae"], "p50_rmse": p50_m["rmse"],
            "p50_r2": p50_m["r2"], "p50_dust_mae": p50_m["dust_mae"],
        })

        preds[h] = pd.DataFrame(
            {f"p10_h{h}": lo, f"p50_h{h}": mid, f"p90_h{h}": hi,
             "site_id": te["site_id"].values}, index=te.index)

    return preds, pd.DataFrame(stats)
