"""
Step 4 - the AI layer: forecast the next three days of dust, with uncertainty.
[v2 - corrected]

Run from the project root:
    python scripts/04_ml.py

Changes vs v1
-------------
* Trains the SAME winning model family at h1, h2 and h3, so the decision layer
  gets a genuine 3-day forecast instead of one forecast plus a rolling mean.
* Quantile models are trained per horizon; only P90 feeds the risk-averse
  policy, and P50 point metrics are reported separately.
* The tuned classifier threshold is written to disk so the decision stage can
  read it instead of silently defaulting to 0.5.
* All v1 result files are preserved. New outputs carry explicit v2 names.

NEW OUTPUTS (nothing from v1 is overwritten):
    results/model_comparison_v2.csv
    results/variant_comparison_v2.csv
    results/horizon_test_results.csv
    results/quantile_stats_by_horizon.csv
    results/event_classifier_stats_v2.csv
    results/tuned_event_threshold.json
    data/processed/test_predictions_v2.parquet
    figures/fig5b_model_comparison.png
    figures/fig6b_forecast_with_uncertainty.png
    figures/fig7b_shap_importance.png
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as C
from src import features as F
from src import train_models as T


def _attach(left, right, cols):
    """
    Merge columns from `right` into `left` on (date, site_id).

    The daily tables are stacked long: every date appears once per site, so the
    index alone is not unique and pandas .reindex() raises. We also refuse to
    silently drop right-hand values when a name collides.
    """
    cols = [c for c in cols if c in right.columns]
    clash = [c for c in cols if c in left.columns]
    if clash:
        raise ValueError(f"column collision on {clash} - rename before merging")

    r = right[cols + ["site_id"]].copy()
    r["_date"] = r.index
    l = left.copy()
    l["_date"] = l.index
    out = l.merge(r, on=["_date", "site_id"], how="left")
    out.index = out["_date"]
    out.index.name = "date"
    return out.drop(columns=["_date"])


def main():
    # ---------------- supervised table ----------------
    daily = pd.read_parquet(C.PROCESSED / "daily_all_sites.parquet")
    print(f"Loaded {len(daily):,} site-days")

    sup = F.build_supervised(daily)
    sup.to_parquet(C.PROCESSED / "supervised.parquet")
    feats = F.feature_columns(sup)
    print(f"Supervised table: {len(sup):,} rows x {len(feats)} features")

    print("\n-- leakage check --")
    F.assert_no_leakage(daily, sup)

    tr, va, te = F.time_split(sup)
    print(f"  train {tr.index.min().date()} .. {tr.index.max().date()}  ({len(tr):,})")
    print(f"  valid {va.index.min().date()} .. {va.index.max().date()}  ({len(va):,})")
    print(f"  test  {te.index.min().date()} .. {te.index.max().date()}  ({len(te):,})")

    # ---------------- model + variant selection on h1 ----------------
    print("\n-- model x target-variant comparison (validation, h1) --")
    table, fitted, splits, feats, site_map = T.run_comparison(sup)
    table.to_csv(C.RESULTS / "model_comparison_v2.csv", index=False)
    table.to_csv(C.RESULTS / "variant_comparison_v2.csv", index=False)

    show = ["model", "mae", "rmse", "r2", "dust_mae", "fit_time", "score"]
    print("\n" + "=" * 80)
    print("MODEL COMPARISON (composite: 40% dust-day MAE, 25% MAE, 20% RMSE, 15% speed)")
    print("=" * 80)
    print(table[show].to_string(index=False, float_format=lambda x: f"{x:9.3f}"))

    learned = table[~table["model"].isin(["Persistence", "Climatology"])]
    best = learned.iloc[0]["model"]
    pers = table[table.model == "Persistence"].iloc[0]
    print(f"\nBest LEARNED model: {best}")
    print(f"Best OVERALL on the composite score: {table.iloc[0]['model']}")
    if table.iloc[0]["model"] == "Persistence":
        print("  -> Persistence wins the validation composite. Report this; do not")
        print("     describe the learned model as the overall validation winner.")

    # ---------------- same family at h1, h2, h3 ----------------
    print(f"\n-- refitting {best} at h1, h2, h3 on train+valid --")
    hpreds, hmetrics = T.fit_horizon_models(splits, feats, best)
    hmetrics.to_csv(C.RESULTS / "horizon_test_results.csv", index=False)

    print("\n" + "=" * 80)
    print("HELD-OUT TEST BY HORIZON  (AI vs persistence)")
    print("=" * 80)
    print(hmetrics[["horizon", "ai_mae", "pers_mae", "mae_improvement_pct",
                    "ai_dust_mae", "pers_dust_mae", "dust_mae_improvement_pct"]]
          .to_string(index=False, float_format=lambda x: f"{x:10.2f}"))

    if (hmetrics["dust_mae_improvement_pct"] <= 0).any():
        print("\n  !! The model does NOT beat persistence on high-dust days at")
        print("     one or more horizons. Report this. Day-to-day dust is highly")
        print("     autocorrelated, which makes persistence a hard point-forecast")
        print("     baseline. The AI value in this system sits in the event")
        print("     classifier and calibrated uncertainty, not in point MAE.")

    # ---------------- quantiles per horizon ----------------
    print("\n-- quantile models per horizon (P90 feeds the risk-averse policy) --")
    qpreds, qstats = T.fit_quantiles_multi(splits, feats)
    if qstats is not None:
        qstats.to_csv(C.RESULTS / "quantile_stats_by_horizon.csv", index=False)
        print(qstats[["horizon", "raw_coverage_before_calibration",
                      "coverage_p10_p90", "conformal_pad_ugm3",
                      "p50_mae", "p50_dust_mae"]]
              .to_string(index=False, float_format=lambda x: f"{x:10.3f}"))
        print("\n  P50 metrics above are the QUANTILE model's point accuracy,")
        print("  reported separately because the operational point forecast is")
        print(f"  {best}, not the quantile median.")

    # ---------------- dust-event classifier ----------------
    print("\n-- dust-event classifier --")
    clf, cout = T.fit_event_classifier(sup, feats)
    thr = T.FALLBACK = None
    if cout is not None:
        ctest, cstats = cout
        pd.DataFrame([cstats]).to_csv(
            C.RESULTS / "event_classifier_stats_v2.csv", index=False)
        for k, v in cstats.items():
            print(f"  {k:<24} {v:.4f}")
        thr = float(cstats["threshold"])
        with open(C.RESULTS / "tuned_event_threshold.json", "w") as f:
            json.dump({"event_threshold": thr,
                       "objective": "F-beta, beta=2 (recall-weighted)",
                       "tuned_on": "validation split",
                       "roc_auc": cstats["roc_auc"],
                       "recall": cstats["recall"],
                       "precision": cstats["precision"],
                       "base_rate": cstats["base_rate"]}, f, indent=2)
        print(f"\n  -> tuned threshold {thr} written to "
              f"results/tuned_event_threshold.json")

    # ---------------- assemble the decision-layer handoff ----------------
    base = te.dropna(subset=["y_h1"]).copy()
    inv = {v: k for k, v in site_map.items()}
    if base["site_id"].dtype != object:
        base["site_id"] = base["site_id"].map(inv)

    keep = ["site_id", "site_name", "region",
            "pm10_t0", "pm2_5_t0", "dust_t0", "poa_kwh_m2_t0",
            "sr_hsu_t0", "rain_t0", "pm10_rmean7",
            "y_h1", "y_h2", "y_h3", "event_h1"]
    out = base[[c for c in keep if c in base.columns]].copy()

    for h, dfp in hpreds.items():
        d = dfp.copy()
        if d["site_id"].dtype != object:
            d["site_id"] = d["site_id"].map(inv)
        out = _attach(out, d, [f"f_h{h}"])

    if qpreds:
        for h, dfp in qpreds.items():
            d = dfp.copy()
            if d["site_id"].dtype != object:
                d["site_id"] = d["site_id"].map(inv)
            out = _attach(out, d, [f"p10_h{h}", f"p50_h{h}", f"p90_h{h}"])

    if cout is not None:
        d = ctest.copy()
        if d["site_id"].dtype != object:
            d["site_id"] = d["site_id"].map(inv)
        out = _attach(out, d, ["event_proba", "event_pred"])

    out.to_parquet(C.PROCESSED / "test_predictions_v2.parquet")
    have = [c for c in ["f_h1", "f_h2", "f_h3", "p90_h1", "p90_h2", "p90_h3",
                        "event_proba"] if c in out.columns]
    print(f"\nSaved test_predictions_v2.parquet: {len(out):,} rows")
    print(f"  decision-layer columns present: {have}")
    miss = out[have].isna().mean().round(3)
    print(f"  missing fraction per column:\n{miss.to_string()}")

    # ---------------- figures ----------------
    fig, ax = plt.subplots(figsize=(8, 4))
    keep3 = ["Persistence", "Climatology", best]
    t3 = table[table["model"].isin(keep3)].sort_values("mae")
    x = np.arange(len(t3))
    ax.bar(x - .2, t3["mae"], .4, label="overall MAE", color="#2980b9")
    ax.bar(x + .2, t3["dust_mae"], .4, label="high-dust-day MAE", color="#e67e22")
    ax.set_xticks(x); ax.set_xticklabels(t3["model"], fontsize=8)
    ax.set_ylabel("MAE of next-day PM10 (ug/m3)")
    ax.set_title("Validation: persistence vs climatology vs best learned model")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig5b_model_comparison.png", dpi=150)

    if "p10_h1" in out.columns:
        sid = out["site_id"].iloc[0]
        d = out[out["site_id"] == sid].sort_index().head(120)
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.fill_between(d.index, d["p10_h1"].clip(lower=0), d["p90_h1"],
                        alpha=.25, color="#2980b9",
                        label="calibrated prediction interval (P10-P90)")
        ax.plot(d.index, d["f_h1"], color="#2980b9", lw=1.2,
                label=f"{best.split('[')[0]} point forecast")
        ax.plot(d.index, d["y_h1"], color="k", lw=1.0, ls="--", label="actual")
        ax.set_ylim(bottom=0)
        ax.set_ylabel("next-day PM10 (ug/m3)")
        ax.set_title(f"h1 forecast with calibrated uncertainty - "
                     f"{d['site_name'].iloc[0]} (test period)")
        ax.legend(fontsize=8); ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(C.FIGURES / "fig6b_forecast_with_uncertainty.png", dpi=150)

    try:
        import shap
        base_name = best.split("[")[0]
        vname = best.split("[")[1].rstrip("]") if "[" in best else "raw"
        cfg = T.VARIANTS[vname]
        full = pd.concat([splits[0], splits[1]]).dropna(subset=["y_h1"])
        m = T.get_models()[base_name]
        m.fit(full[feats].astype(float).fillna(-999),
              T._fwd(full["y_h1"].astype(float), cfg["log"]))
        Xs = splits[2][feats].astype(float).fillna(-999).sample(
            min(800, len(splits[2])), random_state=0)
        sv = shap.TreeExplainer(m).shap_values(Xs)
        plt.figure(figsize=(8, 6))
        shap.summary_plot(sv, Xs, plot_type="bar", max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(C.FIGURES / "fig7b_shap_importance.png", dpi=150)
        plt.close()
        pd.DataFrame({"feature": Xs.columns,
                      "mean_abs_shap": np.abs(sv).mean(0)}
                     ).sort_values("mean_abs_shap", ascending=False).to_csv(
            C.RESULTS / "shap_importance_v2.csv", index=False)
        print("\nSaved fig7b_shap_importance.png")
    except Exception as e:
        print(f"\n(SHAP skipped: {e})")

    print("\nDone. Next: python scripts/05_decision.py")


if __name__ == "__main__":
    main()
