"""
Step 4 - the AI layer: forecast tomorrow's dust, with uncertainty.

Run from the project root:
    python scripts/04_ml.py

Outputs:
    data/processed/supervised.parquet
    data/processed/test_predictions.parquet   <- input to the optimiser
    results/model_comparison.csv              <- validation, all candidates
    results/model_test_results.csv            <- held-out test, winner only
    results/quantile_stats.csv
    results/event_classifier_stats.csv
    figures/fig5_model_comparison.png
    figures/fig6_forecast_with_uncertainty.png
    figures/fig7_shap_importance.png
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
    index alone is not unique and pandas .reindex() raises. Merging on the pair
    is the correct alignment.
    """
    r = right[[c for c in cols if c in right.columns] + ["site_id"]].copy()
    r["_date"] = r.index
    l = left.copy()
    l["_date"] = l.index
    out = l.merge(r, on=["_date", "site_id"], how="left", suffixes=("", "_dup"))
    out.index = out["_date"]
    out.index.name = "date"
    return out.drop(columns=[c for c in out.columns
                             if c == "_date" or c.endswith("_dup")])


def main():
    # ---------------- build the supervised table ----------------
    daily = pd.read_parquet(C.PROCESSED / "daily_all_sites.parquet")
    print(f"Loaded {len(daily):,} site-days")

    sup = F.build_supervised(daily)
    sup.to_parquet(C.PROCESSED / "supervised.parquet")
    print(f"Supervised table: {len(sup):,} rows x {len(F.feature_columns(sup))} features")

    print("\n-- leakage check --")
    F.assert_no_leakage(daily, sup)

    tr, va, te = F.time_split(sup)
    print(f"  train {tr.index.min().date()} .. {tr.index.max().date()}  ({len(tr):,})")
    print(f"  valid {va.index.min().date()} .. {va.index.max().date()}  ({len(va):,})")
    print(f"  test  {te.index.min().date()} .. {te.index.max().date()}  ({len(te):,})")

    # ---------------- model comparison ----------------
    print("\n-- model comparison (validation period) --")
    table, fitted, splits, feats, site_map = T.run_comparison(sup)
    table.to_csv(C.RESULTS / "model_comparison.csv", index=False)

    show = ["model", "mae", "rmse", "r2", "dust_mae", "fit_time", "score"]
    print("\n" + "=" * 76)
    print("MODEL COMPARISON  (composite score: 40% dust-day MAE, 25% MAE, "
          "20% RMSE, 15% speed)")
    print("=" * 76)
    print(table[show].to_string(index=False, float_format=lambda x: f"{x:9.3f}"))

    table.to_csv(C.RESULTS / "variant_comparison.csv", index=False)
    learned = table[~table["model"].isin(["Persistence", "Climatology"])]
    best = learned.iloc[0]["model"]
    pers_mae = float(table[table.model == "Persistence"]["mae"].iloc[0])
    best_mae = float(learned.iloc[0]["mae"])
    print(f"\nWinner: {best}   "
          f"(validation MAE {best_mae:.1f} vs persistence {pers_mae:.1f}, "
          f"{100*(1-best_mae/pers_mae):+.1f}%)")

    # ---------------- held-out test ----------------
    print("\n-- refitting winner on train+valid, evaluating on held-out test --")
    model, test_res, test_pred = T.refit_and_test(best, fitted, splits, feats)
    test_res.to_csv(C.RESULTS / "model_test_results.csv", index=False)
    print("\n" + "=" * 76)
    print("HELD-OUT TEST RESULTS  (this is the number for the PDF)")
    print("=" * 76)
    print(test_res[["model", "mae", "rmse", "r2", "dust_mae", "n"]]
          .to_string(index=False, float_format=lambda x: f"{x:9.2f}"))
    print(f"\nOverall MAE improvement vs persistence : "
          f"{test_res['mae_improvement_pct'].iloc[1]:+.1f}%")
    dust_imp = test_res["dust_mae_improvement_pct"].iloc[1]
    print(f"HIGH-DUST-DAY MAE improvement          : {dust_imp:+.1f}%   <-- headline")
    if dust_imp <= 0:
        print("\n  !! The model does NOT beat persistence on high-dust days.")
        print("     Report this honestly. Day-to-day dust is strongly")
        print("     autocorrelated, which makes persistence a hard baseline for")
        print("     point forecasts. State that the AI value in this project sits")
        print("     in the EVENT CLASSIFIER and the calibrated uncertainty, not")
        print("     in beating persistence on point MAE.")

    # ---------------- quantiles ----------------
    print("\n-- quantile regression (P10 / P50 / P90) --")
    qmodels, qout = T.fit_quantiles(splits, feats)
    if qout is not None:
        qtest, qstats = qout
        pd.DataFrame([qstats]).to_csv(C.RESULTS / "quantile_stats.csv", index=False)
        for k, v in qstats.items():
            print(f"  {k:<22} {v:.4f}")
        cov = qstats["coverage_p10_p90"]
        raw = qstats["raw_coverage_before_calibration"]
        print(f"  -> coverage BEFORE conformal calibration: {100*raw:.1f}%")
        print(f"  -> coverage AFTER  conformal calibration: {100*cov:.1f}% "
              f"(target 80%)")
        print(f"     {'Calibrated.' if 0.74 <= cov <= 0.88 else 'Still off - report honestly.'}")
        # The index is duplicated (12 sites share the same dates), so we must
        # align on (date, site_id) rather than reindex on date alone.
        test_pred = _attach(test_pred, qtest, ["p10", "p50", "p90"])

    # ---------------- dust-event classifier ----------------
    print("\n-- dust-event classifier (will tomorrow be a high-dust day?) --")
    clf, cout = T.fit_event_classifier(sup, feats)
    if cout is not None:
        ctest, cstats = cout
        pd.DataFrame([cstats]).to_csv(C.RESULTS / "event_classifier_stats.csv", index=False)
        for k, v in cstats.items():
            print(f"  {k:<22} {v:.4f}")
        test_pred = _attach(test_pred, ctest, ["event_proba", "event_pred"])

    # save predictions for the optimiser
    keep = ["site_id", "site_name", "region", "pred", "y_h1", "pm10_t0",
            "pm2_5_t0", "dust_t0", "poa_kwh_m2_t0", "sr_hsu_t0", "rain_t0",
            "pm10_rmean7", "event_h1"]
    keep += [c for c in ["p10", "p50", "p90", "event_proba"] if c in test_pred]
    inv = {v: k for k, v in site_map.items()}
    test_pred = test_pred.copy()
    test_pred["site_id"] = test_pred["site_id"].map(inv)
    test_pred[[c for c in keep if c in test_pred]].to_parquet(
        C.PROCESSED / "test_predictions.parquet")
    print(f"\nSaved test predictions ({len(test_pred):,} rows) for the optimiser")

    # ---------------- figures ----------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    t = table.sort_values("mae")
    colors = ["#95a5a6" if m in ("Persistence", "Climatology") else "#2980b9"
              for m in t["model"]]
    ax.barh(t["model"], t["mae"], color=colors, label="overall MAE")
    ax.barh(t["model"], t["dust_mae"], color="#e67e22", height=0.4,
            label="high-dust-day MAE")
    ax.set_xlabel("MAE of next-day PM10 (ug/m3)")
    ax.set_title("Model comparison on the validation period")
    ax.legend(fontsize=8); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig5_model_comparison.png", dpi=150)

    if "p10" in test_pred:
        sid = test_pred["site_id"].iloc[0]
        d = test_pred[test_pred["site_id"] == sid].sort_index().head(120)
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.fill_between(d.index, d["p10"], d["p90"], alpha=.25, color="#2980b9",
                        label="P10-P90 forecast interval")
        ax.plot(d.index, d["p50"], color="#2980b9", lw=1.2, label="P50 forecast")
        ax.plot(d.index, d["y_h1"], color="k", lw=1.0, ls="--", label="actual")
        ax.set_ylabel("next-day PM10 (ug/m3)")
        ax.set_title(f"Forecast with uncertainty - {d['site_name'].iloc[0]} (test period)")
        ax.legend(fontsize=8); ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(C.FIGURES / "fig6_forecast_with_uncertainty.png", dpi=150)

    # SHAP is optional - never let it break the run
    try:
        import shap
        Xs = splits[2][feats].astype(float).fillna(-999).sample(
            min(800, len(splits[2])), random_state=0)
        expl = shap.TreeExplainer(model)
        sv = expl.shap_values(Xs)
        plt.figure(figsize=(8, 6))
        shap.summary_plot(sv, Xs, plot_type="bar", max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(C.FIGURES / "fig7_shap_importance.png", dpi=150)
        plt.close()
        imp = pd.DataFrame({"feature": Xs.columns,
                            "mean_abs_shap": np.abs(sv).mean(0)}
                           ).sort_values("mean_abs_shap", ascending=False)
        imp.to_csv(C.RESULTS / "shap_importance.csv", index=False)
        print("\n-- top 10 features by SHAP --")
        print(imp.head(10).to_string(index=False, float_format=lambda x: f"{x:8.2f}"))
    except Exception as e:
        print(f"\n(SHAP skipped: {e})")

    print("\nDone. Next: python scripts/05_decision.py")


if __name__ == "__main__":
    main()
