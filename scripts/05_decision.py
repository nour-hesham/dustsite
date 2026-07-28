"""
Step 5 - decision layer, AI ablation ladder, and same-period site ranking.
[v2 - corrected]

Run from the project root:
    python scripts/05_decision.py

Changes vs v1
-------------
* Reads the TUNED classifier threshold from disk instead of defaulting to 0.5.
* Adds the four-rung ablation ladder that isolates the AI contribution from
  the optimiser: persistence -> AI point -> AI + event -> AI P90.
* "perfect_foresight" is renamed `oracle_3day` and now uses actual h1/h2/h3
  and the actual event label.
* Clean and usable ranks are BOTH computed on the 2025 test period, so the
  rank-change result is a like-for-like comparison.
* All v1 result files are preserved; new outputs carry explicit v2 names.

NEW OUTPUTS (nothing from v1 is overwritten):
    results/decision_ablation_comparison.csv
    results/AI_vs_NO_AI_v2.csv
    results/ai_ablation_summary.csv
    results/water_price_sensitivity_v2.csv
    results/FINAL_site_ranking_2025.csv
    figures/fig8b_ablation_ladder.png
    figures/fig9b_water_sensitivity.png
    figures/fig10_site_wash_frequency.png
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
from src import optimizer as O

WATER_PRICES = [0.0, 0.5, 2.0, 5.0]     # USD/m3: piped -> trucked desert water
HEADLINE_WATER_PRICE = 0.5


def load_event_threshold():
    """Read the threshold tuned on the validation split in stage 4."""
    p = C.RESULTS / "tuned_event_threshold.json"
    if p.exists():
        thr = float(json.load(open(p))["event_threshold"])
        print(f"Tuned event threshold loaded: {thr}  (from {p.name})")
        return thr
    print(f"!! {p.name} not found - falling back to "
          f"{O.FALLBACK_EVENT_THRESHOLD}. Re-run 04_ml.py to remove this warning.")
    return O.FALLBACK_EVENT_THRESHOLD


def main():
    src = C.PROCESSED / "test_predictions_v2.parquet"
    if not src.exists():
        raise FileNotFoundError("Run scripts/04_ml.py (v2) first to produce "
                                "test_predictions_v2.parquet")
    tp = pd.read_parquet(src).sort_index()
    thr = load_event_threshold()

    required = ["f_h1", "f_h2", "f_h3", "p90_h1", "p90_h2", "p90_h3",
                "y_h1", "y_h2", "y_h3", "event_proba", "event_h1"]
    missing = [c for c in required if c not in tp.columns]
    if missing:
        raise KeyError(f"test_predictions_v2 is missing {missing}")

    print(f"\nTest-period predictions: {len(tp):,} rows, "
          f"{tp['site_id'].nunique()} sites")
    print(f"Period: {tp.index.min().date()} .. {tp.index.max().date()}")
    print(f"Forecast horizon: {O.FORECAST_HORIZON} days (h1/h2/h3)")
    print(f"Economic horizon: {O.ECONOMIC_HORIZON} days (wash payback period)")
    fs = np.mean([O.forecast_share(g.sort_index())
                  for _, g in tp.groupby("site_id")])
    print(f"Forecast share of the decision integral: {fs:.1%}")
    print("  -> days 1-3 come from the learned model; the remainder is a")
    print("     climatological tail. Report this number - it bounds how much")
    print("     the forecast can influence the decision.\n")

    # ---------------- per-site policy comparison ----------------
    frames = []
    for sid, g in tp.groupby("site_id"):
        g = g.sort_index()
        t = O.compare_policies(g, event_thresh=thr,
                               water_price=HEADLINE_WATER_PRICE)
        t["site_id"] = sid
        t["site_name"] = g["site_name"].iloc[0]
        t["region"] = g["region"].iloc[0]
        frames.append(t)
        print(f"  {g['site_name'].iloc[0]:<22} done")

    pol = pd.concat(frames)
    pol.to_csv(C.RESULTS / "decision_ablation_comparison.csv", index=False)

    # ---------------- national summary ----------------
    summ = (pol.groupby(["policy", "policy_label"])
              .agg(energy=("energy_kwh_kwp_yr", "mean"),
                   water=("water_m3_yr", "mean"),
                   washes=("washes_per_year", "mean"),
                   loss_pct=("mean_soiling_loss_pct", "mean"),
                   net_value=("net_value_usd_yr", "mean"),
                   max_omega=("max_omega", "max"),
                   valid=("in_validated_range", "all"))
              .reset_index())
    order = {p: i for i, p in enumerate(O.ORDERED_POLICIES)}
    summ = summ.sort_values("policy", key=lambda s: s.map(order))
    summ.to_csv(C.RESULTS / "AI_vs_NO_AI_v2.csv", index=False)

    print("\n" + "=" * 96)
    print(f"POLICY COMPARISON - ablation ladder (12 sites, 1 MWp, "
          f"water ${HEADLINE_WATER_PRICE}/m3)")
    print("=" * 96)
    print(summ[["policy_label", "washes", "energy", "water", "net_value",
                "loss_pct"]].to_string(index=False,
                                       float_format=lambda x: f"{x:10.2f}"))

    # ---------------- the ablation that isolates the AI ----------------
    def get(p, col):
        r = summ[summ["policy"] == p]
        return float(r[col].iloc[0]) if len(r) else np.nan

    a, b = O.AI_ABLATION_PAIR          # persistence -> AI point
    rungs = [
        ("Optimiser + persistence", "opt_persistence"),
        ("+ AI point forecast",     "opt_ai_point"),
        ("+ event classifier",      "opt_ai_event"),
        ("Risk-averse P90",         "opt_ai_p90"),
        ("3-day oracle reference",  "oracle_3day"),
    ]
    base_nv = get("fixed_14d", "net_value")
    lad = pd.DataFrame([{
        "rung": name, "policy": p,
        "washes_per_year": get(p, "washes"),
        "energy_kwh_kwp_yr": get(p, "energy"),
        "water_m3_yr": get(p, "water"),
        "net_value_usd_yr": get(p, "net_value"),
        "net_value_vs_fixed14d_pct": 100 * (get(p, "net_value") / base_nv - 1),
    } for name, p in rungs])

    ai_gain = get(b, "net_value") - get(a, "net_value")
    lad.attrs["ai_specific_gain_usd_yr"] = ai_gain
    lad.to_csv(C.RESULTS / "ai_ablation_summary.csv", index=False)

    print("\n" + "=" * 96)
    print("AI ABLATION LADDER - each rung adds one ingredient")
    print("=" * 96)
    print(lad.to_string(index=False, float_format=lambda x: f"{x:12.2f}"))
    print(f"\nForecast share of decision integral: {fs:.1%}")
    print(f"AI-SPECIFIC contribution (learned forecast minus persistence, "
          f"same optimiser): ${ai_gain:,.0f}/MWp/yr "
          f"({100 * ai_gain / max(abs(get(a, 'net_value')), 1e-9):+.3f}%)")
    if abs(ai_gain) < 0.002 * abs(get(a, "net_value")):
        print("  -> The learned forecast adds little over persistence inside the")
        print("     optimiser. Report this honestly: the value of this system is")
        print("     the adaptive per-site policy and the event deferral, not")
        print("     point-forecast superiority.")

    # ---------------- water price sensitivity ----------------
    print("\n-- water price sensitivity (DustSite AI policy) --")
    sens = []
    for wp in WATER_PRICES:
        for sid, g in tp.groupby("site_id"):
            pol_fn = O.policy_optimizer(source="ai_point", use_event=True,
                                        event_thresh=thr, water_price=wp)
            _, s = O.simulate(g.sort_index(), pol_fn)
            s.update({"water_price": wp, "site_id": sid,
                      "site_name": g["site_name"].iloc[0]})
            sens.append(s)
    sdf = pd.DataFrame(sens)
    sdf.to_csv(C.RESULTS / "water_price_sensitivity_v2.csv", index=False)
    print(sdf.pivot_table(index="water_price",
                          values=["washes_per_year", "water_m3_yr",
                                  "energy_kwh_kwp_yr"],
                          aggfunc="mean").round(2).to_string())

    # ---------------- SAME-PERIOD ranking, 2025 only ----------------
    ai = pol[pol["policy"] == "opt_ai_event"].copy()
    ai["clean_rank"] = ai["clean_yield_kwh_kwp_yr"].rank(ascending=False).astype(int)
    ai["usable_rank"] = ai["energy_kwh_kwp_yr"].rank(ascending=False).astype(int)
    ai["rank_move"] = ai["clean_rank"] - ai["usable_rank"]
    ai = ai.sort_values("usable_rank")

    cols = ["site_name", "region", "clean_rank", "usable_rank", "rank_move",
            "clean_yield_kwh_kwp_yr", "energy_kwh_kwp_yr",
            "mean_soiling_loss_pct", "water_m3_yr", "washes_per_year"]
    ai[cols].to_csv(C.RESULTS / "FINAL_site_ranking_2025.csv", index=False)

    print("\n" + "=" * 96)
    print("FINAL SITE RANKING - clean and usable BOTH computed on 2025 test period")
    print("=" * 96)
    print(ai[cols].to_string(index=False, float_format=lambda x: f"{x:10.2f}"))
    moved = int((ai["rank_move"] != 0).sum())
    print(f"\nSites changing rank: {moved}/{len(ai)}   "
          f"max move: {int(ai['rank_move'].abs().max())}")
    print("Both ranks derive from the same 2025 simulation, so this supersedes")
    print("the v1 comparison that mixed a 2023-2025 clean rank with 2025 AI ranks.")

    # ---------------- figures ----------------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    d = lad.dropna(subset=["net_value_usd_yr"])
    ax.bar(d["rung"], d["net_value_vs_fixed14d_pct"],
           color=["#95a5a6", "#3498db", "#2980b9", "#8e44ad", "#27ae60"])
    ax.axhline(0, color="k", lw=.8)
    ax.set_ylabel("net value vs fixed 14-day calendar (%)")
    ax.set_title("AI ablation ladder: what each ingredient actually contributes")
    ax.tick_params(axis="x", labelsize=8, rotation=12)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig8b_ablation_ladder.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    m = sdf.groupby("water_price")[["washes_per_year"]].mean()
    ax.plot(m.index, m["washes_per_year"], "o-", color="#c0392b")
    ax.set_xlabel("water price (USD per m3)")
    ax.set_ylabel("washes per year chosen by the optimiser")
    ax.set_title("The optimiser responds to the price of water")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig9b_water_sensitivity.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 5))
    d = ai.sort_values("washes_per_year")
    ax.barh(d["site_name"], d["washes_per_year"], color="#2980b9")
    ax.axvline(365.25 / 14, color="#c0392b", ls="--", lw=1,
               label="fixed 14-day calendar")
    ax.set_xlabel("washes per year chosen by DustSite AI")
    ax.set_title("One national calendar cannot fit Egypt's site-level dust variation")
    ax.legend(fontsize=8); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig10_site_wash_frequency.png", dpi=150)

    print("\nSaved 3 figures and 5 new result files. v1 outputs left untouched.")


if __name__ == "__main__":
    main()
