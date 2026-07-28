"""
Step 3 - simulate cleaning policies and produce the CORRECTED site ranking.

Run from the project root:
    python scripts/03_policies.py

Why this replaces the step-2 ranking
------------------------------------
The step-2 baseline had no cleaning, which pushes HSU's accumulated mass far
beyond its validated range of 10 g/m^2, saturating the model at its 0.6563
floor. Rankings must be computed under realistic cleaning policies.

Outputs:
    results/policy_comparison.csv
    results/site_ranking_by_policy.csv
    results/water_productivity.csv
    results/HEADLINE_ranking_change.csv     <- the main table for the PDF
    figures/fig3_policy_tradeoff.png
    figures/fig4_rank_change.png
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as C
from src.data_loader import load_hourly
from src import policies as P

POLICIES = [None] + C.FIXED_POLICY_DAYS      # never, 7, 14, 30
HEADLINE_POLICY = 30                         # reported as the main scenario


def main():
    hourly = load_hourly()
    rows = []

    for i, site in enumerate(C.SITES, 1):
        df = hourly[hourly["site_id"] == site["id"]].sort_index()
        if df.index.tz is None:
            df.index = df.index.tz_localize(C.TIMEZONE)
        print(f"[{i}/{len(C.SITES)}] {site['name']}", end=" ", flush=True)
        for pol in POLICIES:
            rows.append(P.simulate_policy(df, site, every_days=pol))
            print(".", end="", flush=True)
        print()

    pt = pd.DataFrame(rows)
    pt.to_csv(C.RESULTS / "policy_comparison.csv", index=False)

    # ---------------- validated-domain report ----------------
    print("\n" + "=" * 76)
    print("HSU VALIDATED-DOMAIN CHECK  (model valid to omega = 10 g/m2)")
    print("=" * 76)
    chk = (pt.groupby("policy")
             .agg(omega_min=("omega_max_g_m2", "min"),
                  omega_max=("omega_max_g_m2", "max"),
                  n_valid=("in_validated_range", "sum"))
             .reset_index())
    chk["n_sites"] = len(C.SITES)
    print(chk.to_string(index=False, float_format=lambda x: f"{x:8.2f}"))
    print("\n-> Rankings below use cleaning policies only. The never_clean case")
    print("   is reported as an illustration, NOT as a ranking basis.")

    # ---------------- ranking under each policy ----------------
    ranked = []
    for pol, g in pt[pt["policy_days"].notna()].groupby("policy_days"):
        g = g.copy()
        g["clean_rank"] = g["clean_yield_kwh_kwp"].rank(ascending=False).astype(int)
        g["usable_rank"] = g["usable_yield_kwh_kwp"].rank(ascending=False).astype(int)
        g["rank_move"] = g["clean_rank"] - g["usable_rank"]
        ranked.append(g)
    rk = pd.concat(ranked)
    rk.to_csv(C.RESULTS / "site_ranking_by_policy.csv", index=False)

    for pol in sorted(rk["policy_days"].unique()):
        g = rk[rk["policy_days"] == pol].sort_values("usable_rank")
        changed = int((g["rank_move"] != 0).sum())
        print("\n" + "=" * 76)
        print(f"RANKING under {int(pol)}-day cleaning   "
              f"| sites moved: {changed}/{len(g)} | max move: {int(g.rank_move.abs().max())}")
        print("=" * 76)
        print(g[["site_name", "clean_rank", "usable_rank", "rank_move",
                 "soiling_loss_pct", "usable_yield_kwh_kwp",
                 "water_m3_per_year", "omega_max_g_m2"]]
              .to_string(index=False, float_format=lambda x: f"{x:9.2f}"))

    # ---------------- headline table ----------------
    h = rk[rk["policy_days"] == HEADLINE_POLICY].sort_values("usable_rank")
    head = h[["site_name", "region", "clean_rank", "usable_rank", "rank_move",
              "soiling_loss_pct", "clean_yield_kwh_kwp", "usable_yield_kwh_kwp",
              "water_m3_per_year"]].copy()
    head.to_csv(C.RESULTS / "HEADLINE_ranking_change.csv", index=False)

    # ---------------- water productivity ----------------
    wp = P.marginal_water_productivity(pt)
    wp.to_csv(C.RESULTS / "water_productivity.csv", index=False)
    print("\n" + "=" * 76)
    print("MARGINAL WATER PRODUCTIVITY  (kWh recovered per extra m3 for 1 MWp)")
    print("=" * 76)
    piv = wp.pivot(index="site_name", columns="step", values="kwh_per_m3")
    print(piv.round(2).to_string())
    print("\n-> A high value means extra cleaning water buys a lot of energy there.")
    print("   A low value means water spent cleaning is poorly rewarded.")

    # ---------------- figures ----------------
    g30 = rk[rk["policy_days"] == HEADLINE_POLICY]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(g30["water_m3_per_year"], g30["usable_yield_kwh_kwp"],
               s=90, c=g30["soiling_loss_pct"], cmap="YlOrBr",
               edgecolor="k", zorder=3)
    for _, r in g30.iterrows():
        ax.annotate(r["site_name"].split(" (")[0],
                    (r["water_m3_per_year"], r["usable_yield_kwh_kwp"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Cleaning water (m3 per MWp per year)")
    ax.set_ylabel("Usable specific yield (kWh/kWp/year)")
    ax.set_title(f"Energy vs cleaning water, {HEADLINE_POLICY}-day policy")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig3_policy_tradeoff.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 5))
    d = g30.sort_values("rank_move")
    colors = ["#c0392b" if v < 0 else "#27ae60" if v > 0 else "#95a5a6"
              for v in d["rank_move"]]
    ax.barh(d["site_name"], d["rank_move"], color=colors)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("Rank change  (positive = rises once dust and cleaning are counted)")
    ax.set_title(f"Site ranking shift under a {HEADLINE_POLICY}-day cleaning policy")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig4_rank_change.png", dpi=150)

    print("\nSaved results/HEADLINE_ranking_change.csv and 2 figures.")
    print("Send Claude: the domain check, the 30-day ranking, and water productivity.")


if __name__ == "__main__":
    main()
