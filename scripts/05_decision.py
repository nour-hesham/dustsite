"""
Step 5 - the decision layer and the final AI-vs-no-AI comparison.

Run from the project root:
    python scripts/05_decision.py

Outputs:
    results/decision_policy_comparison.csv
    results/AI_vs_NO_AI.csv                 <- the table judges will look at
    results/water_price_sensitivity.csv
    results/FINAL_site_ranking.csv
    figures/fig8_ai_vs_fixed.png
    figures/fig9_water_sensitivity.png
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
from src import optimizer as O

WATER_PRICES = [0.0, 0.5, 2.0, 5.0]     # USD per m3: piped -> trucked desert water
HEADLINE_WATER_PRICE = 0.5


def main():
    tp = pd.read_parquet(C.PROCESSED / "test_predictions.parquet")
    tp = tp.sort_index()
    print(f"Test-period predictions: {len(tp):,} rows, "
          f"{tp['site_id'].nunique()} sites")
    print(f"Period: {tp.index.min().date()} .. {tp.index.max().date()}\n")

    # ---------------- per-site policy comparison ----------------
    all_rows = []
    for sid, g in tp.groupby("site_id"):
        g = g.sort_index()
        t = O.compare_policies(g, water_price=HEADLINE_WATER_PRICE)
        t["site_id"] = sid
        t["site_name"] = g["site_name"].iloc[0]
        t["region"] = g["region"].iloc[0]
        all_rows.append(t)
        print(f"  {g['site_name'].iloc[0]:<22} done")

    pol = pd.concat(all_rows)
    pol.to_csv(C.RESULTS / "decision_policy_comparison.csv", index=False)

    # ---------------- national summary by policy ----------------
    summ = (pol.groupby("policy")
              .agg(energy=("energy_kwh_kwp_yr", "mean"),
                   water=("water_m3_yr", "mean"),
                   washes=("washes_per_year", "mean"),
                   loss_pct=("mean_soiling_loss_pct", "mean"),
                   net_value=("net_value_usd_yr", "mean"),
                   max_omega=("max_omega", "max"),
                   valid=("in_validated_range", "all"))
              .reset_index()
              .sort_values("net_value", ascending=False))

    print("\n" + "=" * 84)
    print("POLICY COMPARISON  (mean across 12 sites, 1 MWp reference plant)")
    print("=" * 84)
    print(summ.to_string(index=False, float_format=lambda x: f"{x:10.2f}"))

    # ---------------- the AI vs no-AI table ----------------
    def row(name, label):
        r = pol[pol["policy"] == name]
        if r.empty:
            return None
        return {"approach": label,
                "energy_kwh_kwp_yr": r["energy_kwh_kwp_yr"].mean(),
                "water_m3_yr": r["water_m3_yr"].mean(),
                "washes_per_year": r["washes_per_year"].mean(),
                "soiling_loss_pct": r["mean_soiling_loss_pct"].mean(),
                "net_value_usd_yr": r["net_value_usd_yr"].mean()}

    ai_tbl = pd.DataFrame([r for r in [
        row("fixed_14d", "No AI - fixed 14-day calendar"),
        row("fixed_30d", "No AI - fixed 30-day calendar"),
        row("threshold_0.95", "No AI - fixed soiling threshold"),
        row("DustSite_AI", "DustSite AI - forecast-driven"),
        row("perfect_foresight", "Upper bound - perfect foresight"),
    ] if r])

    base = ai_tbl[ai_tbl["approach"].str.contains("14-day")].iloc[0]
    ai_tbl["energy_vs_14d_pct"] = 100 * (ai_tbl["energy_kwh_kwp_yr"] / base["energy_kwh_kwp_yr"] - 1)
    ai_tbl["water_vs_14d_pct"] = 100 * (ai_tbl["water_m3_yr"] / base["water_m3_yr"] - 1)
    ai_tbl["net_value_vs_14d_pct"] = 100 * (ai_tbl["net_value_usd_yr"] / base["net_value_usd_yr"] - 1)
    ai_tbl.to_csv(C.RESULTS / "AI_vs_NO_AI.csv", index=False)

    print("\n" + "=" * 84)
    print("AI vs NO-AI   (water priced at $%.2f/m3)" % HEADLINE_WATER_PRICE)
    print("=" * 84)
    print(ai_tbl.to_string(index=False, float_format=lambda x: f"{x:10.2f}"))

    ai = ai_tbl[ai_tbl["approach"].str.startswith("DustSite")]
    if not ai.empty:
        a = ai.iloc[0]
        print(f"\nHEADLINE: vs a fixed 14-day calendar, DustSite AI delivers "
              f"{a['energy_vs_14d_pct']:+.2f}% energy using "
              f"{a['water_vs_14d_pct']:+.1f}% cleaning water, "
              f"and {a['net_value_vs_14d_pct']:+.2f}% NET VALUE "
              f"({a['washes_per_year']:.1f} washes/year vs {base['washes_per_year']:.1f}).")

    # ---------------- water price sensitivity ----------------
    print("\n-- water price sensitivity --")
    sens = []
    for wp in WATER_PRICES:
        for sid, g in tp.groupby("site_id"):
            _, s = O.simulate(g.sort_index(), O.policy_ai(water_price=wp))
            s.update({"water_price": wp, "site_id": sid,
                      "site_name": g["site_name"].iloc[0]})
            sens.append(s)
    sdf = pd.DataFrame(sens)
    sdf.to_csv(C.RESULTS / "water_price_sensitivity.csv", index=False)
    piv = sdf.pivot_table(index="water_price",
                          values=["washes_per_year", "water_m3_yr", "energy_kwh_kwp_yr"],
                          aggfunc="mean")
    print(piv.round(2).to_string())
    print("-> As water becomes expensive the optimiser washes less often.")
    print("   This is the water-scarcity lever, expressed as an O&M cost.")

    # ---------------- final ranking under the AI policy ----------------
    ai_sites = pol[pol["policy"] == "DustSite_AI"].copy()
    clean_ref = pol[pol["policy"] == "perfect_foresight"][["site_id"]].copy()
    ai_sites["usable_rank"] = ai_sites["energy_kwh_kwp_yr"].rank(ascending=False).astype(int)

    # clean-yield rank comes from the physics stage
    phys = pd.read_csv(C.RESULTS / "site_ranking_by_policy.csv")
    phys = phys[phys["policy_days"] == 30][["site_id", "clean_rank"]]
    final = ai_sites.merge(phys, on="site_id", how="left")
    final["rank_move"] = final["clean_rank"] - final["usable_rank"]
    final = final.sort_values("usable_rank")
    final[["site_name", "region", "clean_rank", "usable_rank", "rank_move",
           "energy_kwh_kwp_yr", "water_m3_yr", "washes_per_year",
           "mean_soiling_loss_pct"]].to_csv(
        C.RESULTS / "FINAL_site_ranking.csv", index=False)

    print("\n" + "=" * 84)
    print("FINAL SITE RANKING under the AI cleaning policy")
    print("=" * 84)
    print(final[["site_name", "region", "clean_rank", "usable_rank", "rank_move",
                 "energy_kwh_kwp_yr", "water_m3_yr"]]
          .to_string(index=False, float_format=lambda x: f"{x:10.2f}"))
    moved = int((final["rank_move"] != 0).sum())
    print(f"\nSites changing rank: {moved}/{len(final)}   "
          f"max move: {int(final['rank_move'].abs().max())}")

    # ---------------- figures ----------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    d = ai_tbl.dropna(subset=["energy_kwh_kwp_yr"])
    x = np.arange(len(d))
    ax.bar(x - .2, d["energy_kwh_kwp_yr"], .4, label="energy (kWh/kWp/yr)",
           color="#2980b9")
    ax2 = ax.twinx()
    ax2.bar(x + .2, d["water_m3_yr"], .4, label="water (m3/yr)", color="#16a085")
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace(" - ", "\n") for a in d["approach"]],
                       fontsize=7, rotation=15)
    ax.set_ylabel("energy (kWh/kWp/yr)"); ax2.set_ylabel("water (m3/yr)")
    ax.set_title("Energy and cleaning water by policy (mean of 12 sites)")
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig8_ai_vs_fixed.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    m = sdf.groupby("water_price")[["washes_per_year", "water_m3_yr"]].mean()
    ax.plot(m.index, m["washes_per_year"], "o-", color="#c0392b")
    ax.set_xlabel("water price (USD per m3)")
    ax.set_ylabel("washes per year chosen by the optimiser")
    ax.set_title("The optimiser responds to the price of water")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig9_water_sensitivity.png", dpi=150)

    print("\nSaved results/AI_vs_NO_AI.csv, FINAL_site_ranking.csv and 2 figures.")
    print("The analysis is complete. Now write the PDF.")


if __name__ == "__main__":
    main()
