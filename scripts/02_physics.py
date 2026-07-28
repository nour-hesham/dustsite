"""
Step 2 - run the soiling physics for every site and build the daily dataset.

Run from the project root:
    python scripts/02_physics.py

Outputs:
    data/processed/daily_all_sites.parquet   <- input to the ML layer
    results/physics_site_summary.csv
    figures/fig1_soiling_timeseries.png
    figures/fig2_dust_vs_ghi.png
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
from src import soiling_models as SM


def process_site(site, hourly):
    """Physics for one site under a no-cleaning baseline (rain resets only)."""
    df = hourly[hourly["site_id"] == site["id"]].sort_index()
    if df.index.tz is None:
        df.index = df.index.tz_localize(C.TIMEZONE)

    poa = SM.poa_irradiance(df, site)
    sr_hsu = SM.run_hsu(df, wash_dates=None)
    sr_kim = SM.run_kimber(df, wash_dates=None)

    daily = SM.daily_summary(df, poa, sr_hsu, sr_kim)
    daily["site_id"] = site["id"]
    daily["site_name"] = site["name"]
    daily["region"] = site["region"]
    return daily


def main():
    hourly = load_hourly()
    print(f"Loaded {len(hourly):,} hourly rows\n")

    frames = []
    for i, site in enumerate(C.SITES, 1):
        print(f"[{i}/{len(C.SITES)}] {site['name']} ...", end=" ", flush=True)
        d = process_site(site, hourly)
        frames.append(d)
        print(f"{len(d)} days | mean SR(HSU) = {d['sr_hsu'].mean():.3f}")

    daily = pd.concat(frames)
    out = C.PROCESSED / "daily_all_sites.parquet"
    daily.to_parquet(out)
    print(f"\nSaved {len(daily):,} site-days -> {out.name}")

    # ---------------- site summary + the first real finding ----------------
    s = (daily.groupby(["site_id", "site_name"])
               .agg(poa_kwh_m2=("poa_kwh_m2", "mean"),
                    sr_hsu=("sr_hsu", "mean"),
                    sr_kimber=("sr_kimber", "mean"),
                    dust=("dust", "mean"),
                    pm10=("pm10", "mean"),
                    rain_mm=("rain", "mean"))
               .reset_index())

    s["poa_annual"] = s["poa_kwh_m2"] * 365.25
    s["rain_annual"] = s["rain_mm"] * 365.25
    s["soiling_loss_pct"] = (1 - s["sr_hsu"]) * 100
    # usable yield = clean POA x soiling ratio (no cleaning baseline)
    s["usable_annual"] = s["poa_annual"] * s["sr_hsu"]

    s["poa_rank"] = s["poa_annual"].rank(ascending=False).astype(int)
    s["usable_rank"] = s["usable_annual"].rank(ascending=False).astype(int)
    s["rank_move"] = s["poa_rank"] - s["usable_rank"]

    s = s.sort_values("usable_rank")
    s.to_csv(C.RESULTS / "physics_site_summary.csv", index=False)

    print("\n" + "=" * 78)
    print("PHYSICS BASELINE - no cleaning, rain resets only")
    print("=" * 78)
    cols = ["site_name", "poa_rank", "usable_rank", "rank_move",
            "dust", "soiling_loss_pct", "poa_annual", "usable_annual"]
    print(s[cols].to_string(index=False, float_format=lambda x: f"{x:8.1f}"))

    changed = int((s["rank_move"] != 0).sum())
    print(f"\nSites changing rank: {changed} / {len(s)}"
          f"   max move: {int(s['rank_move'].abs().max())}")
    print(f"POA spread: {100*(s.poa_annual.max()/s.poa_annual.min()-1):.0f}%"
          f"   |   dust spread: {s.dust.max()/s.dust.min():.1f}x")
    print("=" * 78)

    # ---------------- figures ----------------
    # Fig 1: one year of soiling ratio, cleanest vs dustiest site
    hi = s.iloc[-1]["site_id"]      # worst usable yield = dustiest
    lo = s.iloc[0]["site_id"]
    fig, ax = plt.subplots(figsize=(11, 4))
    for sid, style in [(lo, "-"), (hi, "-")]:
        d = daily[(daily.site_id == sid) & (daily.index.year == 2024)]
        ax.plot(d.index, d["sr_hsu"], style, lw=1.2,
                label=f"{d['site_name'].iloc[0]}  (mean {d['sr_hsu'].mean():.3f})")
    ax.axhline(0.6563, color="grey", ls=":", lw=1, label="HSU model floor (0.6563)")
    ax.set_ylabel("HSU soiling ratio\n(1.0 = clean)")
    ax.set_title("Modelled soiling without cleaning, 2024")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig1_soiling_timeseries.png", dpi=150)

    # Fig 2: the core argument - dust varies far more than irradiance
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(s["dust"], s["poa_annual"], s=90, c=s["soiling_loss_pct"],
               cmap="YlOrBr", edgecolor="k", zorder=3)
    for _, r in s.iterrows():
        ax.annotate(r["site_name"].split(" (")[0], (r["dust"], r["poa_annual"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Mean surface dust (ug/m3)")
    ax.set_ylabel("Annual POA irradiance (kWh/m2)")
    ax.set_title("Irradiance varies little across Egypt; dust varies by an order of magnitude")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig2_dust_vs_ghi.png", dpi=150)

    print("\nSaved figures/fig1_soiling_timeseries.png and fig2_dust_vs_ghi.png")
    print("Next: send Claude the PHYSICS BASELINE table, then run Batch 3.")


if __name__ == "__main__":
    main()
