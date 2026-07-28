"""
Step 1 - download every site's weather + dust data and run sanity checks.  [v2]

Run from the project root (E:\\dustsite):
    python scripts/01_download_data.py

Takes roughly 10-30 minutes. Safe to re-run: everything caches to data/raw/.

Changes vs v1:
  * Annual totals are computed by annualising the HOURLY MEAN
    (mean * 8766 h), not by dividing a 3-year total by 3. This is robust to
    missing timestamps, so one incomplete month cannot corrupt a site's rank.
  * Reports rows-per-site and the median timestamp interval.
"""

import sys
from pathlib import Path

# make `src` importable when running this file directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from src import config as C
from src.data_loader import download_all


def annualise(grouped_mean):
    """Hourly mean -> annual total. Robust to missing rows."""
    return grouped_mean * C.HOURS_PER_YEAR


def sanity_checks(df):
    """Print the things that would silently ruin the analysis if wrong."""
    print("\n" + "=" * 64)
    print("SANITY CHECKS - read these before moving on")
    print("=" * 64)

    print(f"\nRows: {len(df):,}   Sites: {df['site_id'].nunique()}")
    print(f"Dates: {df.index.min()}  ->  {df.index.max()}")

    # 0. Timeline integrity. Must be 1.0 hour.
    one_site = df[df["site_id"] == df["site_id"].iloc[0]]
    interval = (pd.Series(one_site.index).diff().dropna()
                .dt.total_seconds().div(3600).median())
    print(f"Median interval: {interval:.1f} hour   (expected 1.0)")

    # 1. Rows per site. Large differences are a red flag.
    expected = (pd.Timestamp(C.DATE_END) - pd.Timestamp(C.DATE_START)).days * 24
    print(f"\n-- rows per site (expected ~{expected:,}) --")
    print(df.groupby("site_id").size().to_string())

    # 2. Missing data per column
    print("\n-- missing values (%) --")
    miss = (df.isna().mean() * 100).round(2)
    print(miss[miss > 0].to_string() if (miss > 0).any() else "  none")

    # 3. Dust and PM must be non-trivial in Egypt. If all ~0, the
    #    air-quality request silently fell back to the wrong domain.
    print("\n-- dust / PM (ug/m3), per site --")
    print(df.groupby("site_name")[["dust", "pm10", "pm2_5"]]
            .agg(["mean", "max"]).round(1).to_string())

    # 4. Rainfall. Expect near-zero in Upper Egypt. This motivates using a
    #    PM-driven model (HSU) alongside the rain-driven Kimber baseline.
    print("\n-- annual rainfall (mm/year), per site --")
    rain = annualise(df.groupby("site_name")["precipitation"].mean())
    print(rain.round(1).sort_values().to_string())

    # 5. Irradiance ranking - the BASELINE your project will challenge.
    print("\n-- annual GHI (kWh/m2/year), per site  [BASELINE RANKING] --")
    ghi = annualise(df.groupby("site_name")["shortwave_radiation"].mean()) / 1000.0
    print(ghi.round(0).sort_values(ascending=False).to_string())

    # 6. Warnings
    print("\n-- warnings --")
    warned = False
    if abs(interval - 1.0) > 0.01:
        print(f"  !! median interval is {interval:.1f} h, not 1.0 - merge is wrong")
        warned = True
    if df["dust"].max() < 1:
        print("  !! dust is near zero everywhere - check domains=cams_global")
        warned = True
    if df["shortwave_radiation"].max() < 500:
        print("  !! peak GHI looks too low - check the weather variables")
        warned = True
    if (df["pm10"].mean() < df["pm2_5"].mean()):
        print("  !! pm10 < pm2_5 on average - columns may be swapped")
        warned = True
    if not warned:
        print("  none - data looks usable")

    print("=" * 64 + "\n")
    return ghi


if __name__ == "__main__":
    print(f"Downloading {len(C.SITES)} sites, {C.DATE_START} -> {C.DATE_END}\n")
    df = download_all(use_cache=True)
    sanity_checks(df)

    # Save the baseline irradiance ranking - needed for the headline
    # "did the ranking change?" table.
    g = df.groupby(["site_id", "site_name"])["shortwave_radiation"].mean()
    ghi = (annualise(g) / 1000.0).round(1).reset_index(name="annual_ghi_kwh_m2")
    ghi["irradiance_rank"] = ghi["annual_ghi_kwh_m2"].rank(ascending=False).astype(int)
    ghi = ghi.sort_values("irradiance_rank")
    ghi.to_csv(C.RESULTS / "baseline_irradiance_ranking.csv", index=False)

    print("Saved results/baseline_irradiance_ranking.csv")
    print("\nNext: send Claude the full SANITY CHECKS block, then run Batch 2.")
