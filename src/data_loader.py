"""
DustSite AI - data acquisition.  [v2 - corrected]

Two free, no-API-key sources from Open-Meteo:
  1. Historical Weather Archive  -> irradiance, temperature, rain, wind, humidity
  2. Air Quality API (CAMS)      -> pm10, pm2_5, dust, aerosol optical depth

Both are model / reanalysis products, NOT in-situ measurements. The CAMS
global domain used here is ~45 km resolution and natively 3-hourly, available
from August 2022. This must be stated as a limitation: these are REGIONAL
SCREENING inputs, not plant-level measurements.

Changes vs v1:
  * The hourly WEATHER index is the master timeline. Air quality is reindexed
    onto it and time-interpolated. v1 used an inner join, which would have
    silently discarded 2 of every 3 weather hours if CAMS returned 3-hourly.
  * download_all() now RAISES if any site failed, instead of continuing quietly.
"""

import time
import requests
import pandas as pd

from . import config as C


# ---------------------------------------------------------------- helpers
def _get_json(url, params, max_retries=5):
    """GET with exponential backoff. Open-Meteo occasionally rate-limits."""
    delay = 2.0
    last_err = None
    for attempt in range(max_retries):
        try:
            r = requests.get(url, params=params, timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}"
            else:
                # A 400 usually means a bad variable name. Show the reason.
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        except requests.RequestException as e:
            last_err = str(e)
        print(f"    retry {attempt + 1}/{max_retries} after {delay:.0f}s ({last_err})")
        time.sleep(delay)
        delay *= 2
    raise RuntimeError(f"Failed after {max_retries} retries: {last_err}")


def _hourly_to_frame(payload):
    """Turn Open-Meteo's {'hourly': {'time': [...], 'var': [...]}} into a DataFrame."""
    hourly = payload["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time").sort_index()


def _median_interval_hours(index):
    """Median spacing of a DatetimeIndex, in hours. Should be 1.0 for us."""
    d = pd.Series(index).diff().dropna().dt.total_seconds() / 3600.0
    return float(d.median()) if len(d) else float("nan")


# ---------------------------------------------------------------- weather
def fetch_weather(site, start=C.DATE_START, end=C.DATE_END, use_cache=True):
    """Hourly weather + irradiance from the historical archive."""
    cache = C.RAW / f"weather_{site['id']}.csv"
    if use_cache and cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        print(f"  [cache] weather {site['id']}: {len(df)} rows")
        return df

    params = {
        "latitude": site["lat"],
        "longitude": site["lon"],
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(C.WEATHER_VARS),
        "timezone": "GMT",          # keep everything in UTC, convert once at the end
    }
    df = _hourly_to_frame(_get_json(C.ARCHIVE_URL, params))
    df.to_csv(cache)
    print(f"  [dl] weather {site['id']}: {len(df)} rows -> {cache.name}")
    return df


# ---------------------------------------------------------------- air quality
def fetch_air_quality(site, start=C.DATE_START, end=C.DATE_END, use_cache=True):
    """Hourly CAMS air quality: pm10, pm2_5, dust (ug/m3) and AOD (dimensionless)."""
    cache = C.RAW / f"airq_{site['id']}.csv"
    if use_cache and cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        print(f"  [cache] airq {site['id']}: {len(df)} rows")
        return df

    params = {
        "latitude": site["lat"],
        "longitude": site["lon"],
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(C.AIRQ_VARS),
        "domains": C.AIRQ_DOMAIN,   # force global CAMS so all sites are comparable
        "timezone": "GMT",
    }
    df = _hourly_to_frame(_get_json(C.AIRQUALITY_URL, params))
    df.to_csv(cache)
    print(f"  [dl] airq {site['id']}: {len(df)} rows -> {cache.name}")
    return df


# ---------------------------------------------------------------- merge
def build_site_hourly(site, use_cache=True, verbose=True):
    """
    Merge weather + air quality onto ONE hourly timeline for a site.

    The weather index is the master timeline. Air quality is reindexed onto it
    and time-interpolated, so a 3-hourly CAMS series is upsampled smoothly
    rather than throwing away weather hours.
    """
    w = fetch_weather(site, use_cache=use_cache)
    a = fetch_air_quality(site, use_cache=use_cache)

    if verbose:
        print(f"    weather interval: {_median_interval_hours(w.index):.1f} h | "
              f"airq interval: {_median_interval_hours(a.index):.1f} h")

    # --- master timeline = weather ---
    a = a.reindex(w.index)
    for col in C.AIRQ_VARS:
        if col in a.columns:
            a[col] = a[col].interpolate(method="time", limit_direction="both")

    df = w.join(a, how="left")

    # Fill only SHORT remaining gaps. Long gaps stay NaN so we notice them.
    num = df.select_dtypes(include="number").columns
    df[num] = df[num].interpolate(method="time", limit=3)

    # Convert UTC -> local time once, at the very end.
    df.index = df.index.tz_localize("UTC").tz_convert(C.TIMEZONE)

    df["site_id"] = site["id"]
    df["site_name"] = site["name"]
    df["region"] = site["region"]
    return df


def download_all(use_cache=True):
    """Download and merge every site. Raises if any site is missing."""
    frames, failed = [], {}
    for i, site in enumerate(C.SITES, 1):
        print(f"[{i}/{len(C.SITES)}] {site['name']}")
        try:
            frames.append(build_site_hourly(site, use_cache=use_cache))
        except Exception as e:
            print(f"  !! FAILED {site['id']}: {e}")
            failed[site["id"]] = str(e)
        time.sleep(1.5)   # be polite to a free API

    if not frames:
        raise RuntimeError("No sites downloaded. Check your internet connection.")

    out = pd.concat(frames)

    # --- fail loudly rather than modelling on a partial dataset ---
    missing = sorted(set(C.site_ids()) - set(out["site_id"].unique()))
    if missing:
        raise RuntimeError(
            f"Missing sites after download: {missing}\n"
            f"Errors: {failed}\n"
            "Do NOT continue to modelling until these are resolved. "
            "Re-run the script - cached sites will be skipped."
        )

    path = C.PROCESSED / "hourly_all_sites.parquet"
    try:
        out.to_parquet(path)
    except Exception as e:
        print(f"  (parquet failed: {e} - falling back to csv)")
        path = C.PROCESSED / "hourly_all_sites.csv"
        out.to_csv(path)
    print(f"\nSaved {len(out):,} rows for {out['site_id'].nunique()} sites -> {path.name}")
    return out


def load_hourly():
    """Load the merged hourly dataset written by download_all()."""
    pq = C.PROCESSED / "hourly_all_sites.parquet"
    csv = C.PROCESSED / "hourly_all_sites.csv"
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv, index_col=0, parse_dates=True)
    raise FileNotFoundError("Run scripts/01_download_data.py first.")
