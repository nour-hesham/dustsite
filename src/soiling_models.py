"""
DustSite AI - soiling physics layer.

We do NOT invent a soiling model. We use two validated, open-source models
shipped with pvlib and treat them as baselines:

  HSU     - Coello & Boyle (2019), IEEE J. Photovolt.
            doi:10.1109/JPHOTOV.2019.2919628
            Particulate-driven. Returns a soiling RATIO (1.0 = clean).
            NOTE: due to its mathematical form the ratio has a floor of
            approximately 0.6563, i.e. a maximum modelled transmission loss
            of ~34.4%, and it is validated for accumulated mass densities
            up to 10 g/m^2. State this in the Limitations section.

  Kimber  - Kimber et al. (2006), IEEE WCPEC.
            doi:10.1109/WCPEC.2006.279690
            Rain-driven. Returns a soiling LOSS (0.0 = clean).
            Retained as a SENSITIVITY BASELINE, not as an Egypt-calibrated
            ground-truth model. In very low-rainfall locations it becomes
            highly dependent on the assumed daily rate and wash schedule.

UNITS WARNING: pvlib.soiling.hsu expects pm2_5 / pm10 in g/m^3.
Open-Meteo returns ug/m^3. The conversion is applied here, once.
"""

import numpy as np
import pandas as pd
import pvlib

from . import config as C


# ---------------------------------------------------------------- wash schedules
def fixed_wash_dates(index, every_days):
    """Wash dates for a fixed-interval policy, e.g. every 14 days."""
    start, end = index.min().normalize(), index.max().normalize()
    return list(pd.date_range(start, end, freq=f"{every_days}D")[1:])


# ---------------------------------------------------------------- HSU
def run_hsu(df, wash_dates=None, tilt=C.PANEL_TILT_DEG):
    """
    Hourly HSU soiling ratio for one site.

    pvlib's hsu only resets on rain, so manual washes are applied by running
    the model piecewise between wash dates and concatenating the segments.

    Returns a Series named 'sr_hsu' in [0.6563, 1.0]; 1.0 = perfectly clean.
    """
    rain = df["precipitation"].astype(float)
    pm25 = df["pm2_5"].astype(float) * C.UG_TO_G      # ug/m3 -> g/m3
    pm10 = df["pm10"].astype(float) * C.UG_TO_G

    # segment boundaries: start, each wash, end
    cuts = [df.index[0]]
    if wash_dates:
        for w in wash_dates:
            w = pd.Timestamp(w)
            if w.tzinfo is None and df.index.tz is not None:
                w = w.tz_localize(df.index.tz)
            if df.index[0] < w < df.index[-1]:
                cuts.append(w)
    cuts.append(df.index[-1] + pd.Timedelta(hours=1))

    parts = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        m = (df.index >= a) & (df.index < b)
        if m.sum() < 2:
            continue
        # each segment starts clean (soiling accumulator resets at a wash)
        parts.append(pvlib.soiling.hsu(
            rainfall=rain[m],
            cleaning_threshold=C.HSU_CLEANING_THRESHOLD_MM,
            surface_tilt=tilt,
            pm2_5=pm25[m],
            pm10=pm10[m],
            depo_veloc=C.HSU_DEPO_VELOC,
            rain_accum_period=pd.Timedelta(hours=C.HSU_RAIN_ACCUM_HOURS),
        ))

    sr = pd.concat(parts).reindex(df.index).ffill().fillna(1.0)
    return sr.rename("sr_hsu")


# ---------------------------------------------------------------- Kimber
def run_kimber(df, wash_dates=None, rate=None):
    """
    Hourly Kimber soiling ratio for one site (converted from loss to ratio).

    `rate` is the daily soiling loss rate. Default is the DESERT rate of
    0.0030/day documented in the pvlib docstring's reproduction of the
    Kimber et al. rate table, not the Californian pvlib default of 0.0015.
    """
    rate = C.KIMBER_SOILING_LOSS_RATE if rate is None else rate
    washes = [pd.Timestamp(w).date() for w in (wash_dates or [])]

    loss = pvlib.soiling.kimber(
        rainfall=df["precipitation"].astype(float),
        cleaning_threshold=C.KIMBER_CLEANING_THRESHOLD_MM,
        soiling_loss_rate=rate,
        grace_period=C.KIMBER_GRACE_PERIOD_DAYS,
        max_soiling=C.KIMBER_MAX_SOILING,
        manual_wash_dates=washes or None,
        rain_accum_period=24,
    )
    return (1.0 - loss).rename("sr_kimber")


# ---------------------------------------------------------------- POA irradiance
def poa_irradiance(df, site, tilt=C.PANEL_TILT_DEG, azimuth=C.PANEL_AZIMUTH_DEG):
    """
    Transpose GHI/DNI/DHI onto the tilted plane of array (W/m^2).

    Using POA rather than raw GHI is more defensible: a fixed 25-degree tilt
    changes the energy ranking slightly versus horizontal irradiance.
    """
    solpos = pvlib.solarposition.get_solarposition(
        df.index, site["lat"], site["lon"]
    )
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=tilt,
        surface_azimuth=azimuth,
        solar_zenith=solpos["apparent_zenith"],
        solar_azimuth=solpos["azimuth"],
        dni=df["direct_normal_irradiance"].astype(float),
        ghi=df["shortwave_radiation"].astype(float),
        dhi=df["diffuse_radiation"].astype(float),
    )
    return poa["poa_global"].fillna(0.0).clip(lower=0).rename("poa")


# ---------------------------------------------------------------- energy
def specific_yield(poa, soiling_ratio, pr=C.PERFORMANCE_RATIO):
    """
    Hourly specific yield in kWh per kWp installed.

    yield = POA[kWh/m2] * PR * soiling_ratio
    (IEC 61724-1 terminology: reference yield x performance ratio.)
    Assumes STC irradiance of 1000 W/m^2 and ignores temperature derate,
    which is folded into the flat PR. State this assumption in the PDF.
    """
    return (poa / 1000.0) * pr * soiling_ratio


def irradiance_weighted_sr(poa, soiling_ratio):
    """
    Soiling ratio weighted by irradiance.

    A simple mean over-counts night hours, when soiling costs nothing.
    This is the number that actually maps to lost energy.
    """
    w = poa.clip(lower=0)
    return float((soiling_ratio * w).sum() / w.sum()) if w.sum() > 0 else np.nan


# ---------------------------------------------------------------- daily rollup
def daily_summary(df, poa, sr_hsu, sr_kimber):
    """One row per day: the table the ML layer will be trained on."""
    d = pd.DataFrame({
        "poa": poa,
        "sr_hsu": sr_hsu,
        "sr_kimber": sr_kimber,
        "ghi": df["shortwave_radiation"].astype(float),
        "pm10": df["pm10"].astype(float),
        "pm2_5": df["pm2_5"].astype(float),
        "dust": df["dust"].astype(float),
        "aod": df["aerosol_optical_depth"].astype(float),
        "rain": df["precipitation"].astype(float),
        "temp": df["temperature_2m"].astype(float),
        "rh": df["relative_humidity_2m"].astype(float),
        "wind": df["wind_speed_10m"].astype(float),
        "wdir": df["wind_direction_10m"].astype(float),
    })
    g = d.groupby(d.index.date)

    out = pd.DataFrame({
        "poa_kwh_m2":  g["poa"].sum() / 1000.0,
        "ghi_kwh_m2":  g["ghi"].sum() / 1000.0,
        # irradiance-weighted soiling ratio: the energy-relevant number
        "sr_hsu":      g.apply(lambda x: irradiance_weighted_sr(x["poa"], x["sr_hsu"])),
        "sr_kimber":   g.apply(lambda x: irradiance_weighted_sr(x["poa"], x["sr_kimber"])),
        "pm10":        g["pm10"].mean(),
        "pm2_5":       g["pm2_5"].mean(),
        "dust":        g["dust"].mean(),
        "dust_max":    g["dust"].max(),
        "aod":         g["aod"].mean(),
        "rain":        g["rain"].sum(),
        "temp":        g["temp"].mean(),
        "rh":          g["rh"].mean(),
        "wind":        g["wind"].mean(),
        # wind direction is circular -> encode as sine/cosine, never as degrees
        "wdir_sin":    g.apply(lambda x: float(np.sin(np.radians(x["wdir"])).mean())),
        "wdir_cos":    g.apply(lambda x: float(np.cos(np.radians(x["wdir"])).mean())),
    })
    out.index = pd.to_datetime(out.index)
    out.index.name = "date"
    return out
