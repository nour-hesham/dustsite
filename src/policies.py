"""
DustSite AI - cleaning policy simulation and water accounting.

Why this module exists
----------------------
Running HSU with no cleaning over three Egyptian years drives the accumulated
mass density (omega) to 15-147 g/m^2, while the pvlib docstring states the
model is validated up to 10 g/m^2 and that the soiling ratio saturates at a
floor of ~0.6563. In that regime the model is pinned to its floor and the
ranking it produces is not defensible.

Therefore: all site rankings are computed under REALISTIC CLEANING POLICIES,
which keep omega inside the validated domain. The no-cleaning case is retained
only as an illustration of why cleaning is mandatory, and is reported with an
explicit out-of-domain warning.
"""

import numpy as np
import pandas as pd

from . import config as C
from . import soiling_models as SM


# ---------------------------------------------------------------- omega guard
def accumulated_mass_per_day(pm10_ugm3, pm25_ugm3, tilt_deg=C.PANEL_TILT_DEG):
    """
    HSU accumulated particulate mass density, g/m^2 per day.

        m = (v10 * C10 + v2.5 * C2.5) * dt * cos(tilt)

    Used only to CHECK whether a policy keeps us inside HSU's validated range.
    """
    v = C.HSU_DEPO_VELOC
    per_sec = (v["10"] * pm10_ugm3 * C.UG_TO_G) + (v["2_5"] * pm25_ugm3 * C.UG_TO_G)
    return per_sec * 86400.0 * np.cos(np.radians(tilt_deg))


HSU_VALIDATED_OMEGA = 10.0   # g/m^2, per pvlib / Coello & Boyle (2019)


# ---------------------------------------------------------------- water
def panels_per_mwp():
    """Number of modules in a 1 MWp reference plant."""
    return C.SYSTEM_KWP * 1000.0 / C.PANEL_WP


def water_m3_per_wash(litres_per_panel=C.WATER_L_PER_PANEL_BASE):
    """Cleaning water for one full wash of the 1 MWp reference plant, in m^3."""
    return panels_per_mwp() * litres_per_panel / 1000.0


def annual_water_m3(n_washes_per_year, litres_per_panel=C.WATER_L_PER_PANEL_BASE):
    return n_washes_per_year * water_m3_per_wash(litres_per_panel)


# ---------------------------------------------------------------- policies
def simulate_policy(df, site, every_days=None, tilt=C.PANEL_TILT_DEG):
    """
    Simulate one cleaning policy for one site.

    every_days=None means "never clean" (reference case only).

    Returns a dict of annualised results for the 1 MWp reference plant.
    """
    poa = SM.poa_irradiance(df, site, tilt=tilt)
    washes = SM.fixed_wash_dates(df.index, every_days) if every_days else None
    sr = SM.run_hsu(df, wash_dates=washes, tilt=tilt)

    years = (df.index[-1] - df.index[0]).total_seconds() / (365.25 * 24 * 3600)

    # energy, in kWh per kWp per year
    clean_yield = SM.specific_yield(poa, 1.0).sum() / years
    real_yield = SM.specific_yield(poa, sr).sum() / years
    sr_weighted = SM.irradiance_weighted_sr(poa, sr)

    # water
    n_washes = (365.25 / every_days) if every_days else 0.0
    water_base = annual_water_m3(n_washes, C.WATER_L_PER_PANEL_BASE)
    water_low = annual_water_m3(n_washes, C.WATER_L_PER_PANEL_LOW)
    water_high = annual_water_m3(n_washes, C.WATER_L_PER_PANEL_HIGH)

    # validated-domain check
    omega_day = accumulated_mass_per_day(df["pm10"].mean(), df["pm2_5"].mean(), tilt)
    omega_max = omega_day * (every_days if every_days else
                             (df.index[-1] - df.index[0]).days)

    return {
        "site_id": site["id"],
        "site_name": site["name"],
        "region": site["region"],
        "policy": f"clean_{every_days}d" if every_days else "never_clean",
        "policy_days": every_days if every_days else np.nan,
        "clean_yield_kwh_kwp": clean_yield,
        "usable_yield_kwh_kwp": real_yield,
        "soiling_ratio": sr_weighted,
        "soiling_loss_pct": 100.0 * (1 - sr_weighted),
        "washes_per_year": n_washes,
        "water_m3_per_year": water_base,
        "water_m3_low": water_low,
        "water_m3_high": water_high,
        "omega_max_g_m2": omega_max,
        "in_validated_range": bool(omega_max <= HSU_VALIDATED_OMEGA),
    }


def marginal_water_productivity(policy_table):
    """
    Marginal energy recovered per cubic metre of extra cleaning water,
    computed between ADJACENT policies (e.g. 30d -> 14d).

    This is the decision-relevant number: it answers "if I clean more often,
    what do I get per extra m^3 of water?" - unlike an absolute ratio measured
    against a never-clean reference that sits outside the model's valid range.

    Units: kWh recovered per m^3 of additional water for the 1 MWp
    reference plant. The source yields are in kWh/kWp, so they are multiplied
    by SYSTEM_KWP before division by water volume.
    """
    rows = []
    for sid, g in policy_table[policy_table["policy_days"].notna()].groupby("site_id"):
        g = g.sort_values("policy_days", ascending=False)   # 30d -> 14d -> 7d
        prev = None
        for _, r in g.iterrows():
            if prev is not None:
                d_energy_per_kwp = (
                    r["usable_yield_kwh_kwp"]
                    - prev["usable_yield_kwh_kwp"]
                )
                # Convert specific-yield gain (kWh/kWp) to total recovered
                # energy for the configured 1 MWp reference system.
                d_energy_mwp = d_energy_per_kwp * C.SYSTEM_KWP
                d_water = (
                    r["water_m3_per_year"]
                    - prev["water_m3_per_year"]
                )
                rows.append({
                    "site_id": sid,
                    "site_name": r["site_name"],
                    "step": f"{int(prev['policy_days'])}d -> {int(r['policy_days'])}d",
                    "extra_water_m3": d_water,
                    "extra_kwh_per_kwp": d_energy_per_kwp,
                    "extra_kwh_per_mwp": d_energy_mwp,
                    "kwh_per_m3": (
                        d_energy_mwp / d_water
                        if d_water > 0 else np.nan
                    ),
                })
            prev = r
    return pd.DataFrame(rows)
