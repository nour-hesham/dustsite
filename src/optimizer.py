"""
DustSite AI - forecast-driven cleaning decision.

This is where the AI becomes load-bearing. A fixed calendar policy needs no
model. To decide "should I wash TODAY?" you must know what the atmosphere will
do next, which is exactly what the ML layer supplies and the physics converts
into energy.

The decision rule is deliberately simple, greedy and fully explainable. It is
NOT reinforcement learning: with one binary decision per day and a horizon of
days, a transparent economic rule is both sufficient and far easier to defend
in a live technical panel.

Wash today if:
        value of energy recovered over the next H days
      > cash cost of the wash  +  water penalty
    AND no dust event is forecast within the next `defer_days`.
"""

import numpy as np
import pandas as pd
from scipy.special import erf

from . import config as C
from . import policies as P


# ---------------------------------------------------------------- HSU maths
# Closed form from Coello & Boyle (2019), identical to pvlib.soiling.hsu.
# Implemented directly here so the day-by-day simulation stays fast.
HSU_FLOOR = 0.6563


def sr_from_omega(omega):
    """Soiling ratio from accumulated mass density omega [g/m^2]."""
    omega = np.maximum(np.asarray(omega, dtype=float), 0.0)
    return 1.0 - 0.3437 * erf(0.17 * np.power(omega, 0.8473))


def domega(pm10_ugm3, pm25_ugm3, tilt_deg=C.PANEL_TILT_DEG):
    """Daily accumulated mass increment [g/m^2/day]."""
    return P.accumulated_mass_per_day(pm10_ugm3, pm25_ugm3, tilt_deg)


# ---------------------------------------------------------------- economics
def wash_cost_usd():
    """Cash cost of one wash of the 1 MWp reference plant."""
    return C.CLEANING_COST_USD_PER_MWP


def water_cost_usd(water_price_usd_per_m3):
    """Water cost of one wash, in USD."""
    return P.water_m3_per_wash() * water_price_usd_per_m3


def energy_value_usd(kwh_per_kwp):
    """Value of energy for the 1 MWp reference plant."""
    mwh = kwh_per_kwp * C.SYSTEM_KWP / 1000.0
    return mwh * C.ELECTRICITY_VALUE_USD_PER_MWH


# ---------------------------------------------------------------- simulation
def simulate(df, decide, tilt=C.PANEL_TILT_DEG):
    """
    Day-by-day simulation for one site over the test period.

    `df` must be sorted by date and contain:
        pm10_t0, pm2_5_t0, poa_kwh_m2_t0, rain_t0
        and whatever the decision function needs.

    `decide(i, row, omega, state)` returns True to wash on that day.
    Washing resets omega to zero at the START of the day.

    Returns a per-day DataFrame and a summary dict.
    """
    omega = 0.0
    rows = []
    state = {"days_since_wash": 0}

    for i, (date, r) in enumerate(df.iterrows()):
        wash = bool(decide(i, r, omega, state))
        if wash:
            omega = 0.0
            state["days_since_wash"] = 0

        sr = float(sr_from_omega(omega))
        energy = float(r["poa_kwh_m2_t0"]) * C.PERFORMANCE_RATIO * sr  # kWh/kWp

        rows.append({"date": date, "omega": omega, "sr": sr,
                     "energy_kwh_kwp": energy, "wash": wash,
                     "pm10": r["pm10_t0"]})

        # accumulate for tomorrow; meaningful rain resets soiling (HSU behaviour)
        if float(r.get("rain_t0", 0.0)) >= C.HSU_CLEANING_THRESHOLD_MM:
            omega = 0.0
        else:
            omega += domega(r["pm10_t0"], r["pm2_5_t0"], tilt)
        state["days_since_wash"] += 1

    out = pd.DataFrame(rows).set_index("date")
    years = max(len(out) / 365.25, 1e-9)
    n_wash = int(out["wash"].sum())

    water = n_wash * P.water_m3_per_wash()
    # NET VALUE is what the optimiser actually maximises. Report it as the
    # primary metric: comparing gross energy alone unfairly penalises a policy
    # that correctly declines an uneconomic wash at a low-dust site.
    energy_yr = out["energy_kwh_kwp"].sum() / years
    summary = {
        "days": len(out),
        "washes": n_wash,
        "washes_per_year": n_wash / years,
        "energy_kwh_kwp_yr": energy_yr,
        "mean_sr": float(out["sr"].mean()),
        "mean_soiling_loss_pct": 100 * (1 - float(out["sr"].mean())),
        "water_m3_yr": water / years,
        "energy_value_usd_yr": energy_value_usd(energy_yr),
        "wash_cost_usd_yr": (n_wash / years) * wash_cost_usd(),
        "max_omega": float(out["omega"].max()),
        "in_validated_range": bool(out["omega"].max() <= P.HSU_VALIDATED_OMEGA),
    }
    return out, summary


# ---------------------------------------------------------------- policies
def policy_fixed(every_days):
    """Wash every N days regardless of conditions. The industry default."""
    def d(i, r, omega, s):
        return i > 0 and s["days_since_wash"] >= every_days
    return d


def policy_threshold(sr_min=0.95):
    """Wash whenever soiling drops below a fixed threshold. Needs no forecast."""
    def d(i, r, omega, s):
        return float(sr_from_omega(omega)) < sr_min
    return d


def policy_ai(horizon=14, defer_days=2, event_thresh=0.5,
              water_price=0.0, forecast_col="p50", use_truth=False,
              tilt=C.PANEL_TILT_DEG):
    """
    Forecast-driven economic rule.

    horizon      : days over which the benefit of washing is evaluated
    defer_days   : postpone a wash if a dust event is forecast within this many days
    event_thresh : classifier probability above which an event is assumed
    water_price  : USD per m^3 of cleaning water (the water penalty)
    forecast_col : which forecast column to use ('p50', 'pred', or 'p90')
    use_truth    : if True, use ACTUAL future PM -> perfect-foresight upper bound
    """
    def d(i, r, omega, s):
        if i == 0:
            return False

        # 1) Expected dust for tomorrow.
        if use_truth:
            pm_next = float(r.get("y_h1", r["pm10_t0"]))
        else:
            pm_next = float(r.get(forecast_col, np.nan))
            if not np.isfinite(pm_next):
                pm_next = float(r.get("pred", r["pm10_t0"]))
        # Days 2..H are not forecast individually; use the recent 7-day mean.
        # Documented assumption - state it in the PDF.
        pm_rest = float(r.get("pm10_rmean7", r["pm10_t0"]))
        ratio25 = float(r["pm2_5_t0"]) / max(float(r["pm10_t0"]), 1e-6)

        # 2) Defer if a storm is expected - washing now would be wasted.
        ev = float(r.get("event_proba", np.nan))
        if np.isfinite(ev) and ev >= event_thresh and defer_days > 0:
            return False

        # 3) Energy over the horizon, washing now vs not washing.
        poa = float(r["poa_kwh_m2_t0"])
        dirty = omega
        clean = 0.0
        gain = 0.0
        for h in range(horizon):
            pm = pm_next if h == 0 else pm_rest
            gain += poa * C.PERFORMANCE_RATIO * (
                float(sr_from_omega(clean)) - float(sr_from_omega(dirty)))
            step = domega(pm, pm * ratio25, tilt)
            dirty += step
            clean += step

        # 4) Economics.
        benefit = energy_value_usd(gain)
        cost = wash_cost_usd() + water_cost_usd(water_price)
        return benefit > cost
    return d


# ---------------------------------------------------------------- comparison
def compare_policies(df, water_price=0.0, sr_min=0.95, horizon=14):
    """Run every policy on one site and return a tidy comparison table."""
    specs = {
        "fixed_7d":    policy_fixed(7),
        "fixed_14d":   policy_fixed(14),
        "fixed_30d":   policy_fixed(30),
        f"threshold_{sr_min}": policy_threshold(sr_min),
        "DustSite_AI": policy_ai(horizon=horizon, water_price=water_price),
        "perfect_foresight": policy_ai(horizon=horizon, water_price=water_price,
                                       use_truth=True),
    }
    rows = []
    for name, fn in specs.items():
        _, s = simulate(df, fn)
        s["policy"] = name
        # net value = energy value - wash cash cost - water cost
        s["water_cost_usd_yr"] = s["water_m3_yr"] * water_price
        s["net_value_usd_yr"] = (s["energy_value_usd_yr"]
                                 - s["wash_cost_usd_yr"]
                                 - s["water_cost_usd_yr"])
        rows.append(s)
    t = pd.DataFrame(rows)

    # water productivity relative to the most water-frugal fixed policy
    ref = t[t["policy"] == "fixed_30d"].iloc[0]
    t["d_energy_vs_30d"] = t["energy_kwh_kwp_yr"] - ref["energy_kwh_kwp_yr"]
    t["d_water_vs_30d"] = t["water_m3_yr"] - ref["water_m3_yr"]
    t["kwh_per_m3_vs_30d"] = np.where(
        np.abs(t["d_water_vs_30d"]) > 1e-9,
        t["d_energy_vs_30d"] * C.SYSTEM_KWP / t["d_water_vs_30d"], np.nan)
    return t
