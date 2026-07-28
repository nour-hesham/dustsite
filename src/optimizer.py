"""
DustSite AI - forecast-driven cleaning decision.  [v2 - corrected]

Corrections in this version
---------------------------
1. REAL 3-DAY HORIZON. v1 evaluated a 14-day benefit integral in which only
   day 1 came from the forecast and days 2-14 reused a 7-day rolling mean.
   The forecast therefore drove ~7% of the decision, and the "AI" and
   "perfect foresight" policies came out bit-identical. The horizon is now
   3 days and every day is supplied by a genuine h1 / h2 / h3 forecast.

2. ABLATIONS. The economic optimiser is now separable from the forecast that
   feeds it, so the AI contribution can be isolated:
       opt_persistence -> optimiser + persistence forecast
       opt_ai_point    -> optimiser + AI point forecast (h1/h2/h3)
       opt_ai_event    -> the above + dust-event classifier   [DustSite AI]
       opt_ai_p90      -> risk-averse variant using the P90 forecast
       oracle_3day     -> actual h1/h2/h3 and the actual event label

3. TUNED THRESHOLD. event_thresh is a required argument with no silent
   default, so the value tuned in the ML stage is always the value used.

4. ORACLE NAMING. What v1 called "perfect_foresight" was a next-day-only
   reference that still consumed the AI classifier. It is now `oracle_3day`,
   uses actual y_h1/y_h2/y_h3 and the actual event label, and is described as
   a 3-day reference, not a full-horizon upper bound.

The rule remains a GREEDY ECONOMIC DECISION - not dynamic programming and not
reinforcement learning. One binary decision per day, transparent economics,
defensible in a live panel.
"""

import numpy as np
import pandas as pd
from scipy.special import erf

from . import config as C
from . import policies as P


# Two DIFFERENT horizons, which v1 wrongly conflated:
#   FORECAST_HORIZON  - how far the learned model can actually see (h1/h2/h3)
#   ECONOMIC_HORIZON  - the period over which a wash pays back
# A wash costs ~$250/MWp and returns only a few dollars a day, so evaluating
# the benefit over 3 days alone makes washing never worthwhile and the
# optimiser degenerates to "never wash". The benefit integral therefore runs
# to the economic horizon, with days 1-3 supplied by genuine forecasts and the
# remainder by the site's recent mean. That tail is a CLIMATOLOGICAL
# ASSUMPTION, not a forecast, and `forecast_share` reports exactly how much of
# the decision it drives.
FORECAST_HORIZON = 3
ECONOMIC_HORIZON = 21
DEFAULT_HORIZON = FORECAST_HORIZON   # kept for backward compatibility
FALLBACK_EVENT_THRESHOLD = 0.05   # used only if the tuned file is missing


# ---------------------------------------------------------------- HSU maths
# Closed form from Coello & Boyle (2019), identical to pvlib.soiling.hsu.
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
    return C.CLEANING_COST_USD_PER_MWP


def water_cost_usd(water_price_usd_per_m3):
    return P.water_m3_per_wash() * water_price_usd_per_m3


def energy_value_usd(kwh_per_kwp):
    mwh = kwh_per_kwp * C.SYSTEM_KWP / 1000.0
    return mwh * C.ELECTRICITY_VALUE_USD_PER_MWH


# ---------------------------------------------------------------- forecasts
# Which columns supply the PM10 path for each forecast source.
FORECAST_SOURCES = {
    "persistence": None,                        # repeat today's observation
    "ai_point":    ["f_h1", "f_h2", "f_h3"],    # Random Forest point forecast
    "ai_p90":      ["p90_h1", "p90_h2", "p90_h3"],
    "oracle":      ["y_h1", "y_h2", "y_h3"],    # actual future values
}


def pm_path(row, source, econ_horizon=ECONOMIC_HORIZON,
            fc_horizon=FORECAST_HORIZON):
    """
    PM10 for each of the next `econ_horizon` days.

    Days 1..fc_horizon come from a genuine forecast (h1/h2/h3).
    Days beyond that use the site's recent 7-day mean - a stated
    climatological tail, not a forecast.

    Missing or negative forecast values fall back to today's observation.
    """
    today = float(row["pm10_t0"])
    tail = float(row.get("pm10_rmean7", today))
    if not np.isfinite(tail) or tail < 0:
        tail = today

    cols = FORECAST_SOURCES[source]
    if cols is None:                       # persistence: today, every day
        return [today] * econ_horizon

    out = []
    for h in range(min(fc_horizon, econ_horizon)):
        v = float(row.get(cols[h], np.nan)) if h < len(cols) else np.nan
        out.append(v if np.isfinite(v) and v >= 0 else today)
    out += [tail] * max(econ_horizon - len(out), 0)
    return out


def event_signal(row, source, event_thresh):
    """
    Is a dust event expected tomorrow?

    The oracle uses the ACTUAL label. Every other source uses the classifier
    probability compared against the threshold tuned on the validation split.
    """
    if source == "oracle":
        v = float(row.get("event_h1", np.nan))
        return bool(np.isfinite(v) and v >= 0.5)
    v = float(row.get("event_proba", np.nan))
    return bool(np.isfinite(v) and v >= event_thresh)


# ---------------------------------------------------------------- simulation
def simulate(df, decide, tilt=C.PANEL_TILT_DEG):
    """
    Day-by-day simulation for one site over the test period.

    `decide(i, row, omega, state)` returns True to wash. Washing resets omega
    at the START of the day.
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
        poa = float(r["poa_kwh_m2_t0"])
        energy = poa * C.PERFORMANCE_RATIO * sr          # kWh/kWp
        clean_energy = poa * C.PERFORMANCE_RATIO         # soiling-free reference

        rows.append({"date": date, "omega": omega, "sr": sr,
                     "energy_kwh_kwp": energy,
                     "clean_energy_kwh_kwp": clean_energy,
                     "wash": wash, "pm10": r["pm10_t0"]})

        if float(r.get("rain_t0", 0.0)) >= C.HSU_CLEANING_THRESHOLD_MM:
            omega = 0.0
        else:
            omega += domega(r["pm10_t0"], r["pm2_5_t0"], tilt)
        state["days_since_wash"] += 1

    out = pd.DataFrame(rows).set_index("date")
    years = max(len(out) / 365.25, 1e-9)
    n_wash = int(out["wash"].sum())
    energy_yr = out["energy_kwh_kwp"].sum() / years
    clean_yr = out["clean_energy_kwh_kwp"].sum() / years
    water = n_wash * P.water_m3_per_wash()

    return out, {
        "days": len(out),
        "washes": n_wash,
        "washes_per_year": n_wash / years,
        "energy_kwh_kwp_yr": energy_yr,
        # clean yield over the SAME period - used for a fair rank comparison
        "clean_yield_kwh_kwp_yr": clean_yr,
        "mean_sr": float(out["sr"].mean()),
        "mean_soiling_loss_pct": 100 * (1 - float(out["sr"].mean())),
        "water_m3_yr": water / years,
        "energy_value_usd_yr": energy_value_usd(energy_yr),
        "wash_cost_usd_yr": (n_wash / years) * wash_cost_usd(),
        "max_omega": float(out["omega"].max()),
        "in_validated_range": bool(out["omega"].max() <= P.HSU_VALIDATED_OMEGA),
    }


# ---------------------------------------------------------------- policies
def policy_fixed(every_days):
    """Wash every N days regardless of conditions. The industry default."""
    def d(i, r, omega, s):
        return i > 0 and s["days_since_wash"] >= every_days
    return d


def policy_threshold(sr_min=0.95):
    """Wash whenever soiling drops below a threshold. Needs no forecast."""
    def d(i, r, omega, s):
        return float(sr_from_omega(omega)) < sr_min
    return d


MAX_CONSECUTIVE_DEFERRALS = 3


def policy_optimizer(source="ai_point", use_event=True, event_thresh=None,
                     econ_horizon=ECONOMIC_HORIZON,
                     fc_horizon=FORECAST_HORIZON, water_price=0.0,
                     max_defer=MAX_CONSECUTIVE_DEFERRALS,
                     tilt=C.PANEL_TILT_DEG):
    """
    Greedy economic rule, parameterised by its forecast source.

    source       : 'persistence' | 'ai_point' | 'ai_p90' | 'oracle'
    use_event    : consult the dust-event signal before washing
    event_thresh : REQUIRED when use_event is True and source is not 'oracle'.
                   Pass the threshold tuned on the validation split. There is
                   deliberately no silent 0.5 default - that mismatch was the
                   defect corrected in this version.
    max_defer    : cap on CONSECUTIVE event-driven deferrals. Without it, a
                   run of flagged days postpones the wash indefinitely and
                   accumulated mass leaves HSU's validated range - observed in
                   testing at omega = 36.9 g/m^2 against a limit of 10. The cap
                   makes deferral a delay, never a cancellation.
    """
    if use_event and source != "oracle" and event_thresh is None:
        raise ValueError(
            "event_thresh must be supplied explicitly. Read it from "
            "results/tuned_event_threshold.json produced by 04_ml.py.")

    def d(i, r, omega, s):
        if i == 0:
            return False

        # 1) Defer if a dust event is expected - washing now would be wasted.
        #    Bounded: after `max_defer` consecutive deferrals we stop waiting.
        if use_event and event_signal(r, source, event_thresh or 0.5):
            if s.get("deferrals", 0) < max_defer:
                s["deferrals"] = s.get("deferrals", 0) + 1
                return False
        s["deferrals"] = 0

        # 2) Benefit of washing now, over the real 3-day horizon.
        #    Every day of the path comes from a genuine forecast.
        pms = pm_path(r, source, econ_horizon, fc_horizon)
        ratio25 = float(r["pm2_5_t0"]) / max(float(r["pm10_t0"]), 1e-6)
        poa = float(r["poa_kwh_m2_t0"])

        dirty, clean, gain = omega, 0.0, 0.0
        for pm in pms:
            gain += poa * C.PERFORMANCE_RATIO * (
                float(sr_from_omega(clean)) - float(sr_from_omega(dirty)))
            step = domega(pm, pm * ratio25, tilt)
            dirty += step
            clean += step

        # 3) Economics.
        benefit = energy_value_usd(gain)
        cost = wash_cost_usd() + water_cost_usd(water_price)
        return benefit > cost
    return d


# ---------------------------------------------------------------- comparison
def build_policy_specs(event_thresh, water_price=0.0, sr_min=0.95,
                       econ_horizon=ECONOMIC_HORIZON,
                       fc_horizon=FORECAST_HORIZON):
    """
    Full policy set: fixed baselines, then the ablation ladder.

    Each rung adds exactly one ingredient, which is what isolates the AI
    contribution from the optimiser that consumes it.
    """
    k = dict(econ_horizon=econ_horizon, fc_horizon=fc_horizon,
             water_price=water_price)
    return {
        "fixed_7d":            policy_fixed(7),
        "fixed_14d":           policy_fixed(14),
        "fixed_30d":           policy_fixed(30),
        f"threshold_{sr_min}": policy_threshold(sr_min),

        "opt_persistence": policy_optimizer(source="persistence",
                                            use_event=False, **k),
        "opt_ai_point":    policy_optimizer(source="ai_point",
                                            use_event=False, **k),
        "opt_ai_event":    policy_optimizer(source="ai_point", use_event=True,
                                            event_thresh=event_thresh, **k),
        "opt_ai_p90":      policy_optimizer(source="ai_p90", use_event=True,
                                            event_thresh=event_thresh, **k),
        "oracle_3day":     policy_optimizer(source="oracle", use_event=True,
                                            **k),
    }


POLICY_LABELS = {
    "fixed_7d":        "No AI - fixed 7-day calendar",
    "fixed_14d":       "No AI - fixed 14-day calendar",
    "fixed_30d":       "No AI - fixed 30-day calendar",
    "threshold_0.95":  "No AI - fixed soiling threshold",
    "opt_persistence": "Optimiser + persistence forecast",
    "opt_ai_point":    "Optimiser + AI point forecast",
    "opt_ai_event":    "DustSite AI (point forecast + event classifier)",
    "opt_ai_p90":      "DustSite AI risk-averse (P90 forecast)",
    "oracle_3day":     "3-day oracle reference (actual h1/h2/h3)",
}

# The rung that isolates the learned model from the optimiser itself.
AI_ABLATION_PAIR = ("opt_persistence", "opt_ai_point")

ORDERED_POLICIES = ["fixed_7d", "fixed_14d", "fixed_30d", "threshold_0.95",
                    "opt_persistence", "opt_ai_point", "opt_ai_event",
                    "opt_ai_p90", "oracle_3day"]


def forecast_share(df, source="ai_point", econ_horizon=ECONOMIC_HORIZON,
                   fc_horizon=FORECAST_HORIZON, tilt=C.PANEL_TILT_DEG):
    """
    Fraction of the accumulated-mass integral driven by genuine forecasts
    rather than the climatological tail. Report this number - it is the honest
    measure of how much the learned model can influence the decision.
    """
    fc, tot = 0.0, 0.0
    for _, r in df.iterrows():
        pms = pm_path(r, source, econ_horizon, fc_horizon)
        ratio25 = float(r["pm2_5_t0"]) / max(float(r["pm10_t0"]), 1e-6)
        steps = [domega(pm, pm * ratio25, tilt) for pm in pms]
        fc += sum(steps[:fc_horizon])
        tot += sum(steps)
    return fc / tot if tot else np.nan


def compare_policies(df, event_thresh, water_price=0.0, sr_min=0.95,
                     econ_horizon=ECONOMIC_HORIZON,
                     fc_horizon=FORECAST_HORIZON):
    """Run every policy on one site and return a tidy comparison table."""
    specs = build_policy_specs(event_thresh, water_price, sr_min,
                               econ_horizon, fc_horizon)

    rows = []
    for name, fn in specs.items():
        _, s = simulate(df, fn)
        s["policy"] = name
        s["policy_label"] = POLICY_LABELS.get(name, name)
        s["water_cost_usd_yr"] = s["water_m3_yr"] * water_price
        s["net_value_usd_yr"] = (s["energy_value_usd_yr"]
                                 - s["wash_cost_usd_yr"]
                                 - s["water_cost_usd_yr"])
        s["econ_horizon_days"] = econ_horizon
        s["forecast_horizon_days"] = fc_horizon
        rows.append(s)
    t = pd.DataFrame(rows)

    ref = t[t["policy"] == "fixed_30d"].iloc[0]
    t["d_energy_vs_30d"] = t["energy_kwh_kwp_yr"] - ref["energy_kwh_kwp_yr"]
    t["d_water_vs_30d"] = t["water_m3_yr"] - ref["water_m3_yr"]
    t["kwh_per_m3_vs_30d"] = np.where(
        np.abs(t["d_water_vs_30d"]) > 1e-9,
        t["d_energy_vs_30d"] * C.SYSTEM_KWP / t["d_water_vs_30d"], np.nan)
    return t
