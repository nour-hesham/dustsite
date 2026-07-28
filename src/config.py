"""
DustSite AI - central configuration.

Every assumption in the project lives here, so a reviewer can find
and challenge each number in one place. Do not hard-code values elsewhere.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

for _p in (RAW, PROCESSED, FIGURES, RESULTS, MODELS):
    _p.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- sites
# Candidate Egyptian solar screening locations.
# These are SCREENING points for methodology demonstration,
# NOT investment recommendations. Say this in the PDF.
#
# 'region' is used only for grouping in charts.
SITES = [
    {"id": "benban",       "name": "Benban (Aswan)",       "lat": 24.45, "lon": 32.75, "region": "Upper Egypt"},
    {"id": "kom_ombo",     "name": "Kom Ombo",             "lat": 24.47, "lon": 32.95, "region": "Upper Egypt"},
    {"id": "toshka",       "name": "Toshka",               "lat": 22.70, "lon": 31.60, "region": "Upper Egypt"},
    {"id": "east_oweinat", "name": "East Oweinat",         "lat": 22.60, "lon": 28.70, "region": "Western Desert"},
    {"id": "farafra",      "name": "Farafra",              "lat": 27.06, "lon": 27.97, "region": "Western Desert"},
    {"id": "kharga",       "name": "Kharga Oasis",         "lat": 25.44, "lon": 30.55, "region": "Western Desert"},
    {"id": "marsa_alam",   "name": "Marsa Alam",           "lat": 25.07, "lon": 34.89, "region": "Red Sea"},
    {"id": "hurghada",     "name": "Hurghada",             "lat": 27.26, "lon": 33.81, "region": "Red Sea"},
    {"id": "zafarana",     "name": "Zafarana",             "lat": 29.10, "lon": 32.63, "region": "Gulf of Suez"},
    {"id": "abu_qurqas",   "name": "Abu Qurqas (Minya)",   "lat": 27.93, "lon": 30.83, "region": "Middle Egypt"},
    {"id": "beni_suef",    "name": "Beni Suef",            "lat": 29.07, "lon": 31.10, "region": "Middle Egypt"},
    {"id": "siwa",         "name": "Siwa",                 "lat": 29.20, "lon": 25.52, "region": "Western Desert"},
]


# ---------------------------------------------------------------- dates
# CAMS global atmospheric composition data on Open-Meteo starts August 2022.
# We use complete calendar years only, so training/testing splits are clean.
DATE_START = "2023-01-01"
DATE_END = "2025-12-31"

# Time-based validation splits (NEVER use random splits on time series).
TRAIN_END = "2024-06-30"
VALID_END = "2024-12-31"
# Test = 2025-01-01 .. DATE_END  (fully held out, never touched until the end)

TIMEZONE = "Africa/Cairo"

# Mean hours in a year (365.25 * 24). Used to annualise from hourly means,
# which is robust to missing timestamps - never divide a total by "3 years".
HOURS_PER_YEAR = 8766.0


# ---------------------------------------------------------------- PV system
# A single reference PV system applied identically to every site,
# so that differences between sites come from weather/dust, not design.
PANEL_TILT_DEG = 25.0       # near-optimal fixed tilt for Egyptian latitudes
PANEL_AZIMUTH_DEG = 180.0   # due south
SYSTEM_KWP = 1000.0         # 1 MWp reference plant
PERFORMANCE_RATIO = 0.80    # standard PR before soiling losses (IEC 61724 terminology)
PANEL_AREA_M2 = 2.2         # area of one module
PANEL_WP = 550.0            # watt-peak of one module


# ---------------------------------------------------------------- soiling physics
# HSU model parameters (pvlib.soiling.hsu).
# IMPORTANT: pvlib expects pm2_5 / pm10 in g/m^3. Open-Meteo returns ug/m^3.
# The conversion factor below is applied in soiling_models.py. Do not remove it.
UG_TO_G = 1e-6

HSU_CLEANING_THRESHOLD_MM = 1.0    # rain in the accumulation period that resets soiling
HSU_RAIN_ACCUM_HOURS = 24
HSU_DEPO_VELOC = {"2_5": 0.0009, "10": 0.004}   # m/s, pvlib defaults from Coello & Boyle

# Kimber model parameters (pvlib.soiling.kimber). Retained as a SENSITIVITY
# BASELINE, not as an Egypt-calibrated ground-truth model.
#
# Soiling loss rate: the pvlib docstring reproduces the rate table from the
# original source (Kimber et al., IEEE WCPEC 2006, doi:10.1109/WCPEC.2006.279690).
# For a "Desert" region/environment the documented rate is 0.0030 per day for
# rural, suburban and urban settings alike. We therefore use 0.0030 rather than
# the pvlib default of 0.0015, which reflects Californian conditions.
#
# Caveat for the PDF: Kimber is rain-driven. In very low-rainfall locations it
# becomes highly dependent on the assumed daily soiling rate and the manual-wash
# schedule. Do NOT claim it is "unsuitable for Egypt" - run the sensitivity.
KIMBER_CLEANING_THRESHOLD_MM = 6.0
KIMBER_SOILING_LOSS_RATE = 0.0030   # documented desert rate [fraction/day]
KIMBER_RATES = [0.0015, 0.0030]     # sensitivity: pvlib default vs desert rate
KIMBER_GRACE_PERIOD_DAYS = 14
KIMBER_MAX_SOILING = 0.30


# ---------------------------------------------------------------- cleaning economics
# Water use per panel per wet-cleaning cycle.
# Source: EBRD strategic environmental & social assessment for a Benban-area
# project, which modelled wet cleaning at 2 L and 4 L per panel per cycle.
# We run BOTH as a sensitivity range - never quote a single invented number.
WATER_L_PER_PANEL_LOW = 2.0
WATER_L_PER_PANEL_HIGH = 4.0
WATER_L_PER_PANEL_BASE = 3.0    # midpoint used for the headline run

# Cleaning cost. Treated as a tunable assumption and reported as such.
CLEANING_COST_USD_PER_MWP = 250.0   # cost of one full wash of a 1 MWp plant
ELECTRICITY_VALUE_USD_PER_MWH = 50.0

# Fixed cleaning policies used as baselines.
FIXED_POLICY_DAYS = [7, 14, 30]


# ---------------------------------------------------------------- API endpoints
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AIRQUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# Hourly weather variables pulled from the historical weather archive.
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation",          # GHI
    "direct_normal_irradiance",     # DNI
    "diffuse_radiation",            # DHI
    "cloud_cover",
]

# Air quality variables. 'dust' is CAMS Saharan surface dust in ug/m^3.
AIRQ_VARS = [
    "pm10",
    "pm2_5",
    "dust",
    "aerosol_optical_depth",
]

# Force the global CAMS domain. Egypt is outside the European domain, and
# mixing domains would make sites non-comparable.
AIRQ_DOMAIN = "cams_global"


def site_ids():
    return [s["id"] for s in SITES]


def get_site(site_id):
    for s in SITES:
        if s["id"] == site_id:
            return s
    raise KeyError(f"Unknown site id: {site_id}")
