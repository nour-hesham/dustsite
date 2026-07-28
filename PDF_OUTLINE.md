# PDF Documentation — section-by-section plan

Target: **10–14 pages**. The judge reads it once and cannot ask you anything.
Every `[FILL]` is a number you paste from `results/` after the runs finish.
Never write a number before the code produces it.

---

## 1. Problem statement — 250 words

Egypt is siting very large solar capacity now: renewables stand at roughly 9.5 GW
with a pipeline toward ~30 GW by 2029, while peak demand has reached ~40,000 MW and
grows 6–8% a year. Site selection today weighs irradiance, land, and grid proximity.

**The gap:** dust burden and the cleaning water it demands are not quantified inputs
to that decision. Existing Egyptian GIS-AHP siting studies treat dust as a
qualitative, expert-weighted criterion.

**The question:** does Egypt's site ranking change once dust losses and cleaning
water are computed rather than assumed?

---

## 2. Why it matters for Egypt — 200 words

- Irradiance across candidate Egyptian sites varies by ~8%. Modelled surface dust
  varies by ~15×. The discriminating variable is dust.
- Cleaning is the largest recurring O&M activity at desert solar farms.
- At remote desert sites cleaning water must be trucked or drawn from deep fossil
  aquifers, so its cost per m³ is far above that near the Nile or the coast.
- Siting decisions are 25-year commitments; getting them 3–5% wrong compounds.

---

## 3. Related work and our contribution — 350 words ⭐ CRITICAL

Use the three-paragraph block from `README.md` verbatim (Elboshy 2022 / CIROCCO /
Abu Qurqas 2026), then state the contribution in one sentence:

> We address candidate sites that do not yet exist and therefore have no
> instrumentation, where open reanalysis data is the only possible input, and we
> quantify rather than assume the dust and water penalty in the siting decision.

**Do not skip this section.** Almost no competing team will have one. It converts
"this already exists" from an attack into evidence that you did the research.

---

## 4. Data — 300 words + one table

| Source | Variables | Resolution | Period |
|---|---|---|---|
| Open-Meteo archive | GHI, DNI, DHI, T, RH, wind, rain | hourly | 2023–2025 |
| Open-Meteo Air Quality (CAMS global) | PM10, PM2.5, dust, AOD | 3-hourly native, ~45 km | 2023–2025 |

State plainly: these are **reanalysis products, not in-situ measurements**, and the
CAMS global domain is ~45 km. Then the Benban/Kom Ombo shared-cell paragraph from
`README.md` §3 of Limitations.

12 sites × 26,304 hours = 315,648 rows, zero missing values.

---

## 5. Method — 600 words + architecture diagram

Four layers: acquisition → physics → forecasting → decision.

**5.1 Physics.** HSU and Kimber from pvlib, with the citations. State explicitly that
these are not your models. Give the HSU equation and its 0.6563 floor.

**5.2 Why the ML forecasts the atmosphere, not soiling.** The anti-circularity
argument from `README.md`. Include the `assert_no_leakage` pass message as evidence.

**5.3 Validation protocol.** Train 2023-01→2024-06, validate →2024-12, test 2025
held out and touched once. Explain why random splits are invalid here.

**5.4 Decision rule.** Wash if the value of energy recovered over the horizon exceeds
the wash cost plus the water penalty, and no dust event is forecast within 2 days.
State why not RL: one binary decision per day, transparent economics, defensible live.

---

## 6. Results — 900 words, the core

### 6.1 Validated-domain check `[FILL from 03_policies.py]`
Lead with this. Show that "never clean" reaches 15–147 g/m² against a validated
limit of 10, and that all cleaning policies stay inside. This is the single best
signal of technical honesty in the whole document.

### 6.2 Irradiance vs dust — **Figure 2**
POA spread ~8%; dust spread ~15×.

### 6.3 Ranking change by policy `[FILL]` — **Figure 4**

| Policy | Sites moved | Max move | Benban |
|---|---|---|---|
| 7-day | 10/12 | ±2 | 1 → 2 |
| 14-day | 11/12 | ±3 | 1 → 2 |
| 30-day | 11/12 | ±4 | 1 → 5 |

Then the finding: **site rank is a function of the assumed O&M regime.** GIS-AHP
studies rank sites without specifying one at all.

### 6.4 Geographic pattern
Red Sea and Gulf of Suez sites rise (+3, +3, +4); Nile Valley sites fall (−4, −3, −1,
−1, −1). No exceptions. Mechanism: Egypt's dust belt follows the Nile corridor.

### 6.5 Forecasting `[FILL from 04_ml.py]` — **Figures 5, 6, 7**
Model comparison table including Persistence and Climatology. Report the held-out
test MAE, the high-dust-day MAE, the P10–P90 coverage against its 80% target, and the
classifier's precision/recall at the tuned threshold. **Report whatever you got.**

### 6.6 Decision layer `[FILL from 05_decision.py]` — **Figures 8, 9**
The AI-vs-no-AI table, and the water-price response curve.

---

## 7. What the AI adds — 250 words ⭐ WRITE THIS CAREFULLY

Do not claim the AI beats the best fixed policy on net value. Write:

> DustSite AI matches the best per-site fixed policy to within `[FILL]`% of net
> value. The point is that the best fixed policy is different at every site and is
> only knowable after the fact. The AI selects the site-appropriate regime
> automatically — `[FILL]` washes/year at a high-dust site versus `[FILL]` at a
> low-dust site — from one national model, and re-optimises when the price of water
> changes. An operator applying a single calendar across a portfolio is wrong nearly
> everywhere.

Also report honestly: the forecast-driven policy and the perfect-foresight upper
bound performed `[FILL]`. If they are near-identical, say so — it means forecast
quality is not the binding constraint, the decision rule is. That is a finding.

---

## 8. Limitations — 400 words

All seven points from `README.md`, unedited. **Volunteer these before the judge
finds them.** This section wins more marks than it costs.

---

## 9. Impact and who would use this — 300 words

- **NREA / EgyptERA / EETC:** a screening layer for tender site shortlists.
- **Developers:** a pre-feasibility O&M cost input before site visits.
- **Operators:** the water-price sensitivity curve as a cleaning-budget tool.

Frame the impact as **decision support**, not as a replacement for a bankable yield
assessment. Quote CIROCCO's $80,000 / 1.3 GWh single-storm figure as *their*
validated evidence that this class of loss is material — do not invent your own
conversion.

---

## 10. Future work — 150 words

Ground-truth validation against plant SCADA; finer-resolution dust (Sentinel-5P AOD);
extending the decision layer to inverter-level dispatch; multi-year climate drift.

---

## 11. Team and contributions — 100 words

Name each member and what they actually built. Required by the evaluation criteria,
and it is the ownership evidence the live panel checks.

---

## Figure checklist

| # | File | Section |
|---|---|---|
| 1 | fig1_soiling_timeseries.png | 6.1 |
| 2 | fig2_dust_vs_ghi.png | 6.2 ⭐ |
| 3 | fig3_policy_tradeoff.png | 6.3 |
| 4 | fig4_rank_change.png | 6.3 ⭐ |
| 5 | fig5_model_comparison.png | 6.5 |
| 6 | fig6_forecast_with_uncertainty.png | 6.5 |
| 7 | fig7_shap_importance.png | 6.5 |
| 8 | fig8_ai_vs_fixed.png | 6.6 ⭐ |
| 9 | fig9_water_sensitivity.png | 6.6 |

---

## Before you submit

- [ ] Every `[FILL]` replaced with a real number from `results/`
- [ ] No claim of "first in Egypt" anywhere
- [ ] CIROCCO cited by name
- [ ] Limitations section complete and unhedged
- [ ] Every figure referenced in the text
- [ ] Notebooks have markdown before each cell
- [ ] `data/raw/` excluded from the upload (describe it, don't ship it)
- [ ] One single PDF; folder upload, not a zip
- [ ] 90 minutes of buffer before the portal closes
