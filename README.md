# DustSite AI

**Water-constrained, uncertainty-aware solar siting and cleaning decisions for Egypt.**

Egypt selects solar sites primarily by irradiance. This project shows that once
dust-driven soiling losses and the cleaning water they demand are quantified from
open atmospheric data, the ranking of candidate Egyptian locations changes — and it
changes differently depending on the cleaning policy assumed.

---

## The one-line result

> Annual irradiance varies by about 8% across twelve candidate Egyptian sites,
> while modelled surface dust varies by roughly **15×**. Dust, not sunlight, is the
> discriminating variable — and site rank is a function of the assumed O&M regime,
> not a fixed property of the site.

---

## Reproducing the analysis

```bash
pip install -r requirements.txt

python scripts/01_download_data.py    # ~20 min, caches to data/raw/
python scripts/02_physics.py          # HSU + Kimber soiling, daily dataset
python scripts/03_policies.py         # cleaning policies + corrected ranking
python scripts/04_ml.py               # dust forecasting, uncertainty, SHAP
python scripts/05_decision.py         # forecast-driven cleaning + final ranking
```

Each script is independent and reads the previous one's output from
`data/processed/`. Re-running is safe.

---

## Method

```
Open-Meteo archive  ─┐
(weather, GHI/DNI/DHI)│
                      ├─► pvlib HSU / Kimber ─► soiling ratio ─┐
CAMS via Open-Meteo  ─┘   (validated physics)                  │
(PM10, PM2.5, dust, AOD)                                       │
                                                               ▼
        LightGBM / XGBoost / RF ─► next-day dust + P10/P50/P90 ─► economic
        (what physics cannot know)                                cleaning
                                                                  decision
                                                                     │
                                                                     ▼
                                                      site ranking + water
                                                          productivity
```

### Why the ML forecasts the atmosphere, not the soiling ratio

HSU is a deterministic function of PM2.5, PM10, rainfall and tilt. Training a model
to predict tomorrow's soiling *from tomorrow's PM* would be circular — it would
relearn a closed-form equation we already have. So:

- **ML** predicts tomorrow's **atmosphere**, which is genuinely unknown at decision time.
- **Physics** converts that atmosphere into a soiling loss.

`src/features.py::assert_no_leakage()` mechanically verifies that no feature
contains a future target value.

---

## Key design decisions

| Decision | Why |
|---|---|
| Rankings computed **under cleaning policies**, never under "no cleaning" | Three years without cleaning drives accumulated mass to 15–147 g/m², far beyond HSU's validated range of 10 g/m², saturating the model at its 0.6563 floor |
| **Irradiance-weighted** soiling ratio | A simple mean counts night hours, when soiling costs nothing |
| **POA** transposition, not raw GHI | A fixed 25° tilt changes the energy ranking |
| Kimber run at **0.0030/day** | The documented *desert* rate in the Kimber et al. rate table, not the Californian pvlib default of 0.0015 |
| Wind direction as **sin/cos** | 359° and 1° are adjacent in reality but distant as numbers |
| **Time-based** train/valid/test split | Random splits leak the future in time series |
| Composite selection score weighting **high-dust-day MAE at 40%** | Those are the days the cleaning decision turns on |
| Classifier threshold tuned on validation with **F-beta (β=2)** | Missing a storm wastes a whole wash; a false alarm only defers one |
| **Dynamic programming / greedy economics**, not reinforcement learning | One binary decision per day; a transparent rule is sufficient and defensible |
| **Net value** reported as the primary metric | Comparing gross energy alone unfairly penalises correctly declining an uneconomic wash |

---

## Limitations — read before using any number

1. **No ground truth.** Every quantity is model-on-model: CAMS (a model) → HSU (a
   model) → ML (a model). We claim no absolute soiling accuracy. All sites pass
   through one identical documented method, so the **comparison between sites** is
   the defensible output, not the absolute MWh.
2. **HSU floor and validated range.** The soiling ratio cannot fall below ~0.6563,
   and the model is validated only to 10 g/m² of accumulated mass. Every reported
   ranking is checked against this bound (`in_validated_range`).
3. **Spatial resolution.** CAMS global is ~45 km. Benban and Kom Ombo lie ~20 km
   apart and therefore share one grid cell, receiving identical dust inputs. Twelve
   sites map to eleven independent dust cells. The method resolves **regional**, not
   site-level, dust variation.
4. **Data period.** CAMS global atmospheric composition on Open-Meteo begins August
   2022, so the study uses complete calendar years 2023–2025.
5. **Cleaning water is not a national water-security issue.** A 1 MWp plant on a
   30-day cycle uses ~66 m³/year; even 20 GW of solar is a rounding error against
   Egypt's Nile allocation. Water here is a **site-level O&M cost**: at remote desert
   sites with no water infrastructure it must be trucked or drawn from deep fossil
   aquifers, so its marginal cost per m³ is far higher than near the Nile or the coast.
6. **Sites are screening locations** chosen to span Egypt's climatic regions. They
   are not investment recommendations.
7. **Cost assumptions** (wash cost, electricity value, water price) are stated in
   `src/config.py` and varied in the sensitivity analysis. They are not measured.

---

## Related work

Three bodies of work are closest to ours.

- **Elboshy et al. (2022)**, *Ain Shams Eng. J.* 13(3):101618 — maps PV suitability
  across Egypt using GIS-AHP with expert-weighted criteria.
- **CIROCCO** (Copernicus Data Space Ecosystem / NOA, 2026) — dust-aware
  forecasting, soiling estimation and cleaning support at Benban, using Sentinel-2/3/5P,
  in-situ sensors and real production data; an ML correction reduced forecast error
  by nearly 40%, and the May 2025 dust storm was quantified at 1.3 GWh and over
  $80,000 in lost revenue.
- **Abu Qurqas (2026)**, *Discover Energy* — optimises cleaning frequency at an
  operating 5.6 MW Egyptian plant using measured SCADA data and real water and
  labour costs.

All three depend on either expert judgement or plant-level instrumentation. Our
contribution addresses candidate sites that **do not yet exist** and therefore have
no instrumentation, where open reanalysis data is the only available input — and it
quantifies, rather than assumes, the dust and water penalty in the siting decision.

---

## Data sources and attribution

| Source | Use | Link |
|---|---|---|
| Open-Meteo Historical Weather API | irradiance, temperature, rain, wind, humidity | https://open-meteo.com/en/docs/historical-weather-api |
| Open-Meteo Air Quality API (CAMS) | PM10, PM2.5, dust, AOD | https://open-meteo.com/en/docs/air-quality-api |
| pvlib-python | HSU and Kimber soiling models, POA transposition | https://pvlib-python.readthedocs.io |
| IEC 61724-1:2021 | performance ratio and yield terminology | https://webstore.iec.ch/en/publication/65561 |
| EBRD ESIA (Benban area) | cleaning water 2–4 L per panel per cycle | EBRD project disclosure |

Weather and air-quality data are provided by **Open-Meteo.com** under CC BY 4.0,
based on **Copernicus Atmosphere Monitoring Service (CAMS)** data. We acknowledge
the CAMS ENSEMBLE data providers.

**Soiling models are not ours.** They are validated open-source implementations:

- Coello, M. & Boyle, L. (2019). *Simple model for predicting time series soiling of
  photovoltaic panels.* IEEE J. Photovolt. doi:10.1109/JPHOTOV.2019.2919628
- Kimber, A. et al. (2006). *The effect of soiling on large grid-connected
  photovoltaic systems in California and the southwest region of the United States.*
  IEEE WCPEC. doi:10.1109/WCPEC.2006.279690

---

## Repository layout

```
DustSite-AI/
├── src/
│   ├── config.py          all assumptions live here
│   ├── data_loader.py     Open-Meteo + CAMS acquisition and merge
│   ├── soiling_models.py  HSU / Kimber wrappers, POA, energy accounting
│   ├── policies.py        cleaning policies, water accounting, domain guard
│   ├── features.py        supervised features with no-leakage guarantee
│   ├── train_models.py    model comparison, quantiles, event classifier
│   └── optimizer.py       forecast-driven cleaning decision
├── scripts/               01..05, run in order
├── results/               all CSV outputs
└── figures/               all figures used in the PDF
```
