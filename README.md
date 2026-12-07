# Aftershock Rate Audit

**Question.** After a large earthquake, how well do simple rate models forecast the number of aftershocks in the
following weeks? This repository tests them on every shallow M6.5+ mainshock worldwide from 2000 to 2023, scoring
each model only on days it has not seen.

Version `0.1.0` · Python 3.9+ · numpy, scipy · CPU · data: USGS ComCat (downloaded, not redistributed)

**Status:** code and tests ready. The first full run is a Kaggle CPU notebook (`notebooks/aftershock_audit_cpu.ipynb`);
results will be added here.

## Design
**Mainshocks: a fixed rule, not hand-picked.** All ComCat events with M ≥ 6.5 and depth ≤ 70 km from 2000-01-01 to
2023-12-31 are candidates. An event is kept only if no event of equal or larger magnitude occurred within its search
radius in the 30 days before or the 60 days after. This removes foreshocks and overlapping sequences.

**Aftershocks.** These are events with M ≥ 4.5 (roughly the global completeness of ComCat) within the search radius,
from the mainshock to day 60. The radius is twice the Wells and Coppersmith (1994) rupture length, and at least 50 km.

**Forecast task.** Each model is fitted on days 0 to *F* and forecasts the daily counts for days *F* to 60. *F* is 3, 7
or 14 days, roughly when operational forecasts are updated. A sequence is used only if it has at least five
aftershocks in the fitting window.

| Model | What it uses |
|---|---|
| `constant` | the mean daily count of the fitting window (stationary Poisson) |
| `omori_fit` | Omori-Utsu rate *K*(*t* + *c*)<sup>−*p*</sup> with *K*, *c*, *p* fitted to the fitting window |
| `omori_generic` | *p* = 1.08 and *c* = 0.05 days fixed (Reasenberg and Jones, 1989); only *K* fitted |
| `rj_generic` | all Reasenberg-Jones generic parameters; uses the mainshock magnitude only, no aftershock data |

**Scores.** The models are compared on four measures:
- the Poisson log-likelihood of the held-out daily counts;
- the information gain over the constant model per test aftershock, with a 95% bootstrap interval over sequences;
- how many sequences each model beats the constant on;
- the N-test, which asks whether the observed total falls inside the 95% Poisson interval of the forecast total.

## Run
```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m aftershock_audit.study --cache data/comcat --out results
```
Every ComCat query is cached and recorded with its URL, SHA-256 and retrieval time in
`data/comcat/provenance.jsonl`.

## Limitations
- A global catalogue at M ≥ 4.5 misses many small aftershocks. Completeness is worse in the first hours and in
  poorly instrumented regions.
- Circle searches can include unrelated background events.
- The generic parameters were derived for California and are applied worldwide here on purpose, as a reference.
- This is not ETAS: secondary aftershock triggering is not modelled.
- This is a research audit, not an operational forecast. It must not be used for warnings or safety decisions.

## References
- Utsu, T., Ogata, Y. and Matsu'ura, R. S. (1995). The centenary of the Omori formula for a decay law of aftershock
  activity. *J. Phys. Earth* 43, 1-33.
- Reasenberg, P. A. and Jones, L. M. (1989). Earthquake hazard after a mainshock in California. *Science* 243,
  1173-1176.
- Wells, D. L. and Coppersmith, K. J. (1994). New empirical relationships among magnitude, rupture length, rupture
  width, rupture area, and surface displacement. *BSSA* 84, 974-1002.
- Page, M. T. et al. (2016). Three ingredients for improved global aftershock forecasts: tectonic region, time-dependent
  catalog incompleteness, and intersequence variability. *BSSA* 106, 2290-2301.
- Hardebeck, J. L. et al. (2024). Aftershock forecasting. *Annu. Rev. Earth Planet. Sci.* 52, 61-84.
- USGS ComCat FDSN event service: https://earthquake.usgs.gov/fdsnws/event/1/

## Licence
Code: MIT. Earthquake data: USGS (public domain), not redistributed.
