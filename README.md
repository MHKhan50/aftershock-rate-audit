# Aftershock Rate Audit

**Question.** After a large earthquake, how well do simple rate models forecast the number of aftershocks in the
following weeks? This repository tests them on every shallow M6.5+ mainshock worldwide from 2000 to 2023, scoring
each model only on days it has not seen.

Version `0.1.0` · Python 3.9+ · numpy, scipy · CPU · data: USGS ComCat (downloaded, not redistributed)

**Status:** first full run done on Kaggle CPU (`notebooks/aftershock_audit_cpu.ipynb`); results below.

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

## Results (USGS ComCat, M ≥ 6.5 mainshocks 2000-2023)

The selection rule found **699 mainshocks**. A sequence is scored only if at least 5 aftershocks of M ≥ 4.5 fell in the fitting window, which leaves 368 sequences when fitting on the first 3 days, 402 on the first 7 and 423 on the first 14. Every model forecasts the rest of the first 60 days. Full tables: `results/comcat_m65/`.

**1. Every decaying model beats a constant rate by a wide margin** (+17 nats per aftershock after 3 days, +6.6 after 14). This is a sanity check: a constant rate extrapolated from the first days over-predicts later activity about 30-fold.

**2. Fitting Omori's decay to the sequence itself did not beat the generic decay.** Both models take their level from the aftershocks in the fitting window; the fitted model also estimates the decay (p, c), while the generic one fixes it at p = 1.08, c = 0.05 days. Log-likelihood per test aftershock, fitted minus generic Omori, with 95% intervals from resampling sequences:

| Fitting window | Fitted minus generic | Sequences where the fit was better |
|---|---|---|
| First 3 days | **−0.26** [−0.45, −0.11] | 122 of 368 (33%) |
| First 7 days | −0.06 [−0.22, +0.06] | 144 of 402 (36%) |
| First 14 days | +0.03 [−0.10, +0.14] | 183 of 423 (43%) |

Reasenberg-Jones, which uses only the mainshock magnitude and no aftershock data, did about as well as the fitted model (+17.4 against +17.3 per aftershock after 3 days). After 3 days the fitted model is worse, and worst when few aftershocks were recorded (−1.07 per aftershock with fewer than 10). After one or two weeks the two are equivalent; only sequences with 100 or more early aftershocks gain slightly from their own fit.

![Fitted minus generic by number of early aftershocks](results/comcat_m65/fit_vs_generic.png)

**3. The generic models are also better calibrated.** The share of sequences whose observed count passed the N-test (2.5%-97.5% Poisson range) was 59% for generic Omori against 36% for the fitted model after 3 days, rising to 70% against 59% after 14 days. The fitted model tends to under-predict (median observed/expected 1.38 after 3 days, against 1.13 for generic Omori and 1.08 for Reasenberg-Jones).

![N-test pass rates](results/comcat_m65/n_test_pass.png)

**In practice:** in the first days after a large earthquake, a generic decay is the safer forecast; a sequence-specific fit should be blended in only as aftershocks accumulate, as operational systems do.

`scripts/paired_comparison.py` recomputes the paired comparison and both figures from `per_sequence.csv`.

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
