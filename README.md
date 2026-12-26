# Aftershock Rate Audit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25127969.svg)](https://doi.org/10.5281/zenodo.25127969)
[![tests](https://github.com/MHKhan50/aftershock-rate-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/aftershock-rate-audit/actions/workflows/tests.yml)

**Question.** After a large earthquake, how well do simple rate models forecast the number of aftershocks in the
following weeks? This repository tests them on every shallow M6.5+ mainshock worldwide from 2000 to 2023, scoring
each model only on days it has not seen.

Version `0.2.0` · Python 3.9+ · numpy, scipy · CPU · data: USGS ComCat (downloaded, not redistributed)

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

### Sensitivity to the aftershock magnitude cut-off

The same 699 mainshocks were re-run with aftershocks of M ≥ 4.0 and M ≥ 5.0 (`results/comcat_m40/`, `results/comcat_m50/`).

| Cut-off | Sequences (3 / 7 / 14 days) | Fitted minus generic, 3 days | 14 days | N-test pass after 3 days, generic vs fitted |
|---|---|---|---|---|
| M ≥ 4.0 | 462 / 490 / 511 | −0.11 [−0.27, +0.02] | +0.10 [−0.00, +0.18] | 52% vs 33% |
| M ≥ 4.5 (main) | 368 / 402 / 423 | −0.26 [−0.45, −0.11] | +0.03 [−0.10, +0.14] | 59% vs 36% |
| M ≥ 5.0 | 202 / 219 / 232 | −0.60 [−0.82, −0.42] | −0.20 [−0.35, −0.09] | 68% vs 44% |

The fewer aftershocks a cut-off leaves to fit, the worse the fitted decay does: at M ≥ 5.0 it loses at every window, while at M ≥ 4.0 it matches the generic decay and is marginally better after two weeks. The generic Omori decay is better calibrated at every cut-off. The fully generic Reasenberg-Jones model over-predicts at M ≥ 4.0 (median observed/expected 0.66, N-test pass 31% after 3 days), as its global productivity is not tuned for that magnitude range.

**In practice:** in the first days after a large earthquake, a generic decay is the safer forecast; a sequence-specific fit should be blended in only as aftershocks accumulate, as operational systems do.

`scripts/paired_comparison.py` recomputes the paired comparison and both figures from `per_sequence.csv`.

## Extended study: a prior-weighted Omori fit and temporal ETAS

`src/aftershock_audit/extended.py` adds two models to the same sequences and held-out days: `omori_map`, an
Omori-Utsu fit pulled towards the generic parameters by a prior, and temporal **ETAS**, which lets every aftershock
trigger its own aftershocks and forecasts by simulation (500 simulated continuations per sequence, magnitudes from a
Gutenberg-Richter law with the b-value estimated from the fitting window). The 699 mainshocks were split into five
shards on Kaggle CPU (`notebooks/aftershock_etas_shard*_cpu.ipynb`, 10 to 39 minutes each) and merged with
`python -m aftershock_audit.extended --merge`. Results: `results/ext/`.

![Information gain over the constant model](results/ext/info_gain_extended.png)

| Fit window | Sequences | Omori fitted | Omori prior-weighted | RJ generic | Temporal ETAS |
|---|---|---|---|---|---|
| days 0-3 | 368 | +17.3 [+14.5, +20.6] | +17.6 [+14.8, +21.2] | +17.4 [+14.7, +20.7] | −25.7 [−43.4, −12.8] |
| days 0-7 | 402 | +10.6 [+8.7, +12.9] | +10.7 [+8.8, +13.2] | +10.5 [+8.7, +12.9] | −28.4 [−46.8, −15.2] |
| days 0-14 | 423 | +6.6 [+5.1, +8.3] | +6.7 [+5.2, +8.3] | +6.5 [+5.1, +8.1] | −20.5 [−34.4, −10.1] |

Information gain over the constant model, nats per test aftershock, with 95% bootstrap intervals over sequences.

**Findings.**
1. **The prior-weighted Omori fit is the best model at every window**, by a small margin over the fitted and generic
   Omori models, and it is the best calibrated: the median observed/expected total is 1.03 to 1.10, against 1.21 to
   1.38 for the unconstrained fit, which under-forecasts.
2. **ETAS fitted to a single short sequence over-forecasts badly.** It still beats the constant model on 303 to 343
   sequences, but it beats the prior-weighted Omori fit on only 50 of 368 (3 days), 74 of 402 (7 days) and 104 of
   423 (14 days). The median sequence sees only 0.35 to 0.40 of the aftershocks ETAS expects, and its simulated 95%
   range contains the observed total in 30%, 42% and 53% of sequences.
3. **The loss is concentrated in explosive simulations.** In 47 to 61 sequences per window some simulated
   continuations hit the 20,000-event cap, and the worst 5% of sequences carry 57% to 85% of ETAS's total
   log-likelihood loss against the prior-weighted Omori fit. Even without capped runs, the median observed/expected
   ratio is only 0.54 to 0.58.

With a few days of data from one sequence, the secondary-triggering parameters of ETAS are poorly determined, and
the simulated mean is pulled up by near-critical branching. Operational ETAS systems avoid this by fitting the
triggering parameters on many past sequences of a region and keeping only the productivity sequence-specific; that
is the natural next step here.

## Limitations
- A global catalogue at M ≥ 4.5 misses many small aftershocks. Completeness is worse in the first hours and in
  poorly instrumented regions.
- Circle searches can include unrelated background events.
- The generic parameters were derived for California and are applied worldwide here on purpose, as a reference.
- ETAS is fitted on each sequence alone, with alpha fixed at 0.8; the results above say nothing about ETAS fitted
  on regional catalogues, as used operationally.
- This is a research audit, not an operational forecast. It must not be used for warnings or safety decisions.

## References
- Utsu, T., Ogata, Y. and Matsu'ura, R. S. (1995). The centenary of the Omori formula for a decay law of aftershock
  activity. *J. Phys. Earth* 43, 1-33.
- Ogata, Y. (1988). Statistical models for earthquake occurrences and residual analysis for point processes.
  *J. Am. Stat. Assoc.* 83, 9-27.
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

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
