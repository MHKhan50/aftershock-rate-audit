"""Rate models for daily aftershock counts and their held-out scores.

Every model is fitted on the first `fit_days` days only and forecasts the daily counts of the following days.

  constant      the mean daily count of the fitting window (a stationary Poisson process)
  omori_fit     Omori-Utsu rate K (t + c)^-p with K, c and p fitted to the fitting window by Poisson likelihood
  omori_generic Omori-Utsu with p and c fixed at generic values (p = 1.08, c = 0.05 days; Reasenberg and Jones,
                1989) and only the productivity K fitted to the fitting window
  omori_map     Omori-Utsu with c and p drawn towards the generic values by priors (p ~ N(1.08, 0.25),
                log10 c ~ N(log10 0.05, 0.75)): a sequence-specific fit that leans on the generic decay when the
                sequence has few aftershocks and on its own data when it has many
  rj_generic    Reasenberg-Jones with all parameters generic (a = -1.67, b = 0.91, p = 1.08, c = 0.05): uses the
                mainshock magnitude only, no aftershock data
The expected count in a day [t1, t2] is the integral of the rate, so the first hours are handled exactly."""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.special import gammaln

GENERIC = {"a": -1.67, "b": 0.91, "p": 1.08, "c": 0.05}
C_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
P_GRID = tuple(np.round(np.arange(0.6, 1.81, 0.05), 2))


def omori_integral(t1, t2, c, p):
    """Integral of (t + c)^-p from t1 to t2."""
    t1, t2 = np.asarray(t1, float), np.asarray(t2, float)
    if abs(p - 1.0) < 1e-9:
        return np.log((t2 + c) / (t1 + c))
    return ((t2 + c) ** (1 - p) - (t1 + c) ** (1 - p)) / (1 - p)


def daily_counts(times: np.ndarray, days: int) -> np.ndarray:
    return np.histogram(times, bins=np.arange(days + 1))[0].astype(float)


def poisson_ll(y, mu) -> float:
    mu = np.maximum(np.asarray(mu, float), 1e-12)
    return float(np.sum(y * np.log(mu) - mu - gammaln(np.asarray(y) + 1)))


def fit_omori(y_fit: np.ndarray, c_grid=C_GRID, p_grid=P_GRID) -> Dict:
    """Profile likelihood over (c, p); K is the closed-form maximum (observed total / integral)."""
    d = np.arange(len(y_fit)); best = None
    for c in c_grid:
        for p in p_grid:
            g = omori_integral(d, d + 1, c, p)
            k = max(y_fit.sum(), 1e-9) / g.sum()
            ll = poisson_ll(y_fit, k * g)
            if best is None or ll > best[0]:
                best = (ll, k, c, p)
    return {"k": best[1], "c": best[2], "p": float(best[3])}


P_PRIOR = (1.08, 0.25)
LOGC_PRIOR = (np.log10(0.05), 0.75)
C_FINE = tuple(np.round(10 ** np.arange(-3, 0.01, 0.1), 5))


def fit_omori_map(y_fit: np.ndarray, c_grid=C_FINE, p_grid=P_GRID) -> Dict:
    """Maximum a posteriori (c, p) with Gaussian priors centred on the generic decay; K is profiled out."""
    d = np.arange(len(y_fit)); best = None
    for c in c_grid:
        for p in p_grid:
            g = omori_integral(d, d + 1, c, p)
            k = max(y_fit.sum(), 1e-9) / g.sum()
            lp = (poisson_ll(y_fit, k * g) - 0.5 * ((p - P_PRIOR[0]) / P_PRIOR[1]) ** 2
                  - 0.5 * ((np.log10(c) - LOGC_PRIOR[0]) / LOGC_PRIOR[1]) ** 2)
            if best is None or lp > best[0]:
                best = (lp, k, c, p)
    return {"k": best[1], "c": float(best[2]), "p": float(best[3])}


def forecasts(y: np.ndarray, mag: float, fit_days: int, min_mag: float) -> Dict[str, np.ndarray]:
    days = len(y); d = np.arange(fit_days, days); yf = y[:fit_days]
    out = {"constant": np.full(len(d), max(yf.mean(), 1e-9))}
    f = fit_omori(yf)
    out["omori_fit"] = f["k"] * omori_integral(d, d + 1, f["c"], f["p"])
    g = GENERIC
    gi = omori_integral(np.arange(fit_days), np.arange(fit_days) + 1, g["c"], g["p"]).sum()
    k_gen = max(yf.sum(), 1e-9) / gi
    out["omori_generic"] = k_gen * omori_integral(d, d + 1, g["c"], g["p"])
    k_rj = 10 ** (g["a"] + g["b"] * (mag - min_mag))
    out["rj_generic"] = k_rj * omori_integral(d, d + 1, g["c"], g["p"])
    fm = fit_omori_map(yf)
    out["omori_map"] = fm["k"] * omori_integral(d, d + 1, fm["c"], fm["p"])
    out["_omori_params"] = f
    return out


def score(y_test: np.ndarray, mu: np.ndarray) -> Dict:
    from scipy.stats import poisson
    n, m = float(y_test.sum()), float(mu.sum())
    lo, hi = poisson.ppf(0.025, m), poisson.ppf(0.975, m)
    return {"log_lik": poisson_ll(y_test, mu), "observed": n, "expected": m,
            "n_test_pass": bool(lo <= n <= hi), "mae": float(np.mean(np.abs(mu - y_test)))}
