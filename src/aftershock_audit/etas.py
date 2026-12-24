"""Temporal ETAS for one aftershock sequence: fit on the first days, forecast the rest by simulation.

Rate at time t (days after the mainshock):

    lambda(t) = mu + K0 (t + c)^-p + sum_{0 < t_i < t} k 10^(alpha (m_i - Mc)) (t - t_i + c)^-p

The mainshock has its own productivity K0, as in the Omori models, because catalogues miss many of its earliest
aftershocks and a single magnitude law fitted to one sequence then trades K0 against alpha. Secondary triggering by
the aftershocks follows the usual ETAS magnitude law with alpha fixed (default 0.8 in log10 units, a typical value
for global sequences). The parameters mu, K0, k, c and p are fitted by maximum likelihood on the events in [0, F].

The forecast for (F, T] is the mean of many simulated continuations: direct aftershocks of the mainshock and of every
observed aftershock, background events, and every later generation, with magnitudes from a Gutenberg-Richter law
truncated at M 9.0 whose b-value is estimated from the fitting window (Aki's estimator). Unlike the Omori models,
ETAS lets a large aftershock start its own burst.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.optimize import minimize

from .models import omori_integral

LN10 = np.log(10.0)
ALPHA = 0.8
M_MAX = 9.0
MAX_EVENTS = 20_000          # per simulation; a run past this is truncated and counted as capped
CHUNK = 1000                 # events per block when summing the triggering kernel (bounded memory)
# bounds on (log mu, log K0, log k, log c, p)
BOUNDS = [(np.log(1e-6), np.log(1.0)), (np.log(1e-3), np.log(1e4)), (np.log(1e-6), np.log(10.0)),
          (np.log(1e-4), np.log(1.0)), (0.6, 2.0)]


def b_value(mags: np.ndarray, mc: float, dm: float = 0.1) -> float:
    """Aki (1965) maximum-likelihood b-value with Utsu's correction for binned magnitudes; 1.0 if too few events."""
    m = mags[mags >= mc - 1e-9]
    if len(m) < 10 or m.mean() - (mc - dm / 2) <= 0:
        return 1.0
    return float(np.clip(np.log10(np.e) / (m.mean() - (mc - dm / 2)), 0.6, 1.5))


def _unpack(x):
    return np.exp(x[0]), np.exp(x[1]), np.exp(x[2]), np.exp(x[3]), x[4]


def neg_log_lik(x, t, m, F, mc, alpha=ALPHA):
    """t, m: aftershock times in (0, F] and magnitudes, sorted by time (mainshock not included)."""
    mu, k0, k, c, p = _unpack(x)
    prod = k * np.exp(alpha * LN10 * (m - mc))
    lam = mu + k0 * (t + c) ** (-p)
    for s in range(0, len(t), CHUNK):                        # triggering by earlier aftershocks, block by block
        tj = t[s:s + CHUNK]
        prev = t[: s + len(tj)]
        dt = tj[:, None] - prev[None, :]
        w = np.where(dt > 0, (np.maximum(dt, 0) + c) ** (-p), 0.0)
        lam[s:s + len(tj)] += w @ prod[: len(prev)]
    integral = mu * F + k0 * omori_integral(0.0, F, c, p) + np.sum(prod * omori_integral(0.0, F - t, c, p))
    return -(np.sum(np.log(lam)) - integral)


def fit(t: np.ndarray, m: np.ndarray, F: float, mc: float, alpha: float = ALPHA, starts: int = 4, seed: int = 0) -> Dict:
    """Maximum likelihood on aftershocks in (0, F]."""
    keep = t <= F
    t, m = t[keep], m[keep]
    rng = np.random.default_rng(seed)
    x0s = [np.array([np.log(1e-3), np.log(max(len(t), 1) / 5), np.log(0.01), np.log(0.05), 1.1])]
    x0s += [np.array([rng.uniform(*b) for b in BOUNDS]) for _ in range(starts - 1)]
    best = None
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for x0 in x0s:
            r = minimize(neg_log_lik, x0, args=(t, m, F, mc, alpha), method="L-BFGS-B", bounds=BOUNDS)
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
    mu, k0, k, c, p = _unpack(best.x)
    return {"mu": mu, "k0": k0, "k": k, "alpha": alpha, "c": c, "p": p, "neg_ll": float(best.fun)}


def _omori_offsets(rng, n, a, b, c, p):
    """n waiting times s in [a, b] with density proportional to (s + c)^-p."""
    u = rng.random(n)
    if abs(p - 1.0) < 1e-9:
        return (a + c) * np.exp(u * np.log((b + c) / (a + c))) - c
    lo, hi = (a + c) ** (1 - p), (b + c) ** (1 - p)
    return (lo + u * (hi - lo)) ** (1 / (1 - p)) - c


def gr_magnitudes(rng, n, mc, b, m_max=M_MAX):
    """Gutenberg-Richter magnitudes above mc, truncated at m_max."""
    u = rng.random(n)
    return mc - np.log10(1 - u * (1 - 10 ** (-b * (m_max - mc)))) / b


def simulate(params: Dict, t: np.ndarray, m: np.ndarray, F: float, T: float, mc: float, b: float,
             n_sims: int = 500, seed: int = 0):
    """Simulated aftershock times in (F, T] given the mainshock (at 0) and the observed aftershocks up to F.
    Returns (list of arrays, number of simulations truncated at MAX_EVENTS)."""
    rng = np.random.default_rng(seed)
    mu, k0, k, alpha, c, p = (params[x] for x in ("mu", "k0", "k", "alpha", "c", "p"))
    hist = t <= F
    t, m = t[hist], m[hist]
    src_t = np.r_[0.0, t]
    src_exp = np.r_[k0 * omori_integral(F, T, c, p),
                    k * np.exp(alpha * LN10 * (m - mc)) * omori_integral(F - t, T - t, c, p)]
    sims, capped = [], 0
    for _ in range(n_sims):
        gen = [rng.uniform(F, T, rng.poisson(mu * (T - F)))]
        counts = rng.poisson(src_exp)
        for i in np.nonzero(counts)[0]:
            gen.append(src_t[i] + _omori_offsets(rng, counts[i], F - src_t[i], T - src_t[i], c, p))
        g = np.concatenate(gen)
        times, total = [], 0
        while g.size:
            if total + g.size > MAX_EVENTS:            # explosive parameters: truncate, never exhaust memory
                times.append(g[: MAX_EVENTS - total]); capped += 1
                break
            times.append(g); total += g.size
            mg = gr_magnitudes(rng, g.size, mc, b)
            n_kids = rng.poisson(k * np.exp(alpha * LN10 * (mg - mc)) * omori_integral(0.0, T - g, c, p))
            idx = np.nonzero(n_kids)[0]
            g = (np.concatenate([g[i] + _omori_offsets(rng, n_kids[i], 0.0, T - g[i], c, p) for i in idx])
                 if idx.size else np.empty(0))
        sims.append(np.concatenate(times) if times else np.empty(0))
    return sims, capped


def forecast(t: np.ndarray, m: np.ndarray, main_mag: float, F: int, T: int, mc: float, n_sims: int = 500,
             seed: int = 0, alpha: float = ALPHA) -> Dict:
    """Expected daily counts for days F..T-1 and the simulated distribution of the total.

    t, m: aftershock times (days) and magnitudes, without the mainshock."""
    prm = fit(t, m, F, mc, alpha=alpha, seed=seed)
    b = b_value(m[t <= F], mc)
    sims, capped = simulate(prm, t, m, F, T, mc, b, n_sims=n_sims, seed=seed)
    bins = np.arange(F, T + 1)
    daily = np.mean([np.histogram(s, bins=bins)[0] for s in sims], axis=0)
    totals = np.array([s.size for s in sims])
    return {"daily": np.maximum(daily, 1e-9), "totals": totals, "params": prm, "b": b, "capped": capped}
