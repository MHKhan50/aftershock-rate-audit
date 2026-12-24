import numpy as np

from aftershock_audit.etas import b_value, fit, forecast, gr_magnitudes, simulate
from aftershock_audit.models import fit_omori_map

TRUE = {"mu": 0.01, "k0": 30.0, "k": 0.02, "alpha": 0.8, "c": 0.03, "p": 1.1}   # aftershock branching ratio about 0.76


def synthetic(seed=0, main=7.2, mc=4.5, T=60, b=1.0):
    """One ETAS sequence from the true parameters, magnitudes from Gutenberg-Richter."""
    rng = np.random.default_rng(seed)
    prm = dict(TRUE, k0=TRUE["k0"] * 10 ** (main - 7.2))
    sims, _ = simulate(prm, np.empty(0), np.empty(0), 0.0, T, mc, b, n_sims=1, seed=seed)
    t = np.sort(sims[0])
    m = np.round(gr_magnitudes(rng, t.size, mc - 0.05, b), 1)
    return t, np.maximum(m, mc)


def test_b_value_recovers_gutenberg_richter():
    rng = np.random.default_rng(3)
    m = np.round(4.5 - np.log10(rng.random(5000)) / 1.0 - 0.05, 1)
    m = m[m >= 4.5]
    assert abs(b_value(m, 4.5) - 1.0) < 0.08


def test_fit_recovers_parameters_on_long_sequences():
    ps, alphas = [], []
    for s in range(8):
        t, m = synthetic(seed=s, main=7.6)
        if t.size < 80:
            continue
        f = fit(t, m, 60.0, 4.5, seed=s)
        ps.append(f["p"]); alphas.append(f["k"])
    assert len(ps) >= 3
    assert 0.95 < np.median(ps) < 1.3
    assert 0.002 < np.median(alphas) < 0.1


def test_forecast_mean_matches_truth_in_expectation():
    errs = []
    for s in range(6):
        t, m = synthetic(seed=10 + s)
        if (t <= 7).sum() < 20:
            continue
        fc = forecast(t, m, 7.2, 7, 60, 4.5, n_sims=200, seed=s)
        obs = (t > 7).sum()
        assert fc["daily"].shape == (53,) and np.all(fc["daily"] > 0)
        errs.append(np.log((fc["daily"].sum() + 1) / (obs + 1)))
    assert len(errs) >= 3
    assert abs(np.median(errs)) < 0.7          # forecast totals within a factor of 2 of what happened


def test_explosive_parameters_are_capped():
    hot = {"mu": 0.01, "k0": 50.0, "k": 0.5, "alpha": 1.4, "c": 0.03, "p": 0.9}
    sims, capped = simulate(hot, np.empty(0), np.empty(0), 0.0, 60.0, 4.5, 1.0, n_sims=3, seed=0)
    assert capped >= 1 and max(s.size for s in sims) <= 20_000


def test_simulation_is_reproducible_and_bounded():
    a, _ = simulate(TRUE, np.empty(0), np.empty(0), 0.0, 60.0, 4.5, 1.0, n_sims=5, seed=1)
    b, _ = simulate(TRUE, np.empty(0), np.empty(0), 0.0, 60.0, 4.5, 1.0, n_sims=5, seed=1)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert all(((x > 0) & (x <= 60)).all() for x in a)


def test_map_fit_leans_on_prior_with_few_events():
    y = np.array([3.0, 1.0, 1.0])
    f = fit_omori_map(y)
    assert abs(f["p"] - 1.08) < 0.25
