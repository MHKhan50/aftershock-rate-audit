import numpy as np

from aftershock_audit.catalog import haversine_km, radius_km
from aftershock_audit.models import daily_counts, fit_omori, forecasts, omori_integral, poisson_ll, score
from aftershock_audit.study import summarise


def simulate(k=40.0, c=0.05, p=1.1, days=60, seed=0):
    rng = np.random.default_rng(seed); d = np.arange(days)
    return rng.poisson(k * omori_integral(d, d + 1, c, p)).astype(float)


def test_integral_matches_numeric():
    x = np.linspace(2, 3, 200001); num = np.trapezoid((x + 0.1) ** -1.2, x) if hasattr(np, "trapezoid") else np.trapz((x + 0.1) ** -1.2, x)
    assert abs(omori_integral(2, 3, 0.1, 1.2) - num) < 1e-6
    assert abs(omori_integral(0, 1, 0.1, 1.0) - np.log(1.1 / 0.1)) < 1e-12


def test_fit_recovers_decay_and_beats_constant():
    y = simulate(k=200, p=1.1)
    f = fit_omori(y[:7]); assert 0.8 <= f["p"] <= 1.4
    fc = forecasts(y, 7.0, 7, 4.5)
    assert score(y[7:], fc["omori_fit"])["log_lik"] > score(y[7:], fc["constant"])["log_lik"]


def test_constant_rate_data_favour_constant():
    rng = np.random.default_rng(1); y = rng.poisson(3.0, 60).astype(float)
    fc = forecasts(y, 7.0, 14, 4.5)
    assert poisson_ll(y[14:], fc["constant"]) >= poisson_ll(y[14:], fc["omori_generic"])


def test_geometry_and_counts():
    assert radius_km(6.5) == 50.0 and radius_km(8.0) > 300
    assert abs(haversine_km(0, 0, 0, 1) - 111.19) < 0.1
    assert daily_counts(np.array([0.1, 0.9, 1.5, 59.9]), 60)[[0, 1, 59]].tolist() == [2, 1, 1]


def test_summary_counts_sequences():
    rows = []
    for s in ("a", "b"):
        for m, ll in (("constant", -10), ("omori_fit", -8), ("omori_generic", -9), ("rj_generic", -12)):
            rows.append({"id": s, "fit_days": 7, "model": m, "log_lik": ll, "n_test": 5, "observed": 5, "expected": 5,
                         "n_test_pass": True, "omori_p": 1.0})
    out = summarise(rows, 2, n_boot=50)["by_fit_days"]["7"]
    assert out["models"]["omori_fit"]["sequences_better_than_constant"] == 2
    assert abs(out["models"]["omori_fit"]["info_gain_per_event"] - 0.4) < 1e-9
