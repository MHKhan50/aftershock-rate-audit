"""The multi-sequence study: every selected mainshock, every model, held-out days only.

For each sequence the information gain of a model over the constant rate is (LL_model - LL_constant) / N_test,
in nats per test-period aftershock (sequences with no test aftershocks contribute the log-likelihood difference
only to the totals). Results are summarised over sequences with a bootstrap over sequences."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .catalog import aftershocks, radius_km, select_mainshocks
from .models import daily_counts, forecasts, score

MODELS = ("constant", "omori_fit", "omori_generic", "rj_generic")


def run(cache: str, out: str, days: int = 60, fit_days=(3, 7, 14), min_mag: float = 4.5, min_fit_events: int = 5):
    cache, out = Path(cache), Path(out); out.mkdir(parents=True, exist_ok=True)
    mains = select_mainshocks(cache)
    rows = []
    for i, m in enumerate(mains, 1):
        t = aftershocks(cache, m, days, min_mag)
        y = daily_counts(t, days)
        for fd in fit_days:
            if y[:fd].sum() < min_fit_events:
                continue
            fc = forecasts(y, m["mag"], fd, min_mag)
            yt = y[fd:]
            base = {"id": m["id"], "mag": m["mag"], "depth": m["depth"], "place": m["place"], "fit_days": fd,
                    "radius_km": round(radius_km(m["mag"]), 1), "n_fit": int(y[:fd].sum()), "n_test": int(yt.sum()),
                    "omori_p": fc["_omori_params"]["p"], "omori_c": fc["_omori_params"]["c"]}
            for name in MODELS:
                s = score(yt, fc[name])
                rows.append({**base, "model": name, **s})
        if i % 20 == 0:
            print(f"{i}/{len(mains)} mainshocks", flush=True)
    with (out / "per_sequence.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = summarise(rows, len(mains))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "summary.md").write_text(markdown(summary)); print(markdown(summary))
    return summary


def summarise(rows, n_mains, n_boot=2000, seed=0, models=MODELS):
    rng = np.random.default_rng(seed); res = {"mainshocks_selected": n_mains, "by_fit_days": {}}
    for fd in sorted({r["fit_days"] for r in rows}):
        seqs = sorted({r["id"] for r in rows if r["fit_days"] == fd})
        get = {(r["id"], r["model"]): r for r in rows if r["fit_days"] == fd}
        n_test = np.array([get[(s, "constant")]["n_test"] for s in seqs], float)
        ll = {m: np.array([get[(s, m)]["log_lik"] for s in seqs]) for m in models}
        block = {"sequences": len(seqs), "test_aftershocks": int(n_test.sum()), "models": {}}
        for m in models:
            d = ll[m] - ll["constant"]
            ig = d.sum() / n_test.sum()
            boots = [(d[ix].sum() / n_test[ix].sum()) for ix in (rng.integers(0, len(seqs), len(seqs)) for _ in range(n_boot))]
            block["models"][m] = {
                "info_gain_per_event": float(ig), "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                "sequences_better_than_constant": int((d > 0).sum()),
                "n_test_pass_share": float(np.mean([get[(s, m)]["n_test_pass"] for s in seqs])),
                "median_observed_over_expected": float(np.median([get[(s, m)]["observed"] / max(get[(s, m)]["expected"], 1e-9) for s in seqs]))}
        block["omori_fit_p_median"] = float(np.median([get[(s, "omori_fit")]["omori_p"] for s in seqs]))
        res["by_fit_days"][str(fd)] = block
    return res


def markdown(s):
    L = [f"Mainshocks selected: {s['mainshocks_selected']}.", ""]
    for fd, b in s["by_fit_days"].items():
        L += [f"**Fit on days 0-{fd}, forecast days {fd}-60**: {b['sequences']} sequences, {b['test_aftershocks']} test aftershocks; "
              f"median fitted p = {b['omori_fit_p_median']:.2f}", "",
              "| Model | Information gain over constant (nats/event) [95% CI] | Sequences better | N-test pass | Median observed/expected |",
              "|---|---|---|---|---|"]
        for m, v in b["models"].items():
            L.append(f"| {m} | {v['info_gain_per_event']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | "
                     f"{v['sequences_better_than_constant']} of {b['sequences']} | {v['n_test_pass_share']:.2f} | "
                     f"{v['median_observed_over_expected']:.2f} |")
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="data/comcat"); ap.add_argument("--out", default="results")
    ap.add_argument("--days", type=int, default=60); ap.add_argument("--min-mag", type=float, default=4.5)
    a = ap.parse_args(argv)
    run(a.cache, a.out, a.days, min_mag=a.min_mag)


if __name__ == "__main__":
    main()
