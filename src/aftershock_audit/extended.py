"""Extended study: the four rate models of study.py plus a prior-weighted Omori fit and temporal ETAS.

The same mainshocks, aftershocks, fitting windows and held-out days as study.py. ETAS is simulated, so the
mainshocks can be split into shards that run separately and are merged afterwards:

    python -m aftershock_audit.extended --cache data/comcat --out results/ext/shard0 --shard 0 --of 4
    python -m aftershock_audit.extended --merge results/ext/shard0 results/ext/shard1 ... --out results/ext
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .catalog import aftershock_events, radius_km, select_mainshocks
from .etas import forecast as etas_forecast
from .models import daily_counts, forecasts, score
from .study import markdown, summarise

MODELS = ("constant", "omori_fit", "omori_generic", "omori_map", "rj_generic", "etas")


def run(cache, out, shard=0, of=1, days=60, fit_days=(3, 7, 14), min_mag=4.5, min_fit_events=5, n_sims=500):
    cache, out = Path(cache), Path(out); out.mkdir(parents=True, exist_ok=True)
    mains = select_mainshocks(cache)
    mine = [m for i, m in enumerate(mains) if i % of == shard]
    print(f"{len(mains)} mainshocks; shard {shard}/{of}: {len(mine)}", flush=True)
    rows, t0 = [], time.time()
    path = out / "per_sequence.csv"
    for i, m in enumerate(mine, 1):
        t, mag = aftershock_events(cache, m, days, min_mag)
        y = daily_counts(t, days)
        for fd in fit_days:
            if y[:fd].sum() < min_fit_events:
                continue
            fc = forecasts(y, m["mag"], fd, min_mag)
            e = etas_forecast(t, mag, m["mag"], fd, days, min_mag, n_sims=n_sims, seed=i)
            fc["etas"] = e["daily"]
            yt = y[fd:]
            lo, hi = np.quantile(e["totals"], [0.025, 0.975])
            base = {"id": m["id"], "mag": m["mag"], "depth": m["depth"], "place": m["place"], "fit_days": fd,
                    "radius_km": round(radius_km(m["mag"]), 1), "n_fit": int(y[:fd].sum()), "n_test": int(yt.sum()),
                    "omori_p": fc["_omori_params"]["p"], "omori_c": fc["_omori_params"]["c"],
                    "etas_k": e["params"]["k"], "etas_alpha": e["params"]["alpha"], "etas_c": e["params"]["c"],
                    "etas_p": e["params"]["p"], "etas_mu": e["params"]["mu"], "b_value": e["b"],
                    "etas_capped": e["capped"], "etas_total_pass": bool(lo <= yt.sum() <= hi)}
            for name in MODELS:
                rows.append({**base, "model": name, **score(yt, fc[name])})
        if i % 10 == 0 or i == len(mine):
            with path.open("w", newline="") as f:      # save as we go, so a time limit loses little
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            print(f"{i}/{len(mine)} mainshocks, {(time.time() - t0) / 60:.1f} min", flush=True)
    (out / "run.json").write_text(json.dumps({"mainshocks": len(mains), "shard": shard, "of": of, "min_mag": min_mag,
                                              "n_sims": n_sims, "fit_days": list(fit_days)}, indent=1))


def _typed(r):
    for k in ("log_lik", "observed", "expected", "mae", "omori_p", "omori_c", "mag", "etas_p", "etas_alpha"):
        if k in r:
            r[k] = float(r[k])
    for k in ("n_test", "n_fit", "fit_days", "etas_capped"):
        if k in r:
            r[k] = int(r[k])
    for k in ("n_test_pass", "etas_total_pass"):
        if k in r:
            r[k] = r[k] in (True, "True", "true", "1")
    return r


def merge(dirs, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows, n_mains = [], None
    for d in dirs:
        with (Path(d) / "per_sequence.csv").open() as f:
            rows += [_typed(r) for r in csv.DictReader(f)]
        n_mains = json.loads((Path(d) / "run.json").read_text())["mainshocks"] if (Path(d) / "run.json").exists() else n_mains
    with (out / "per_sequence.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    s = summarise(rows, n_mains, models=MODELS)
    for fd, b in s["by_fit_days"].items():
        et = [r for r in rows if r["model"] == "etas" and r["fit_days"] == int(fd)]
        b["etas_simulated_total_pass_share"] = float(np.mean([r["etas_total_pass"] for r in et]))
        b["etas_median_p"] = float(np.median([r["etas_p"] for r in et]))
        b["etas_median_alpha"] = float(np.median([r["etas_alpha"] for r in et]))
        b["etas_capped_sequences"] = int(sum(r["etas_capped"] > 0 for r in et))
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    (out / "summary.md").write_text(markdown(s)); print(markdown(s))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="data/comcat"); ap.add_argument("--out", default="results/ext")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--min-mag", type=float, default=4.5); ap.add_argument("--n-sims", type=int, default=500)
    ap.add_argument("--max-mainshocks", type=int, default=None, help="smoke test: only the first N of this shard")
    ap.add_argument("--merge", nargs="+", default=None, help="shard folders to merge into --out")
    a = ap.parse_args(argv)
    if a.merge:
        merge(a.merge, a.out)
        return
    if a.max_mainshocks:
        import aftershock_audit.extended as me
        sel = me.select_mainshocks
        me.select_mainshocks = lambda cache: sel(cache)[: a.max_mainshocks * a.of]
    run(a.cache, a.out, a.shard, a.of, min_mag=a.min_mag, n_sims=a.n_sims)


if __name__ == "__main__":
    main()
