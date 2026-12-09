"""Paired comparison of the sequence-specific Omori fit with generic parameters, and the figures, from per_sequence.csv."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

B, Y, R, G = "#1F4E9C", "#E3A800", "#C8102E", "#5FA65A"
src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/comcat_m65")
d = pd.read_csv(src / "per_sequence.csv")
rng = np.random.default_rng(0); out = {}; rows = []
BINS = [0, 10, 30, 100, 1e9]; LAB = ["<10", "10-29", "30-99", "100+"]
for fd in sorted(d.fit_days.unique()):
    w = d[d.fit_days == fd].pivot_table(index="id", columns="model", values="log_lik")
    n = d[(d.fit_days == fd) & (d.model == "omori_fit")].set_index("id")[["n_test", "n_fit"]]
    w = w.join(n); diff = w.omori_fit - w.omori_generic
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(w), len(w)); boot.append(diff.iloc[i].sum() / w.n_test.iloc[i].sum())
    out[str(fd)] = {"fit_minus_generic_per_event": float(diff.sum() / w.n_test.sum()),
                    "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                    "fit_better": int((diff > 0).sum()), "sequences": int(len(w)), "by_early_events": {}}
    w["bin"] = pd.cut(w.n_fit, BINS, right=False, labels=LAB)
    for bn, g in w.groupby("bin", observed=True):
        dd = g.omori_fit - g.omori_generic; v = float(dd.sum() / g.n_test.sum())
        out[str(fd)]["by_early_events"][bn] = {"sequences": int(len(g)), "per_event": v, "fit_better_share": float((dd > 0).mean())}
        rows.append((fd, bn, v, len(g)))
(src / "paired_fit_vs_generic.json").write_text(json.dumps(out, indent=1))

fig, ax = plt.subplots(figsize=(6.2, 3.4)); x = np.arange(len(LAB)); w_ = 0.26
for k, (fd, col) in enumerate([(3, R), (7, Y), (14, B)]):
    v = [next(r[2] for r in rows if r[0] == fd and r[1] == b) for b in LAB]
    ax.bar(x + (k - 1) * w_, v, w_, color=col, label=f"fitted on the first {fd} days")
ax.axhline(0, color="#444", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(LAB)
ax.set_xlabel("Aftershocks recorded in the fitting window"); ax.set_ylabel("Fitted minus generic\n(log-likelihood per aftershock)")
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(src / "fit_vs_generic.png", dpi=160); plt.close(fig)

S = json.loads((src / "summary.json").read_text())["by_fit_days"]
fig, ax = plt.subplots(figsize=(5.6, 3.2)); fds = ["3", "7", "14"]; x = np.arange(3); w_ = 0.26
for k, (m, col, lab) in enumerate([("omori_fit", R, "Omori fitted to the sequence"), ("omori_generic", B, "Omori, generic parameters"),
                                   ("rj_generic", G, "Reasenberg-Jones, generic")]):
    ax.bar(x + (k - 1) * w_, [S[f]["models"][m]["n_test_pass_share"] for f in fds], w_, color=col, label=lab)
ax.set_xticks(x); ax.set_xticklabels([f"first {f} days" for f in fds]); ax.set_ylim(0, 1)
ax.set_ylabel("Share of sequences passing\nthe count (N) test"); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(src / "n_test_pass.png", dpi=160); plt.close(fig)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by_early_events"} for k, v in out.items()}, indent=1))
