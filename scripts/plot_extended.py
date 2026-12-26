"""Figure for the extended study: information gain over the constant model, by model and fitting window."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/ext")
s = json.loads((out / "summary.json").read_text())["by_fit_days"]
models = [("omori_fit", "Omori, fitted", "#1f5fbf"), ("omori_map", "Omori, prior-weighted", "#7fcf7f"),
          ("rj_generic", "Reasenberg-Jones generic", "#f2c200"), ("etas", "Temporal ETAS", "#d62828")]
fds = sorted(s, key=int)
fig, ax = plt.subplots(figsize=(8.5, 4.4))
w = 0.2
for k, (m, label, c) in enumerate(models):
    v = np.array([s[f]["models"][m]["info_gain_per_event"] for f in fds])
    lo = np.array([s[f]["models"][m]["ci95"][0] for f in fds])
    hi = np.array([s[f]["models"][m]["ci95"][1] for f in fds])
    x = np.arange(len(fds)) + (k - 1.5) * w
    ax.bar(x, v, w - 0.03, color=c, label=label)
    ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#333", lw=1, capsize=2)
ax.axhline(0, color="#333", lw=0.8)
ax.set_xticks(range(len(fds)), [f"fit on days 0-{f}" for f in fds])
ax.set_ylabel("Information gain over constant\n(nats per test aftershock, 95% CI)")
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.grid(axis="y", color="#ddd", lw=0.6); ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(out / "info_gain_extended.png", dpi=160)
print("saved", out / "info_gain_extended.png")
