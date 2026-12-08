"""Regenerate the three report figures from the adapters and the stored results.

    python scripts/make_figures.py
Writes report/figures/{energy_init,per_task_delta,beta_sweep}.pdf
"""

import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import adapters as adp  # noqa: E402
from src.data import TASKS  # noqa: E402

OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "serif"})

# 1) share of each task vector's energy inside row(A_0)
ADP = adp.load_adapters()
A0 = adp.estimate_A0(ADP, "exact")
frac = {t: [] for t in TASKS}
for t in TASKS:
    for l, e in ADP[t].items():
        tau = e["B"] @ e["A"]
        Q, _ = np.linalg.qr(A0[l].T)
        frac[t].append(np.linalg.norm(tau @ Q) ** 2 / np.linalg.norm(tau) ** 2)
print("mean energy in row(A0):", np.mean(np.concatenate(list(frac.values()))))
fig, ax = plt.subplots(figsize=(3.4, 2.1))
ax.boxplot([frac[t] for t in TASKS], tick_labels=[t.upper() for t in TASKS], showfliers=False)
ax.set_ylabel(r"energy of $\tau_i$ in row$(A_0)$"); ax.set_ylim(0, 1); ax.tick_params(axis="x", labelsize=7)
ax.axhline(16 / 768, ls=":", c="gray", lw=0.8)
ax.text(0.6, 0.05, "random 16-dim subspace (2%)", fontsize=6, color="gray")
fig.tight_layout(); fig.savefig(OUT / "energy_init.pdf")

# 2) per-task difference to SWUDI-A with bootstrap intervals (from logs/bootstrap.txt)
blocks, cur = [], None
for line in (ROOT / "logs" / "bootstrap.txt").read_text(encoding="utf-8").splitlines():
    if "FB diff" in line:
        cur = {"header": line, "tasks": {}}; blocks.append(cur)
        continue
    m = re.match(r"\s+(\w+)\s+([+-][\d.]+)\s+\[([+-][\d.]+), ([+-][\d.]+)\]", line)
    if m and cur is not None:
        cur["tasks"][m.group(1)] = tuple(float(m.group(i)) for i in (2, 3, 4))
full_vs_swudi = [b for b in blocks if "- swudi_a on full" in b["header"]]
base, large = full_vs_swudi[0]["tasks"], full_vs_swudi[1]["tasks"]
fig, ax = plt.subplots(figsize=(4.8, 2.2)); x = np.arange(8); w = 0.38
for off, d, lab, c in [(-w / 2, base, "Flan-T5-base", "#3b6ea8"), (w / 2, large, "Flan-T5-large", "#c8553d")]:
    m = np.array([d[t][0] for t in TASKS])
    lo = m - np.array([d[t][1] for t in TASKS]); hi = np.array([d[t][2] for t in TASKS]) - m
    ax.bar(x + off, m, w, yerr=[lo, hi], capsize=2, label=lab, color=c, error_kw={"lw": 0.7})
ax.axhline(0, c="k", lw=0.6); ax.set_xticks(x); ax.set_xticklabels([t.upper() for t in TASKS], fontsize=7)
ax.set_ylabel(r"$\Delta$ vs. SWUDI-A (points)"); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "per_task_delta.pdf")

# 3) dev average vs beta
dev = lambda tag: json.loads((ROOT / "results" / "dev" / f"{tag}.json").read_text())["_summary"]["fb_avg"]
betas = [0, 0.25, 0.5, 0.75, 1.0]
tags = ["swudi_a_initmean", "icw_mix0.25_exact_initmean", "icw_mix0.5_exact_initmean",
        "icw_mix0.75_exact_initmean", "icw_tau_exact_initmean"]
fig, ax = plt.subplots(figsize=(2.6, 1.9)); ax.plot(betas, [dev(t) for t in tags], "o-", c="#3b6ea8", ms=4)
ref = dev("swudi_a"); ax.axhline(ref, ls="--", c="gray", lw=0.8); ax.text(0.02, ref + 0.05, "SWUDI-A", fontsize=7, color="gray")
ax.set_xlabel(r"$\beta$ (weight of init-corrected proxy)"); ax.set_ylabel("dev avg.")
fig.tight_layout(); fig.savefig(OUT / "beta_sweep.pdf")
print("saved to", OUT)
