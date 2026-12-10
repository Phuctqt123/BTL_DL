"""Paired bootstrap comparison of two result files on the same split.

    python compare.py results/test/A.json results/test/B.json [--n 1000]

Resamples examples within every task (paired: same resample for both methods), recomputes
each task metric and the 8-task FusionBench average, and reports the mean difference B-A
with a 95% percentile interval and P(B > A).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.data import TASKS, TEMPLATES, load_split, make_splits  # noqa: E402


def _metric(task, preds, gold):
    if TEMPLATES[task]["type"] == "cls":
        return float(np.mean(preds == gold)) * 100
    p = np.array([_f(x) for x in preds]); g = np.array([_f(x) for x in gold])
    if np.std(p) == 0:
        return 0.0
    r = spearmanr(p, g)[0]
    return 0.0 if np.isnan(r) else r * 100


def _f(s):
    try:
        return float(str(s).strip())
    except Exception:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    A, B = json.loads(Path(args.a).read_text()), json.loads(Path(args.b).read_text())
    split = A["_config"]["split"]
    data = load_split(split, make_splits(Path(__file__).resolve().parent / "splits.json"))
    rng = np.random.default_rng(0)
    diffs = np.zeros(args.n)
    per_task = {}
    for t in TASKS:
        ids = [str(i) for i in data[t]["ids"]]
        gold = np.array(data[t]["targets"], dtype=object)
        pa = np.array([A[t]["preds"][i] for i in ids], dtype=object)
        pb = np.array([B[t]["preds"][i] for i in ids], dtype=object)
        n = len(ids)
        d = np.zeros(args.n)
        for k in range(args.n):
            idx = rng.integers(0, n, n)
            d[k] = _metric(t, pb[idx], gold[idx]) - _metric(t, pa[idx], gold[idx])
        per_task[t] = d
        diffs += d / len(TASKS)
    point = B["_summary"]["fb_avg"] - A["_summary"]["fb_avg"]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"{Path(args.b).stem} - {Path(args.a).stem} on {split}: FB diff {point:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  P(B>A)={np.mean(diffs > 0):.3f}")
    for t in TASKS:
        lo, hi = np.percentile(per_task[t], [2.5, 97.5])
        print(f"   {t:5s} {B[t]['primary'] - A[t]['primary']:+6.2f}  [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
