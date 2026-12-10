"""Run a list of merge+eval jobs locally (same logic as the Kaggle runner).

    python run_jobs.py kaggle/jobs/jobs_dev1.json [--batch-size 64]
Each job: {"tag", "method", "kw", "split"(dev|test|full), "a0"(mean|exact), "lines":[a,b],
           "scale", "blend":[{method, kw, w}, ...]}
Results -> <out-dir>/<split>/<tag>.json (default out-dir: results); summary lines go to results/log.txt
Jobs whose result file already exists are skipped (resume-safe).
The exact LoRA initialisation A_0 is recovered by seed-42 replay (src/adapters.py).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import adapters as adp  # noqa: E402
from src.data import TASKS, load_split, make_splits  # noqa: E402
from src.methods import merge_all  # noqa: E402

LOGF = ROOT / "results" / "log.txt"


def log(s):
    print(s, flush=True)
    LOGF.parent.mkdir(parents=True, exist_ok=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def block_index(layer):
    m = re.search(r"\.block\.(\d+)\.", layer)
    return int(m.group(1)) if m else 0


def depth_factor(layer, a, b, last_block):
    """LiNeS-style scale: a at the first block, b at the last block of the stack."""
    return a + (b - a) * block_index(layer) / max(last_block, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--base-model", default="google/flan-t5-base")
    ap.add_argument("--adapter-tpl", default=adp.DEFAULT_TPL)
    ap.add_argument("--out-dir", default="results",
                    help="results folder, e.g. results_large for Flan-T5-large (existing files are skipped)")
    args = ap.parse_args()
    jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))

    from src.evaluate import Evaluator, summarize
    ADP = adp.load_adapters(tpl=args.adapter_tpl)
    LAYERS = sorted(ADP[TASKS[0]])
    LAST_BLOCK = max(block_index(l) for l in LAYERS)  # 11 for Flan-T5-base, 23 for Flan-T5-large
    A0 ={"mean": adp.estimate_A0(ADP, "mean"), "exact": adp.estimate_A0(ADP, "exact")}
    splits = make_splits(ROOT / "splits.json")
    ev = Evaluator(batch_size=args.batch_size, base_model=args.base_model)
    data_cache = {}

    def build(job, pool=None):
        # pool: the adapters to merge (all 8 tasks, or job["tasks"] for subset experiments)
        pool = pool or {t: ADP[t] for t in job.get("tasks", TASKS)}
        if job.get("blend"):
            parts = [(build(p, pool), p.get("w", 1.0 / len(job["blend"]))) for p in job["blend"]]
            merged = {l: sum(w * d[l] for d, w in parts) for l in LAYERS}
        else:
            kw = dict(job.get("kw", {}))
            if job["method"] in ("icw", "icw_mix"):
                a0 = A0[job.get("a0", "mean")]
                merged = merge_all(pool, job["method"], layer_kwargs=lambda l: {"A0": a0[l]}, **kw)
            else:
                merged = merge_all(pool, job["method"], **kw)
        if job.get("lines"):
            a, b = job["lines"]
            merged = {l: depth_factor(l, a, b, LAST_BLOCK) * d for l, d in merged.items()}
        if job.get("scale"):
            merged = {l: job["scale"] * d for l, d in merged.items()}
        return merged

    for job in jobs:
        tag, split = job["tag"], job.get("split", "dev")
        out = ROOT / args.out_dir / split / f"{tag}.json"
        if out.exists():
            log(f"skip {tag}: {out.relative_to(ROOT)} already exists")
            continue
        if job.get("a0") == "exact" and "exact" not in A0:
            log(f"skip {tag} (no exact A0)")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            if split not in data_cache:
                data_cache[split] = load_split(split, splits)
            data = {t: data_cache[split][t] for t in job.get("tasks", TASKS)}
            t0 = time.time()
            if job["method"] == "pretrained":
                ev.set_deltas(None)
                res = ev.evaluate(data)
            elif job["method"] == "individual":
                res = {}
                for t in data:
                    ev.set_deltas({l: e["scaling"] * (e["B"] @ e["A"]) for l, e in ADP[t].items()})
                    res[t] = ev.evaluate({t: data[t]})[t]
                res["_summary"] = summarize(res, list(data))
            else:
                merged = build(job)
                ms = time.time() - t0
                ev.set_deltas(merged)
                res = ev.evaluate(data)
                res["_summary"]["merge_seconds"] = round(ms, 1)
                res["_summary"]["norm_ratio"] = round(float(np.mean([
                    np.linalg.norm(merged[l]) / np.mean([np.linalg.norm(ADP[t][l]["scaling"] * ADP[t][l]["B"] @ ADP[t][l]["A"]) for t in data])
                    for l in LAYERS])), 3)
            res["_config"] = {**job, "split": split}
            out.write_text(json.dumps(res), encoding="utf-8")
            s = res["_summary"]
            log(f"[{split}] {tag:30s} FB={s['fb_avg']:.3f} GLUE={s['glue_avg']:.3f} | "
                + " ".join(f"{t}={res[t]['primary']:.2f}" for t in data) + f" | {time.time() - t0:.0f}s")
        except Exception:
            log(f"FAILED {tag}\n{traceback.format_exc()}")
    log("ALL DONE " + args.jobs)


if __name__ == "__main__":
    main()
