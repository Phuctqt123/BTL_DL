"""FusionBench-compatible Flan-T5 GLUE evaluation that keeps per-example predictions."""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import matthews_corrcoef
from transformers import AutoTokenizer, T5ForConditionalGeneration

BASE_MODEL = "google/flan-t5-base"


class Evaluator:
    def __init__(self, device: str = "cuda", batch_size: int = 64, base_model: str = BASE_MODEL):
        self.device = device
        self.batch_size = batch_size
        self.tok = AutoTokenizer.from_pretrained(base_model)
        self.model = T5ForConditionalGeneration.from_pretrained(base_model, torch_dtype=torch.float32).to(device)
        self.model.eval()
        self.params = dict(self.model.named_parameters())
        self.base = {}  # lazily filled: param name -> original weight (cpu)

    # merged_deltas: {peft layer key 'base_model.model.encoder....q': np.ndarray (d_out, d_in)}
    def set_deltas(self, merged_deltas: Dict[str, np.ndarray] | None):
        with torch.no_grad():
            for name, w0 in self.base.items():  # restore everything touched before
                self.params[name].copy_(w0.to(self.device))
            if not merged_deltas:
                return
            for key, d in merged_deltas.items():
                name = key.replace("base_model.model.", "") + ".weight"
                p = self.params[name]
                if name not in self.base:
                    self.base[name] = p.detach().cpu().clone()
                p.add_(torch.from_numpy(np.ascontiguousarray(d)).to(self.device, dtype=p.dtype))

    @torch.no_grad()
    def predict(self, inputs: List[str]) -> List[str]:
        preds = []
        for i in range(0, len(inputs), self.batch_size):
            enc = self.tok(inputs[i:i + self.batch_size], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(self.device)
            out = self.model.generate(**enc, max_new_tokens=6, do_sample=False)
            preds.extend(self.tok.batch_decode(out, skip_special_tokens=True))
        return preds

    def evaluate(self, data: Dict[str, Dict]) -> Dict:
        t0 = time.time()
        res = {}
        for t, d in data.items():
            preds = self.predict(d["inputs"])
            res[t] = score(t, d["type"], preds, d["targets"])
            res[t]["preds"] = dict(zip(map(str, d["ids"]), preds))
        res["_summary"] = summarize(res, list(data.keys()))
        res["_summary"]["eval_seconds"] = round(time.time() - t0, 1)
        return res


def _f(s: str) -> float:
    try:
        return float(s.strip())
    except Exception:
        return 0.0


def score(task: str, typ: str, preds: List[str], targets: List[str]) -> Dict:
    if typ == "cls":
        acc = float(np.mean([p == y for p, y in zip(preds, targets)])) * 100
        r = {"primary": acc, "accuracy": acc, "n": len(preds)}
        if task == "cola":
            yt = [int(y == "acceptable") for y in targets]
            yp = [int(p.strip() == "acceptable") for p in preds]
            r["mcc"] = float(matthews_corrcoef(yt, yp)) * 100
        return r
    yp = np.array([_f(p) for p in preds])
    yt = np.array([_f(y) for y in targets])
    rho = spearmanr(yp, yt)[0] if np.std(yp) > 0 else 0.0
    pr = pearsonr(yp, yt)[0] if np.std(yp) > 0 else 0.0
    rho, pr = (0.0 if np.isnan(rho) else rho * 100), (0.0 if np.isnan(pr) else pr * 100)
    return {"primary": rho, "spearman": rho, "pearson": pr, "glue": 0.5 * (rho + pr), "n": len(preds)}


def summarize(res: Dict, tasks: List[str]) -> Dict:
    fb = float(np.mean([res[t]["primary"] for t in tasks]))
    glue = float(np.mean([res[t]["mcc"] if t == "cola" else res[t].get("glue", res[t]["primary"]) for t in tasks]))
    return {"fb_avg": round(fb, 3), "glue_avg": round(glue, 3)}
