"""GLUE validation data for Flan-T5 merging, split into a dev half and a test half.

FusionBench evaluates merged Flan-T5 models on the GLUE validation sets, and papers
tune merging hyperparameters on that same data. To avoid test-set tuning we split each
validation set once, stratified by label, into:
  * dev  : used for every hyperparameter / design decision (capped for speed)
  * test : touched only for the final report
The split is deterministic (seed fixed) and saved to splits.json for reproducibility.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from datasets import load_dataset

TASKS = ["cola", "mnli", "mrpc", "qnli", "qqp", "rte", "sst2", "stsb"]
SPLIT_SEED = 2026
DEV_CAP = 1000  # max dev examples per task (speed); test half is never capped

# Prompt templates copied verbatim from FusionBench (tanganke/fusion_bench,
# tasks/flan_t5_text_generation/glue_prompt_templates.py), typos included.
TEMPLATES = {
    "cola": dict(split="validation", type="cls",
                 inp=lambda ex: f"Indicate if the following sentence is grammatically correct or not: \"{ex['sentence']}\". Answere 'acceptable' or 'unacceptable'.",
                 tgt=lambda ex: {0: "unacceptable", 1: "acceptable"}[ex["label"]]),
    "mnli": dict(split="validation_matched", type="cls",
                 inp=lambda ex: f"Does the premise: '{ex['premise']}' logically imply, contradict, or is neutral to the hypothesis: '{ex['hypothesis']}'? Answere with 'entailment', 'contradiction', or 'neutral'.",
                 tgt=lambda ex: {0: "entailment", 1: "neutral", 2: "contradiction"}[ex["label"]]),
    "mrpc": dict(split="validation", type="cls",
                 inp=lambda ex: f"Are the following sentences '{ex['sentence1']}' and '{ex['sentence2']}' conveying the same meaning? Answere with 'yes' or 'no'.",
                 tgt=lambda ex: {0: "no", 1: "yes"}[ex["label"]]),
    "qnli": dict(split="validation", type="cls",
                 inp=lambda ex: f"Given the context: '{ex['sentence']}', does the question '{ex['question']}' have an answer based on the information provided? Answer with 'yes' or 'no'.",
                 tgt=lambda ex: {0: "yes", 1: "no"}[ex["label"]]),
    "qqp": dict(split="validation", type="cls",
                inp=lambda ex: f"Do the questions '{ex['question1']}' and '{ex['question2']}' have the same intent? Answere with 'yes' or 'no'.",
                tgt=lambda ex: {0: "no", 1: "yes"}[ex["label"]]),
    "rte": dict(split="validation", type="cls",
                inp=lambda ex: f"Does the text: '{ex['sentence1']}' entail that '{ex['sentence2']}' is true? Provide 'yes' or 'no'.",
                tgt=lambda ex: {0: "yes", 1: "no"}[ex["label"]]),
    "sst2": dict(split="validation", type="cls",
                 inp=lambda ex: f"Given the sentence '{ex['sentence']}', determine the sentiment. Is it positive or negative?",
                 tgt=lambda ex: {0: "negative", 1: "positive"}[ex["label"]]),
    "stsb": dict(split="validation", type="reg",
                 inp=lambda ex: f"Consider the sentences '{ex['sentence1']}' and '{ex['sentence2']}'. On a scale from 1 (completely different) to 5 (completely similar), rate the similarity.",
                 tgt=lambda ex: f"{ex['label']:.1f}"),
}


def _stratified_halves(labels: np.ndarray, rng: np.random.Generator):
    dev, test = [], []
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        rng.shuffle(idx)
        h = len(idx) // 2
        dev.extend(idx[:h].tolist())
        test.extend(idx[h:].tolist())
    return sorted(dev), sorted(test)


def make_splits(path: Path) -> Dict[str, Dict[str, List[int]]]:
    if path.exists():
        return json.loads(path.read_text())
    rng = np.random.default_rng(SPLIT_SEED)
    out = {}
    for t in TASKS:
        ds = load_dataset("nyu-mll/glue", t, split=TEMPLATES[t]["split"])
        lab = np.array(ds["label"])
        if t == "stsb":  # stratify regression scores by integer bin
            lab = np.floor(lab).astype(int)
        dev, test = _stratified_halves(lab, rng)
        if len(dev) > DEV_CAP:
            dev = sorted(rng.choice(dev, DEV_CAP, replace=False).tolist())
        out[t] = {"dev": dev, "test": test}
    path.write_text(json.dumps(out))
    return out


def load_split(split: str, splits: Dict, tasks: List[str] = TASKS) -> Dict[str, Dict]:
    """split in {'dev', 'test', 'full'}. Returns inputs/targets sorted by length (faster batching)."""
    data = {}
    for t in tasks:
        spec = TEMPLATES[t]
        ds = load_dataset("nyu-mll/glue", t, split=spec["split"])
        if split == "full":
            idx = list(range(len(ds)))
        else:
            idx = splits[t][split]
        sub = ds.select(idx)
        inputs = [spec["inp"](ex) for ex in sub]
        targets = [spec["tgt"](ex) for ex in sub]
        order = np.argsort([len(s) for s in inputs], kind="stable")
        data[t] = {
            "inputs": [inputs[i] for i in order],
            "targets": [targets[i] for i in order],
            "ids": [int(idx[i]) for i in order],
            "type": spec["type"],
        }
    return data
