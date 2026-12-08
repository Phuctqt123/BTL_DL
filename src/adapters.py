"""Load the eight public FusionBench Flan-T5 GLUE LoRA-16 adapters (tanganke/*) as NumPy arrays.

Adapters are downloaded from the Hugging Face Hub on first use into adapters_cache/.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict

import numpy as np
from safetensors.numpy import load_file

from .data import TASKS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TPL = "tanganke/flan-t5-base_glue-{t}_lora-16"


def _ensure_downloaded(cache: Path, tpl: str) -> None:
    from huggingface_hub import hf_hub_download
    for t in TASKS:
        for fn in ["adapter_config.json", "adapter_model.safetensors"]:
            if not (cache / t / fn).exists():
                hf_hub_download(repo_id=tpl.format(t=t), filename=fn, local_dir=str(cache / t))


def load_adapters(cache: Path | None = None, tpl: str = DEFAULT_TPL) -> Dict[str, Dict[str, Dict]]:
    """adapters[task][layer] = {"A": (r, d_in), "B": (d_out, r), "scaling": alpha / r}."""
    cache = cache or ROOT / "adapters_cache" / tpl.split("/")[-1].replace("{t}", "x")
    _ensure_downloaded(cache, tpl)
    out = {}
    for t in TASKS:
        cfg = json.loads((cache / t / "adapter_config.json").read_text())
        s = float(cfg["lora_alpha"]) / float(cfg["r"])
        ten = load_file(str(cache / t / "adapter_model.safetensors"))
        layers = {}
        for k, v in ten.items():
            if k.endswith(".lora_A.weight"):
                layers.setdefault(k[: -len(".lora_A.weight")], {})["A"] = v.astype(np.float64)
            elif k.endswith(".lora_B.weight"):
                layers.setdefault(k[: -len(".lora_B.weight")], {})["B"] = v.astype(np.float64)
        for l in layers:
            layers[l]["scaling"] = s
        out[t] = layers
    return out


def replay_lora_init(adapters, seed: int = 42) -> Dict[str, np.ndarray]:
    """Recover the shared LoRA initialisation A_0 by replaying PEFT's initialiser.

    For each target module in model order (encoder blocks, then decoder blocks; q before v)
    PEFT builds Linear(d_in, r) and Linear(r, d_out), each consuming the RNG, and then
    re-draws A with kaiming_uniform_(a=sqrt(5)).
    """
    import torch

    t0 = sorted(adapters)[0]

    def order(k):
        return (0 if ".encoder." in k else 1, int(re.search(r"block\.(\d+)\.", k).group(1)),
                int(re.search(r"layer\.(\d+)\.", k).group(1)), 0 if k.endswith(".q") else 1)

    torch.manual_seed(seed)
    a0 = {}
    for k in sorted(adapters[t0], key=order):
        r, d_in = adapters[t0][k]["A"].shape
        d_out = adapters[t0][k]["B"].shape[0]
        A = torch.empty(r, d_in); torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
        B = torch.empty(d_out, r); torch.nn.init.kaiming_uniform_(B, a=math.sqrt(5))
        torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
        a0[k] = A.numpy().astype(np.float64)
    return a0


def estimate_A0(adapters, how: str = "mean") -> Dict[str, np.ndarray]:
    """'mean': average of the task A's (ablation only); 'exact': seed-42 replay."""
    tasks = sorted(adapters)
    if how == "mean":
        return {l: np.mean([adapters[t][l]["A"] for t in tasks], axis=0) for l in adapters[tasks[0]]}
    if how == "exact":
        return replay_lora_init(adapters, 42)
    raise ValueError(how)
