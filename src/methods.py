"""Data-free LoRA merging methods (per linear layer, PyTorch convention W: (d_out, d_in)).

Every method receives `entries`: list over tasks of {"A": (r, d_in), "B": (d_out, r), "scaling": float}
and returns the merged delta (d_out, d_in). All maths in float64 NumPy.

Reference re-implementations
  * task_arithmetic       Ilharco et al., ICLR 2023
  * tsv_m                 Gargiulo et al., CVPR 2025 (from do-merging-lab, verified there)
  * swudi_a               Wei et al., arXiv 2606.07289 -- faithful port of `aswudi_merge`
                          (participation_sqrt rank rule, hard truncation, init_mode='sum',
                          eigenvalues clamped at 1e-8) from github.com/WalkerWorldPeace/MLLMerging
  * swudi                 same paper, exponential filter * top-ceil(r*d_in) mask
Proposed
  * icw (init-corrected WUDI): replace WUDI's input-subspace proxy tau_i^T tau_i, which for
    LoRA is dominated by the random initial A_0, with the learned part of the update.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

MIN_EIG = 1e-8


def deltas_of(entries):
    return [e["scaling"] * (e["B"] @ e["A"]) for e in entries]


# --------------------------------------------------------------------------- baselines
def task_arithmetic(entries, lam=0.3, **_):
    return lam * sum(deltas_of(entries))


def tsv_m(entries, lam=1.0, **_):
    Us, Ss, Vts = [], [], []
    for e in entries:
        Qb, Rb = np.linalg.qr(e["B"])
        Qa, Ra = np.linalg.qr(e["A"].T)
        Uc, S, Vtc = np.linalg.svd(e["scaling"] * (Rb @ Ra.T))
        Us.append(Qb @ Uc); Ss.append(S); Vts.append(Vtc @ Qa.T)
    U, S, Vt = np.concatenate(Us, 1), np.concatenate(Ss), np.concatenate(Vts, 0)
    Pu, _, Qu = np.linalg.svd(U, full_matrices=False)
    Pv, _, Qv = np.linalg.svd(Vt, full_matrices=False)
    return lam * (((Pu @ Qu) * S[None]) @ (Pv @ Qv))


# --------------------------------------------------------------------------- spectral WUDI family
def _psqrt_rank(eig_desc):
    y = np.sqrt(eig_desc)
    return int(math.ceil(y.sum() ** 2 / max((y * y).sum(), 1e-30)))


def _spectral_solve(taus, grams, weights, rank_rule="psqrt", rank_ratio=None, exp_time=None,
                    init="sum", lam=1.0, return_k=False, rank_scale=1.0, base=None):
    """Solve tau C = D with C = sum_i w_i G_i, D = sum_i w_i tau_i G_i, filtered on the spectrum of C.

    theta = theta0 - theta0 V h V^T + D V diag(h/lambda) V^T   (aswudi_merge, init_mode='sum')
    """
    d_in = taus[0].shape[1]
    C = sum(w * G for w, G in zip(weights, grams))
    D = sum(w * (t @ G) for w, t, G in zip(weights, taus, grams))
    ev, V = np.linalg.eigh(C)                       # ascending
    ev = np.clip(ev, MIN_EIG, None)
    if rank_ratio is not None:
        K = int(math.ceil(rank_ratio * d_in))
    elif rank_rule == "psqrt":
        K = _psqrt_rank(ev[::-1])
    elif rank_rule == "entropy":
        p = ev / ev.sum()
        K = int(math.ceil(math.exp(-(p * np.log(p)).sum())))
    else:
        raise ValueError(rank_rule)
    K = max(1, min(d_in, int(round(K * rank_scale))))
    h = np.zeros_like(ev)
    if exp_time is None:
        h[d_in - K:] = 1.0
    else:
        h[d_in - K:] = np.clip(1.0 - np.exp(-ev[d_in - K:] * exp_time), 0.0, 1.0)
    DV = D @ V
    theta = (DV * (h / ev)[None]) @ V.T
    if base is not None or init in ("sum", "mean"):
        # base point theta0 (SWUDI Eq. 11): kept on the directions the filter discards
        th0 = base if base is not None else (sum(taus) if init == "sum" else sum(taus) / len(taus))
        theta = th0 - ((th0 @ V) * h[None]) @ V.T + theta
    out = lam * theta
    return (out, K) if return_k else out


def swudi_a(entries, lam=1.0, init="sum", rank_rule="psqrt", **_):
    taus = deltas_of(entries)
    w = [1.0 / max(float(np.sum(t * t)), 1e-12) for t in taus]
    grams = [t.T @ t for t in taus]
    return _spectral_solve(taus, grams, w, rank_rule=rank_rule, init=init, lam=lam)


def swudi(entries, lam=1.0, exp_time=1300.0, rank_ratio=0.65, **_):
    taus = deltas_of(entries)
    w = [1.0 / max(float(np.sum(t * t)), 1e-12) for t in taus]
    grams = [t.T @ t for t in taus]
    return _spectral_solve(taus, grams, w, rank_ratio=rank_ratio, exp_time=exp_time, lam=lam)


# --------------------------------------------------------------------------- proposed
def icw(entries, A0=None, lam=1.0, proxy="tau", init="sum", rank_rule="psqrt", rank_scale=1.0,
        base_method=None, **_):
    """Init-corrected WUDI.

    WUDI's premise: rows of a fine-tuning update lie in the span of that task's inputs,
    so tau_i^T tau_i / ||tau_i||^2 stands in for the input covariance. For LoRA,
    tau_i = s B_i (A_0 + dA_i) where A_0 is the random (and, for these adapters, shared)
    initialisation: the A_0 part spans a random subspace, not the data. Only
    s B_i dA_i carries input information. We keep the WUDI loss and solver (SWUDI-A
    truncation) and change only the Gram proxy:
        proxy='tau' : G_i = (s B_i dA_i)^T (s B_i dA_i) / ||.||^2   (exact analogue of WUDI)
        proxy='dA'  : G_i = dA_i^T dA_i / ||dA_i||^2               (unweighted input span)
    Every G_i is trace-normalised and all tasks get weight 1. This is the same per-task
    normalisation as WUDI, whose weight 1/||tau_i||^2 times tau_i^T tau_i is also a
    unit-trace Gram; only the matrix inside the trace changes.
    """
    taus = deltas_of(entries)
    grams = []
    for e in entries:
        dA = e["A"] - A0
        if proxy == "tau":
            P = e["scaling"] * (e["B"] @ dA)
        elif proxy == "sqrtB":  # G = dA^T (B^T B)^(1/2) dA : halfway between 'tau' and 'dA'
            ev_, U_ = np.linalg.eigh(e["B"].T @ e["B"])
            P = (U_ * np.clip(ev_, 0, None) ** 0.25) @ U_.T @ dA
        else:
            P = dA
        G = P.T @ P
        # WUDI's own proxy tau^T tau / ||tau||^2 has unit trace; keep that normalisation
        grams.append(G / max(np.trace(G), 1e-12))
    w = [1.0] * len(taus)
    base = None
    if base_method == "swudi_a":
        base = swudi_a(entries)
    elif base_method == "tsv_m":
        base = tsv_m(entries)
    return _spectral_solve(taus, grams, w, rank_rule=rank_rule, init=init, lam=lam,
                           rank_scale=rank_scale, base=base)


def tikhonov(entries, lam=1.0, rho=0.02, **_):
    """Team's 'WUDI-Spec': WUDI normal equation with ridge gamma = rho * lambda_max(C), zero base point."""
    taus = deltas_of(entries)
    w = [1.0 / max(float(np.sum(t * t)), 1e-12) for t in taus]
    C = sum(wi * (t.T @ t) for wi, t in zip(w, taus))
    D = sum(wi * (t @ (t.T @ t)) for wi, t in zip(w, taus))
    g = rho * float(np.linalg.eigvalsh(C)[-1])
    return lam * np.linalg.solve((C + g * np.eye(C.shape[0])).T, D.T).T


def icw_mix(entries, A0=None, lam=1.0, beta=0.5, init="sum", base_method=None, **_):
    """Gram = (1-beta) * WUDI proxy + beta * init-corrected proxy (both unit trace)."""
    taus = deltas_of(entries)
    grams = []
    for e, t in zip(entries, taus):
        G0 = t.T @ t
        P = e["scaling"] * (e["B"] @ (e["A"] - A0))
        G1 = P.T @ P
        grams.append((1 - beta) * G0 / max(np.trace(G0), 1e-12) + beta * G1 / max(np.trace(G1), 1e-12))
    base = swudi_a(entries) if base_method == "swudi_a" else (tsv_m(entries) if base_method == "tsv_m" else None)
    return _spectral_solve(taus, grams, [1.0] * len(taus), rank_rule="psqrt", init=init, lam=lam, base=base)


METHODS = {
    "tikhonov": tikhonov,
    "icw_mix": icw_mix,
    "ta": task_arithmetic,
    "tsv_m": tsv_m,
    "swudi_a": swudi_a,
    "swudi": swudi,
    "icw": icw,
}


def merge_all(adapters: Dict[str, Dict[str, Dict]], method: str, layer_kwargs=None, **kw):
    """adapters[task][layer] = {A, B, scaling}. layer_kwargs(layer) -> extra kwargs per layer."""
    tasks = sorted(adapters)
    out = {}
    for l in sorted(adapters[tasks[0]]):
        entries = [adapters[t][l] for t in tasks]
        extra = layer_kwargs(l) if layer_kwargs else {}
        out[l] = METHODS[method](entries, **kw, **extra)
    return out
