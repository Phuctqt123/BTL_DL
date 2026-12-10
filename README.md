# Initialization-Corrected Data-Free Merging of LoRA Adapters

CO3133 Deep Learning and Applications — course project (HCMUT, semester 261).

## Authors

- Bui Dinh Phuc (2312664)
- Nguyen Canh Nguyen (2312357)
- Nguyen Ba Nam (2312167)
- Pham Hong Nhan (2312449)
- Pham Quang Nhat (2312485)

Data-free merging methods such as WUDI and SWUDI use each task vector `τ_i` as a stand-in for the
unknown input covariance of its task. For LoRA, `τ_i = s·B_i·A_i` and `A_i` stays close to its random
initialization `A_0`, so this proxy is dominated by a random subspace. We recover `A_0` exactly
(the public FusionBench adapters all use seed 42) and build the proxy from the learned part
`s·B_i·(A_i − A_0)`. The closed-form SWUDI-A solver is kept unchanged.

## Main results

FusionBench protocol (exact-match accuracy, Spearman for STS-B, 8-task average).
`test` is a held-out half of the GLUE validation sets that was not used for any design decision.

| Method | Flan-T5-base dev | **test** | full val. | Flan-T5-large full val. |
|---|---:|---:|---:|---:|
| Pretrained | 75.73 | 75.96 | 75.74 | 82.08 |
| Task Arithmetic (λ=0.3) | 76.41 | 78.51 | 77.39 | 87.30 |
| TSV-M | 81.15 | 83.87 | 82.41 | 88.32 |
| WUDI + Tikhonov | 81.90 | 84.07 | 82.89 | 88.27 |
| SWUDI-A | 81.85 | 84.38 | 83.00 | 88.33 |
| **ICW, β = ½ (ours)** | **82.55** | **85.03** | **83.71** | **88.77** |
| Individual adapters (upper reference) | 83.42 | 85.92 | 84.64 | 89.65 |

Paired bootstrap, ICW − SWUDI-A: test +0.66 [+0.04, +1.29]; full +0.71 [+0.26, +1.18];
Flan-T5-large +0.44 [−0.02, +0.90] (no re-tuning on large). Full output in `logs/bootstrap.txt`.

## Repository layout

```
src/
  data.py        GLUE loading, FusionBench prompts, fixed dev/test split (splits.json)
  adapters.py    downloads the 8 LoRA adapters, recovers A_0 by seed-42 replay of the PEFT initializer
  methods.py     merging methods: Task Arithmetic, TSV-M, SWUDI / SWUDI-A, Tikhonov WUDI, ICW (icw, icw_mix)
  evaluate.py    Flan-T5 generation + metrics, keeps per-example predictions
run_jobs.py      run a list of merge+evaluate jobs on a local GPU
compare.py       paired bootstrap between two result files
kaggle/          same runner bundled into a Kaggle kernel (build_kernel.py, runner_template.py, watch.sh)
kaggle/jobs/     every job list that was run (dev batches, test, full, Flan-T5-large)
results/         result JSONs with per-example predictions (dev / test / full, Flan-T5-base)
results_large/   Flan-T5-large results
logs/            Kaggle and local run logs, bootstrap output
scripts/make_figures.py   regenerates the report figures
report/          LNCS report source (main.tex, refs.bib, figures/)
docs/RESULTS_vi.md        detailed experiment notes (Vietnamese)
```

## Setup

Python 3.10+ with a CUDA GPU for evaluation (merging itself runs on CPU).

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Linux/macOS: .venv/bin/pip
```

Data and models are downloaded automatically from the Hugging Face Hub on first use:
- GLUE (`nyu-mll/glue`), validation splits;
- base models `google/flan-t5-base`, `google/flan-t5-large`;
- adapters `tanganke/flan-t5-{base,large}_glue-<task>_lora-16` (FusionBench).

The GLUE validation sets are split once into dev and test halves (stratified by label, seed 2026);
the indices are committed in `splits.json` and are re-created identically if the file is deleted.

## Reproducing the results

Run the proposed method and SWUDI-A on the held-out test half:

```bash
python run_jobs.py kaggle/jobs/jobs_confirm_mix.json      # ICW (beta = 1/2) on test + full
python run_jobs.py kaggle/jobs/jobs_test.json             # baselines and ablations on test
python compare.py results/test/swudi_a.json results/test/icw_mix0.5_exact_initmean.json
```

Flan-T5-large:

```bash
python run_jobs.py kaggle/jobs/jobs_large_full.json --base-model google/flan-t5-large \
    --adapter-tpl "tanganke/flan-t5-large_glue-{t}_lora-16" --batch-size 32 --out-dir results_large
```

`run_jobs.py` skips a job whose result file already exists (so an interrupted run can be resumed);
delete the file, or use another `--out-dir`, to re-run it.

All experiments were actually run on free Kaggle T4 GPUs:

```bash
python kaggle/build_kernel.py kaggle/jobs/jobs_test.json my-kernel --user <kaggle-username>
kaggle kernels push -p kaggle/build/my-kernel
```

Order in which the job lists were used: `jobs_dev1` … `jobs_dev7` (all design decisions, dev half only),
then `jobs_full`, `jobs_test` / `jobs_test_rest` (method fixed with β = 1), `jobs_confirm_mix` (β = ½,
chosen on dev), and `jobs_large_full`. Evaluation of one configuration takes about 7 min on a T4 for
Flan-T5-base on the full validation sets and about 25 min for Flan-T5-large.

The method is training-free: there are no trained checkpoints. Merged weights are a deterministic
function of the public adapters and are rebuilt in about one minute on CPU by `src/methods.py`.

## Reused and adapted components

- Prompt templates in `src/data.py` are copied from FusionBench (`tanganke/fusion_bench`) so that scores
  are comparable with published numbers.
- `methods.swudi_a` / `methods.swudi` follow the authors' released implementation of SWUDI
  (Wei et al., 2026); our port reproduces the published Flan-T5-base score (83.00 vs. 82.98).
- `methods.tsv_m` and `methods.task_arithmetic` are re-implementations of TSV-M (Gargiulo et al., CVPR 2025)
  and Task Arithmetic (Ilharco et al., ICLR 2023).
- `methods.icw`, `methods.icw_mix`, the A_0 recovery in `src/adapters.py`, the dev/test protocol and the
  bootstrap analysis are our own work.
