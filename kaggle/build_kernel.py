"""Bundle src/ + a job list into a single Kaggle script kernel.

    python kaggle/build_kernel.py <jobs.json> <kernel-slug> --user <kaggle-username> [--recover-a0]
Creates kaggle/build/<slug>/{script.py, kernel-metadata.json}; push with
    kaggle kernels push -p kaggle/build/<slug>
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("jobs"); ap.add_argument("slug")
ap.add_argument("--user", required=True, help="Kaggle username that owns the kernel")
ap.add_argument("--recover-a0", action="store_true")
ap.add_argument("--batch-size", type=int, default=128)
ap.add_argument("--base-model", default="google/flan-t5-base")
ap.add_argument("--adapter-tpl", default="tanganke/flan-t5-base_glue-{t}_lora-16")
args = ap.parse_args()

src = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "src").glob("*.py")}
jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
settings = {"batch_size": args.batch_size, "recover_a0": args.recover_a0,
            "a0_seeds": [42, 0, 1, 1234, 2024, 3407, 123, 7, 2023, 12345, 2025, 100],
            "a0_accept_cos": 0.97, "a0_sim_seed": 42,
            "base_model": args.base_model, "adapter_tpl": args.adapter_tpl}
tpl = (ROOT / "kaggle" / "runner_template.py").read_text(encoding="utf-8")
code = (tpl.replace("__SRC__", repr(src)).replace("__JOBS__", repr(jobs)).replace("__SETTINGS__", repr(settings)))
out = ROOT / "kaggle" / "build" / args.slug
out.mkdir(parents=True, exist_ok=True)
(out / "script.py").write_text(code, encoding="utf-8")
meta = {"id": f"{args.user}/{args.slug}", "title": args.slug, "code_file": "script.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("built", out, "jobs:", len(jobs))
