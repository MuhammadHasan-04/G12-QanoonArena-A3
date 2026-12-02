"""All Step 5 and competition runs on your own GPU, resume-safe.

    python scripts/run_local.py --split test          # secret test: 4 versions x 3 seeds
    python scripts/run_local.py --split dev           # practice set: 4 versions x 3 seeds
    python scripts/run_local.py --split dev --experiment   # memory experiment (top-3 facts, group G12K3)
    python scripts/run_local.py --split test --only A0     # only versions that need no adapter

Each run is one `python -m harness.evaluate ... --backend hf` call, exactly as the assignment
says. A run whose results/<...>.json already exists is skipped, so after a crash, sleep or power
cut you simply start the same command again. Runs needing the adapter are skipped until
adapters/a1 exists. The model is loaded from the local cache (no internet needed).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUP, MEMORY, TRAIN = "G12", "M2", "A1"
SEEDS = [13, 42, 2026]
ADAPTER = "adapters/a1"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--only", choices=["A0", "A1"], default=None, help="run only these versions")
    p.add_argument("--experiment", action="store_true", help="memory experiment: M2+A0 with top-3 facts")
    p.add_argument("--questions", default="secret_test_questions.jsonl")
    a = p.parse_args()
    os.chdir(ROOT)

    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8")
    if a.experiment:
        group, versions = "G12K3", [(MEMORY, "A0")]
        env["QA_M2_TOPK"] = "3"
    else:
        group = GROUP
        # best version first, then the baseline, so the most important runs finish first
        versions = [(MEMORY, TRAIN), ("M0", "A0"), (MEMORY, "A0"), ("M0", TRAIN)]
    if a.only:
        versions = [v for v in versions if v[1] == a.only]
    if a.split == "test" and not Path(a.questions).exists():
        sys.exit(f"Put {a.questions} in {ROOT} first.")

    have_adapter = Path(ADAPTER, "adapter_config.json").exists()
    t_all = time.time()
    for mem, ad in versions:
        for seed in SEEDS:
            cfg = f"{mem}+{ad}"
            if Path(f"results/{group}_{cfg}_{a.split}_s{seed}.json").exists():
                print(f"skip (done): {group} {cfg} {a.split} seed {seed}")
                continue
            if ad != "A0" and not have_adapter:
                print(f"skip (no adapter yet): {cfg} seed {seed}")
                continue
            cmd = [sys.executable, "-m", "harness.evaluate", "--group", group, "--memory", mem,
                   "--adapter", ad, "--split", a.split, "--seed", str(seed), "--backend", "hf"]
            if ad != "A0":
                cmd += ["--adapter-path", ADAPTER]
            if a.split == "test":
                cmd += ["--questions", a.questions]
            print(f"\n>> {time.strftime('%H:%M')}  {' '.join(cmd[1:])}", flush=True)
            t0 = time.time()
            r = subprocess.run(cmd, env=env)
            print(f"   {cfg} seed {seed}: {(time.time() - t0) / 60:.1f} min, exit code {r.returncode}", flush=True)
            if r.returncode != 0:
                print("   run failed: fix the error above, then start the same command again.")
                return
    print(f"\nall done in {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
