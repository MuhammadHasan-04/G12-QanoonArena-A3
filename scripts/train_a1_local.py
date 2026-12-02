"""Step 3 (A1) on your own GPU: the same training as notebooks/finetune_qlora.ipynb
(sections 1-4), as one script that survives interruptions.

    python scripts/train_a1_local.py

What it does, in order:
  1. builds data_sft.jsonl from the train split and runs the leakage check
  2. loads the base model in 4-bit and trains a LoRA adapter (QLoRA SFT) with the
     settings from harness/config.yaml (2 epochs, r=16, alpha=32, dropout 0.05, lr 2e-4,
     batch 1 x 8, max length 2048, seed 13, loss on the answer only)
  3. saves a checkpoint every 25 steps; if the laptop sleeps, crashes or loses power,
     run the same command again and it continues from the last checkpoint
  4. saves adapters/a1, report/sft_loss.png and report/sft_log.json (time, GPU, steps)

Internet is needed only the first time (to download the 8 GB model). After that the
script runs offline.
"""
from __future__ import annotations

import glob
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import torch
import yaml

cfg = yaml.safe_load(open("harness/config.yaml"))
T = cfg["training"]
BASE = cfg["model"]["base_model"]
SEED = cfg["seeds"][0]
OUT = "outputs/sft"
ADAPTER = "adapters/a1"

assert torch.cuda.is_available(), "No CUDA GPU found: install the CUDA build of PyTorch first."
gpu = torch.cuda.get_device_name(0)
print("base model:", BASE, "| GPU:", gpu)
print("training settings:", T)

# 1. data + leakage check ------------------------------------------------------
if not Path("data_sft.jsonl").exists():
    subprocess.run([sys.executable, "-m", "harness.build_sft_data", "--out", "data_sft.jsonl"], check=True)
leak = subprocess.run([sys.executable, "-m", "harness.leakage_check", "data_sft.jsonl"],
                      capture_output=True, text=True)
print(leak.stdout.strip() or leak.stderr.strip())
if leak.returncode != 0:
    sys.exit("Leakage check failed: stop.")

from datasets import Dataset

rows = [json.loads(l) for l in open("data_sft.jsonl", encoding="utf-8")]
sft_ds = Dataset.from_list([{"prompt": r["messages"][:-1], "completion": [r["messages"][-1]]} for r in rows])
sft_ds = sft_ds.shuffle(seed=SEED)
print(len(sft_ds), "SFT examples")

# 2. model ---------------------------------------------------------------------
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto",
                                             torch_dtype=torch.float16)
model.config.use_cache = False
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # model is now cached: no more internet needed

lora = LoraConfig(r=T["lora_r"], lora_alpha=T["lora_alpha"], lora_dropout=T["lora_dropout"],
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                  task_type="CAUSAL_LM")


def make_args(cls, **kw):
    """Pass only the settings this TRL version knows (names changed between versions)."""
    names = set(getattr(cls, "__dataclass_fields__", {})) or set(inspect.signature(cls).parameters)
    if "max_length" not in names and "max_seq_length" in names and "max_length" in kw:
        kw["max_seq_length"] = kw.pop("max_length")
    dropped = [k for k in kw if k not in names]
    if dropped:
        print("note: this TRL version ignores", dropped)
    return cls(**{k: v for k, v in kw.items() if k in names})


def make_trainer(cls, **kw):
    params = inspect.signature(cls.__init__).parameters
    if "processing_class" not in params and "processing_class" in kw:
        kw["tokenizer"] = kw.pop("processing_class")
    return cls(**kw)


# Same settings as the notebook; the only addition is saving checkpoints so it can resume.
args = make_args(SFTConfig,
    output_dir=OUT, num_train_epochs=T["epochs"], learning_rate=T["learning_rate"],
    per_device_train_batch_size=1, gradient_accumulation_steps=8, lr_scheduler_type="cosine",
    warmup_ratio=0.03, logging_steps=10, save_strategy="steps", save_steps=25, save_total_limit=2,
    fp16=True, bf16=False, gradient_checkpointing=True, max_length=T["max_seq_len"],
    completion_only_loss=True, seed=SEED, report_to="none", dataloader_num_workers=0)
trainer = make_trainer(SFTTrainer, model=model, args=args, train_dataset=sft_ds,
                       processing_class=tok, peft_config=lora)

# 3. train (resume if a checkpoint exists) -------------------------------------
ckpts = sorted(glob.glob(f"{OUT}/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[-1]))
resume = ckpts[-1] if ckpts else None
print("resuming from", resume) if resume else print("starting training")
log_path = Path("report/sft_log.json")
log_path.parent.mkdir(exist_ok=True)
prev = json.loads(log_path.read_text()) if log_path.exists() else {"minutes": 0.0}
t0 = time.time()
trainer.train(resume_from_checkpoint=resume)
minutes = prev.get("minutes", 0.0) + (time.time() - t0) / 60

# 4. save ----------------------------------------------------------------------
trainer.model.save_pretrained(ADAPTER)
tok.save_pretrained(ADAPTER)
hist = [h for h in trainer.state.log_history if "loss" in h]
log = {"gpu": gpu, "minutes": round(minutes, 1), "gpu_hours": round(minutes / 60, 2),
       "steps": trainer.state.global_step, "examples": len(sft_ds),
       "final_loss": hist[-1]["loss"] if hist else None, "loss_history": hist}
log_path.write_text(json.dumps(log, indent=2))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.plot([h["step"] for h in hist], [h["loss"] for h in hist])
    plt.xlabel("step"); plt.ylabel("training loss"); plt.title("G12 A1: SFT training loss")
    plt.savefig("report/sft_loss.png", dpi=150, bbox_inches="tight")
except Exception as e:                                  # the plot is optional
    print("could not draw the loss plot:", e)
print(f"SFT done: {minutes:.1f} min on {gpu} -> {ADAPTER}; loss plot report/sft_loss.png")
