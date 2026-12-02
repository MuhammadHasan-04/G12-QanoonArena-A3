"""Step 4 helper: suggest an error code (E1-E8) for failed turns, to make ERRORS.csv.

    python -m agent.label_errors --group G12 --split dev --n 60 --out ERRORS_draft.csv

It reads results/<group>_<config>_<split>_s<seed>.csv and .pred.jsonl, and the gold
answers in harness/data/dev.jsonl. For each failed turn it SUGGESTS a code with the
evidence in the note. The suggestion is only a starting point: open the trace, check
it, change the code if it is wrong, then save the reviewed file as ERRORS.csv.

Rules used for the suggestion (first one that matches):
  E8  the model output was not valid JSON (parse_ok = 0)
  E6  answered, but the gold answer is "I am not sure"
  E7  said "I am not sure", but the gold answer has an answer
  E3  a memory question, and the gold document was not retrieved (the earlier fact was lost)
  E1  the gold document was not among the retrieved documents
  E2  a T4 (amendment) question: right section found, wrong amendment / year in the answer
  E5  the gold document was retrieved but the answer cited something else (or nothing)
  E4  a memory question where the right document was cited but the answer is still wrong
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from harness.common import ROOT, load_config, read_jsonl

SPLIT_FILE = {"dev": "dev.jsonl", "smoke": "smoke.jsonl"}


def gold_turns(split: str) -> dict:
    cfg = load_config()
    out = {}
    for s in read_jsonl(ROOT / cfg["paths"]["data_dir"] / SPLIT_FILE[split]):
        for i, t in enumerate(s["turns"], 1):
            if t.get("gold"):
                out[(s["session_id"], i)] = (s, t["gold"])
    return out


def base(d: str) -> str:
    return d.split("@")[0].split("#")[0]


def suggest(row: dict, pred: dict, gold: dict, family: str) -> tuple[str, str]:
    gold_c = [base(c) for c in gold.get("citations") or []]
    retrieved = [base(d) for d in pred.get("retrieved", [])]
    cited = [base(c) for c in pred["answer"].get("citations", [])]
    found = all(g in retrieved for g in gold_c) if gold_c else True
    if row["parse_ok"] == "0":
        return "E8", "output was not valid JSON"
    if row["abstain_expected"] == "1" and row["abstained"] == "0":
        return "E6", f"answered citing {cited} but gold is abstain"
    if row["abstain_expected"] == "0" and row["abstained"] == "1":
        return "E7", f"abstained; gold {gold_c} was {'retrieved' if found else 'not retrieved'}"
    if gold.get("memory_dependent") and not found:
        return "E3", f"memory turn: gold {gold_c} not in retrieved {retrieved}; fact from turn {gold.get('depends_on_turns')} not used"
    if not found:
        return "E1", f"gold {gold_c} not in retrieved {retrieved}"
    if family == "T4" and all(g in cited for g in gold_c):
        return "E2", f"cited {cited} correctly but answer missed keywords {gold.get('answer_keywords')}"
    if not all(g in cited for g in gold_c):
        return "E5", f"gold {gold_c} retrieved but cited {cited}"
    if gold.get("memory_dependent"):
        return "E4", f"memory turn: cited {cited} but answer missed {gold.get('answer_keywords')}"
    return "E5", f"cited {cited}; answer missed keywords {gold.get('answer_keywords')}"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--out", default="ERRORS_draft.csv")
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)

    gold = gold_turns(a.split)
    failures = defaultdict(list)                 # config -> rows
    res = Path(ROOT / "results")
    for fp in sorted(res.glob(f"{a.group}_*_{a.split}_s*.csv")):
        preds = {(r["session_id"], int(r["turn"])): r for r in read_jsonl(fp.with_suffix(".pred.jsonl"))}
        for row in csv.DictReader(open(fp, encoding="utf-8")):
            bad = row["correct"] == "0" or (row["cite_recall"] not in ("", "nan") and float(row["cite_recall"]) < 1)
            if not bad:
                continue
            key = (row["session_id"], int(row["turn"]))
            if key not in gold or key not in preds:
                continue
            sess, g = gold[key]
            code, note = suggest(row, preds[key], g, row["family"])
            failures[row["config"]].append({"config": row["config"], "seed": row["seed"],
                                            "session_id": row["session_id"], "turn": row["turn"],
                                            "code": code, "secondary_code": "", "note": note})
    if not failures:
        raise SystemExit("no failed turns found")
    # spread the sample over the versions and the error codes
    rng = random.Random(a.seed)
    per = max(1, a.n // len(failures))
    picked = []
    for cfg, rows in sorted(failures.items()):
        by_code = defaultdict(list)
        for r in rows:
            by_code[r["code"]].append(r)
        for v in by_code.values():
            rng.shuffle(v)
        take = []
        while len(take) < per and any(by_code.values()):
            for c in sorted(by_code):
                if by_code[c] and len(take) < per:
                    take.append(by_code[c].pop())
        picked += take
    rest = [r for rows in failures.values() for r in rows if r not in picked]
    rng.shuffle(rest)
    picked += rest[: max(0, a.n - len(picked))]
    seen, uniq = set(), []
    for r in picked:                          # one row per (version, session, turn)
        k = (r["config"], r["session_id"], r["turn"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    for r in rest:
        k = (r["config"], r["session_id"], r["turn"])
        if len(uniq) < a.n and k not in seen:
            seen.add(k)
            uniq.append(r)
    picked = uniq[: a.n]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["config", "seed", "session_id", "turn", "code", "secondary_code", "note"])
        w.writeheader()
        w.writerows(picked)
    counts = defaultdict(int)
    for r in picked:
        counts[r["code"]] += 1
    print(f"wrote {len(picked)} suggested labels to {a.out}: {dict(sorted(counts.items()))}")
    print("Review every row against its trace before saving it as ERRORS.csv.")


if __name__ == "__main__":
    main()
