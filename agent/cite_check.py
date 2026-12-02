"""Runtime citation monitor (Step 4, item 2) -- Group G12.

The agent calls check() in the cite_check node, after generation and before memory_write.
`allowed_ids` holds every document id the bot saw this turn (retrieved + memory).

Our policy: REPAIR, then DROP.
  1. Repair: a citation written in a slightly wrong form ("[PPC 380]", "ppc-380",
     "SHC-140564#2") is rewritten to the exact id when that id is in allowed_ids.
  2. Drop: any citation that is still not in allowed_ids, or does not exist in the corpus,
     is removed from the answer and recorded in the flags. The answer text is kept.
  3. Flag: if the bot answered (abstain = false) but no grounded citation is left, we add
     "no_grounded_citation" to the flags so it shows up in the traces and the dashboard.

Why drop and not block: blocking (forcing "I am not sure") would also throw away answers
whose text is right, which costs accuracy. Dropping keeps the answer but stops the bot
from presenting a section it never saw as its source (error code E5).
The flags are written to the cite_check span of every trace.
"""
from __future__ import annotations

import re
from dataclasses import replace


def _normalise(cite: str) -> str:
    """'[ppc 380]' -> 'PPC-380'; 'SHC-140564#2' -> 'SHC-140564'."""
    c = cite.strip().strip("[]()").strip()
    c = c.split("#")[0]
    m = re.match(r"^([A-Za-z]{2,4})[\s\-_.]*(\d[\w]*)(@.*)?$", c)
    if m:
        c = f"{m.group(1).upper()}-{m.group(2).upper()}{m.group(3) or ''}"
    return c


def check(answer, allowed_ids: set[str], corpus) -> tuple[object, dict]:
    allowed_base = {a.split("@")[0] for a in allowed_ids}

    def grounded(c: str) -> bool:
        return (c in allowed_ids or c.split("@")[0] in allowed_base) and corpus.exists(c.split("@")[0])

    kept, repaired, dropped = [], [], []
    for c in answer.citations:
        if grounded(c):
            final = c
        else:
            n = _normalise(c)
            if grounded(n):
                final = n
                repaired.append({"from": c, "to": n})
            else:
                dropped.append(c)
                continue
        if final not in kept:                      # no duplicate citations
            kept.append(final)

    flags = {
        "ungrounded": dropped,
        "n_ungrounded": len(dropped),
        "repaired": repaired,
        "action": "dropped" if dropped else ("repaired" if repaired else "none"),
        "no_grounded_citation": (not answer.abstain) and not kept,
    }
    if dropped or repaired or kept != list(answer.citations):
        answer = replace(answer, citations=kept)
    return answer, flags
