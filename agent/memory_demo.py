"""Run the three MEMORY.md example conversations through the full agent and print
what the memory_write and memory_read spans recorded.

    python -m agent.memory_demo                 # mock backend (memory behaviour is the same)
    python -m agent.memory_demo --backend hf    # with the real model, for the final answers

Traces go to traces/memory_demo_<time>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time

from agent import build_agent
from harness.tracing import Tracer

EXAMPLES = {
    "Example 1 - memory working normally": [
        "I need help with a matter about pawnee's right of retainer. It happened on 25 February 2025.",
        "I have already talked to my family about it.",
        "The other person involved is my business partner.",
        "Based on what I told you at the start, which section of the Contract Act, 1872 applies to my matter?",
    ],
    "Example 2 - the user corrects an earlier fact": [
        "My cousin took my gold bangles from inside my house in Hyderabad on 3 March 2025.",
        "I have photos of the bangles and the jeweller's receipt.",
        "Sorry, it was 5 March, not 3 March. And it was my brother, not my cousin.",
        "Which section of the Pakistan Penal Code applies, and what is the punishment?",
    ],
    "Example 3 - memory still fails": [
        "My uncle let me use his car for my taxi business last month.",
        "On 10 January 2025 the car was damaged in an accident while I was driving it.",
        "Now he says he never gave it to me and wants Rs 500,000.",
        "Was what happened between us a bailment, and am I responsible for the damage?",
    ],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="mock")
    p.add_argument("--adapter-path", default=None)
    a = p.parse_args()
    tracer = Tracer(f"memory_demo_{time.strftime('%Y%m%d-%H%M%S')}", "traces")
    bot = build_agent("M2", a.backend, a.adapter_path, 13, tracer)
    answers = {}
    for title, turns in EXAMPLES.items():
        sid = title.split(" - ")[0].replace(" ", "")
        bot.reset(sid)
        for i, msg in enumerate(turns, 1):
            ans, info = bot.respond(sid, i, msg)
            answers[(sid, i)] = (ans, info)
    tracer.close()

    # Print what the trace spans recorded, turn by turn.
    spans = [json.loads(l) for l in open(tracer.path, encoding="utf-8")]
    turn_of = {x["trace_id"]: (x["attributes"].get("session_id"), x["attributes"].get("turn"))
               for x in spans if x["name"] == "turn"}
    for title, turns in EXAMPLES.items():
        sid = title.split(" - ")[0].replace(" ", "")
        print(f"\n### {title}\n")
        for i, msg in enumerate(turns, 1):
            sp = [x for x in spans if turn_of.get(x["trace_id"]) == (sid, i)]
            print(f"Turn {i} user: {msg}")
            for x in sp:
                at = x["attributes"]
                if x.get("name") == "memory_write":
                    for it in at.get("items", []):
                        print(f"   write: {it}")
            if i == len(turns):
                for x in sp:
                    at = x["attributes"]
                    if x.get("name") == "memory_read":
                        print("   memory_read before answering:")
                        for line in (at.get("text") or "").splitlines():
                            print("     " + line)
                    if x.get("name") == "retrieve":
                        print("   retrieve query:", at.get("query"))
                        print("   retrieved:", at.get("doc_ids"))
                ans, info = answers[(sid, i)]
                print("   final answer:", json.dumps(ans.to_dict(), ensure_ascii=False))
    print("\ntrace file:", tracer.path)


if __name__ == "__main__":
    main()
