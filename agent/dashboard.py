"""Step 4 dashboard: compare the four versions on score, tokens, speed and wrong citations.

    python -m agent.dashboard --group G12 --split dev
    python -m agent.dashboard --group G12 --split dev --extra G12K3    # add the memory experiment

Reads results/<group>_<config>_<split>_s<seed>.json (one per run) and, for the citation
checker, the cite_check spans in traces/<run_id>.jsonl. Writes:
    report/dashboard_<split>.png   the four charts (use this as the dashboard screenshot)
    report/dashboard_<split>.html  the same charts plus the full table
Bars are the mean of the 3 seeds; error bars are the standard deviation across seeds.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ORDER = ["M0+A0", "M2+A0", "M0+A1", "M2+A1"]
LABELS = {"M0+A0": "Baseline\n(M0+A0)", "M2+A0": "Memory only\n(M2+A0)",
          "M0+A1": "Training only\n(M0+A1)", "M2+A1": "Both\n(M2+A1)"}


def dropped_citations(run_id: str, traces_dir: Path) -> float | None:
    """Share of answered turns where the citation checker removed at least one citation."""
    fp = traces_dir / f"{run_id}.jsonl"
    if not fp.exists():
        return None
    n = bad = 0
    for line in open(fp, encoding="utf-8"):
        s = json.loads(line)
        if s.get("name") == "cite_check":
            n += 1
            bad += 1 if (s.get("attributes") or {}).get("n_ungrounded", 0) > 0 else 0
    return bad / n if n else None


def load(groups: list[str], split: str, results: Path, traces: Path):
    runs = defaultdict(list)          # label -> list of per-seed metric dicts
    for g in groups:
        for fp in sorted(results.glob(f"{g}_*_{split}_s*.json")):
            d = json.loads(fp.read_text())
            m = dict(d["summary"])
            m["seed"] = d["seed"]
            m["backend"] = d.get("backend")
            m["dropped_rate"] = dropped_citations(d["run_id"], traces)
            label = d["config"] if g == groups[0] else f"{d['config']} {g}"
            runs[label].append(m)
    return runs


def agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--extra", nargs="*", default=[], help="other group ids to add, e.g. the memory experiment")
    p.add_argument("--results", default="results")
    p.add_argument("--traces", default="traces")
    p.add_argument("--out", default="report")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = load([a.group] + a.extra, a.split, Path(a.results), Path(a.traces))
    if not runs:
        raise SystemExit(f"no results for {a.group} on {a.split} in {a.results}/")
    labels = [c for c in ORDER if c in runs] + sorted(c for c in runs if c not in ORDER)
    mock = any(m.get("backend") == "mock" for r in runs.values() for m in r)

    panels = [("score", "Score (0-100, higher is better)"),
              ("tokens_per_turn", "Tokens per message (lower is better)"),
              ("latency_p50_ms", "Median response time, ms (lower is better)"),
              ("dropped_rate", "Answers with a wrong citation caught by the checker")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = ["#8a8f98", "#3b7dd8", "#e0892b", "#2e9d5b", "#9b59b6", "#c0392b"]
    for ax, (key, title) in zip(axes.flat, panels):
        means, sds = [], []
        for c in labels:
            mu, sd = agg([r.get(key) for r in runs[c]])
            means.append(mu or 0.0)
            sds.append(sd or 0.0)
        xs = range(len(labels))
        ax.bar(xs, means, yerr=sds, capsize=5, color=colors[: len(labels)])
        ax.set_xticks(list(xs))
        ax.set_xticklabels([LABELS.get(c, c) for c in labels], fontsize=8)
        ax.set_title(title, fontsize=10)
        for x, mu in zip(xs, means):
            ax.text(x, mu, f"{mu:,.0f}" if mu >= 100 else f"{mu:.3g}", ha="center", va="bottom", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    seeds = sorted({m["seed"] for r in runs.values() for m in r})
    fig.suptitle(f"QanoonArena {a.group}: four versions on {a.split} (mean ± sd over seeds {seeds})"
                 + ("  [MOCK BACKEND - not for submission]" if mock else ""), fontsize=12)
    fig.tight_layout()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    png = out / f"dashboard_{a.split}.png"
    fig.savefig(png, dpi=150)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    img = base64.b64encode(buf.getvalue()).decode()

    cols = ["score", "accuracy", "citation_f1", "abstain_f1", "memory_recall", "efficiency",
            "tokens_per_turn", "latency_p50_ms", "latency_p95_ms", "ungrounded_rate", "dropped_rate"]
    rows = []
    for c in labels:
        cells = []
        for k in cols:
            mu, sd = agg([r.get(k) for r in runs[c]])
            cells.append("–" if mu is None else f"{mu:.3f} ± {sd:.3f}")
        rows.append(f"<tr><th>{c}</th><td>{len(runs[c])}</td>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>QanoonArena {a.group} dashboard</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#222}}table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #ccc;padding:4px 8px;text-align:right}}th{{background:#f4f4f4}}img{{max-width:100%}}</style></head>
<body><h1>QanoonArena — group {a.group}, split {a.split}</h1>
<p>Mean ± standard deviation over seeds {seeds}. "dropped_rate" = share of answers where the citation checker
removed a citation the bot had not retrieved.{' <b>MOCK BACKEND - not for submission.</b>' if mock else ''}</p>
<img src="data:image/png;base64,{img}">
<table><tr><th>version</th><th>runs</th>{''.join(f'<th>{k}</th>' for k in cols)}</tr>{''.join(rows)}</table>
</body></html>"""
    (out / f"dashboard_{a.split}.html").write_text(html, encoding="utf-8")
    print(f"wrote {png} and {out / f'dashboard_{a.split}.html'}")


if __name__ == "__main__":
    main()
