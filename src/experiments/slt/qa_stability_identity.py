#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# qa_stability_identity.py: how often a repeat of the pipeline returns the identical
# LLM output for the same call (Appendix "Run-to-Run Stability").
#
# Every LLM call is cached under a key of its full signature, so two repeats that make
# the same call share a key. For every pair of the ten stability repeats this compares
# the outputs of the calls both made, per pipeline stage, and reports the share that
# are identical, pooled over all 45 run pairs. Stages are told apart by the shape of
# the output: content-unit extraction ({"units": ...}), question generation
# ({"questions"/"qas"/"items": ...}), distractor generation ({"distractors": ...}) and
# answering (a single digit); everything else (the gates) is reported as "other".
#
# INPUT:  results/main/qa_stability/run<NN>/<dataset>/<llm>/cache.jsonl, written by
#         qa_stability_runs.sh. The caches are not released (they quote the
#         benchmarks' reference sentences), so this needs a --rerun of the repeats.
# OUTPUT: results/main/qa_stability/identity.txt
#
# USAGE:
#   python src/experiments/slt/qa_stability_identity.py --root results/main/qa_stability
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

STAGES = ["extraction", "question generation", "distractors", "answering"]


def stage_of(result: str) -> str:
    s = result.strip()
    if len(s) < 40 and re.fullmatch(r"\D*\d\D*", s):
        return "answering"
    try:
        d = json.loads(s[s.find("{"):s.rfind("}") + 1])
    except ValueError:
        return "other"
    if not isinstance(d, dict):
        return "other"
    if "units" in d:
        return "extraction"
    if "distractors" in d:
        return "distractors"
    if {"questions", "qas", "items"} & set(d):
        return "question generation"
    return "other"


def main() -> None:
    p = argparse.ArgumentParser(description="Per-stage identical-output rate across stability repeats.")
    p.add_argument("--root", type=Path, default=bootstrap.REPO / "results" / "main" / "qa_stability")
    p.add_argument("--datasets", nargs="+", default=["phoenix", "csl"])
    p.add_argument("--llm", default="qwen2.5-32b")
    args = p.parse_args()

    lines = ["Identical LLM output for the same call across stability repeats, % of shared calls"]
    for ds in args.datasets:
        caches = sorted(args.root.glob(f"run*/{ds}/{args.llm}/cache.jsonl"))
        if len(caches) < 2:
            sys.exit(f"Need at least two run caches under {args.root}/run*/{ds}/{args.llm}/; "
                     "run src/experiments/slt/qa_stability_runs.sh first.")
        runs = []
        for c in caches:
            with c.open(encoding="utf-8") as f:
                runs.append({d["key"]: d["result"] for d in map(json.loads, f)})
        same, total = defaultdict(int), defaultdict(int)
        for a, b in itertools.combinations(runs, 2):
            for k in a.keys() & b.keys():
                st = stage_of(a[k])
                total[st] += 1
                same[st] += a[k] == b[k]
        n_pairs = len(runs) * (len(runs) - 1) // 2
        lines.append(f"{ds}: {len(runs)} runs, {n_pairs} run pairs")
        for st in STAGES + ["other"]:
            if total[st]:
                lines.append(f"  {st:20s} {100 * same[st] / total[st]:6.2f}%  ({total[st]} shared calls)")
    out = args.root / "identity.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines) + f"\n-> {out}")


if __name__ == "__main__":
    main()
