#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# qa_confidence_intervals.py: the QA column of Tab. combined_results, score and 95%
# interval per system (Appendix "Confidence intervals").
#
# The score is the pooled fraction of admitted questions answered correctly; the
# interval is a percentile bootstrap over test instances (B = 2,000, seeded), drawn
# by metrics.pooled_qa_ci. Reads only the tracked per-instance results, so it needs
# no GPU, LLM or benchmark data.
#
# INPUT:  results/main/ablation_qa_vs_bleu{,_csl}/<llm>/results.json
# OUTPUT: results/main/ablation_qa_vs_bleu{,_csl}/<llm>/qa_ci.txt
#
# USAGE:
#   python src/experiments/slt/qa_confidence_intervals.py
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

from metrics import pooled_qa_ci  # noqa: E402  # type: ignore[import-not-found]
from model_registry import DISPLAY_ORDER, models_for  # noqa: E402  # type: ignore[import-not-found]

R = bootstrap.REPO / "results" / "main"
DIRS = {"phoenix": R / "ablation_qa_vs_bleu", "csl": R / "ablation_qa_vs_bleu_csl"}


def main() -> None:
    p = argparse.ArgumentParser(description="QA score + bootstrap 95% CI per system (Tab. combined_results).")
    p.add_argument("--llm", default="qwen2.5-32b")
    p.add_argument("--condition", default="baseline")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    for ds, root in DIRS.items():
        run_dir = root / args.llm
        res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        entries = res["models"].values() if isinstance(res["models"], dict) else res["models"]
        labels = models_for(ds)
        rows = []
        for e in entries:
            cond = next((c for c in e["conditions"] if c["condition"] == args.condition), None)
            if not cond:
                continue
            ps = cond["per_sample"]
            ci = pooled_qa_ci([r["n_correct"] for r in ps], [r["n_q"] for r in ps], args.n_boot, args.seed)
            rows.append((labels.get(e["model"], e["model"]), ci))
        order = {m: i for i, m in enumerate(DISPLAY_ORDER)}
        rows.sort(key=lambda r: order.get(r[0], len(order)))
        lines = [f"{ds}: QA % ({args.condition}, {args.llm}), pooled score with 95% bootstrap "
                 f"interval over instances (B={args.n_boot}, seed {args.seed})",
                 f"  {'system':14s} {'QA':>6s} {'lo':>6s} {'hi':>6s} {'CI/2':>5s}"]
        lines += [f"  {lab:14s} {c['score']:6.2f} {c['lo']:6.2f} {c['hi']:6.2f} {c['half_width']:5.2f}"
                  for lab, c in rows]
        (run_dir / "qa_ci.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines) + f"\n-> {run_dir / 'qa_ci.txt'}\n")


if __name__ == "__main__":
    main()
