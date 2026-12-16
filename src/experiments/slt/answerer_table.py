#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# answerer_table.py: Tab. answerer (Appendix "Answerer Independence").
#
# The banks behind Tab. combined_results are held fixed and re-answered by other
# LLMs (ablation_qa_vs_bleu.py --bank ... --model <answerer>, see
# experiments/appendix/run.sh). This collects the baseline QA of every system under
# each answerer and reports, per answerer: Kendall tau of its system ranking against
# the qwen2.5-32b ranking, the gloss-supervised lead (SingleStream minus the best
# gloss-free system) and the gloss-free span (range of the five gloss-free systems).
#
# INPUT:  results/main/ablation_qa_vs_bleu{,_csl}/qwen2.5-32b/results.json
#         results/appendix/answerer_swap/<dataset>/<answerer>/results.json
# OUTPUT: results/appendix/answerer_swap/table.txt
#
# USAGE:
#   python src/experiments/slt/answerer_table.py
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

from model_registry import models_for  # noqa: E402  # type: ignore[import-not-found]

R = bootstrap.REPO / "results"
REF = {"phoenix": R / "main" / "ablation_qa_vs_bleu", "csl": R / "main" / "ablation_qa_vs_bleu_csl"}
SWAP = R / "appendix" / "answerer_swap"
ORDER = ["c2rl", "cico", "fla_llm", "gfslt_vlp", "signcl", "singlestream"]   # table row order
GLOSS_SUPERVISED = "singlestream"


def baseline_qa(path: Path) -> dict:
    res = json.loads(path.read_text(encoding="utf-8"))
    entries = res["models"].values() if isinstance(res["models"], dict) else res["models"]
    return {e["model"]: next(c["qa"] for c in e["conditions"] if c["condition"] == "baseline")
            for e in entries}


def kendall_tau(a: dict, b: dict) -> float:
    conc = disc = 0
    for x, y in itertools.combinations(sorted(a), 2):
        s = (a[x] - a[y]) * (b[x] - b[y])
        conc += s > 0
        disc += s < 0
    return (conc - disc) / (conc + disc) if conc + disc else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description="Tab. answerer: QA under alternative answerers.")
    p.add_argument("--reference", default="qwen2.5-32b")
    p.add_argument("--answerers", nargs="+", default=["gpt-oss-20b", "gemma-4-26b"])
    args = p.parse_args()

    lines = []
    for ds in ("phoenix", "csl"):
        cols = {args.reference: baseline_qa(REF[ds] / args.reference / "results.json")}
        for a in args.answerers:
            f = SWAP / ds / a / "results.json"
            bootstrap.require(f, f"{a} answers on {ds}")
            cols[a] = baseline_qa(f)
        labels = models_for(ds)
        names = list(cols)
        lines += [f"{ds}: QA % on the fixed {args.reference} bank, by answerer",
                  "  " + f"{'system':14s}" + "".join(f"{n:>14s}" for n in names)]
        for m in ORDER:
            lines.append("  " + f"{labels.get(m, m):14s}" + "".join(f"{cols[n][m]:14.2f}" for n in names))
        ref = cols[args.reference]
        tau = {n: kendall_tau(ref, cols[n]) for n in names}
        lead = {n: cols[n][GLOSS_SUPERVISED] - max(v for k, v in cols[n].items() if k != GLOSS_SUPERVISED)
                for n in names}
        free = {n: [v for k, v in cols[n].items() if k != GLOSS_SUPERVISED] for n in names}
        span = {n: max(v) - min(v) for n, v in free.items()}
        lines += ["  " + f"{'Kendall tau':14s}" + "".join(f"{tau[n]:14.2f}" for n in names),
                  "  " + f"{'gloss-sup lead':14s}" + "".join(f"{lead[n]:14.2f}" for n in names),
                  "  " + f"{'gloss-free span':14s}" + "".join(f"{span[n]:14.2f}" for n in names), ""]
    out = SWAP / "table.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines) + f"-> {out}")


if __name__ == "__main__":
    main()
