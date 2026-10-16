#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# qa_coverage_stability.py: the signed rows of Tab. questiongeneration, i.e. question
# yield and content coverage over the ten independent bank generations.
#
# For every run<NN>/<dataset>/<llm>/questions.jsonl under --root (the stability
# repeats of qa_stability_runs.sh) it scores content coverage exactly as
# qa_content_coverage.py does, then reports per dataset, over the banks:
#   N_ref   references with >=1 admitted question
#   N_Q     questions per covered reference
#   Cov.    mean per-reference content coverage (question text + gold answer)
# as mean and population SD across banks, the convention of the paper's tables.
#
# Needs spaCy + de_dep_news_trf / zh_core_web_lg (the `beyondbleu` env). CPU, ~20 s per
# bank once the tag cache is warm.
#
# OUTPUTS (results/appendix/qa_content_coverage_stability/ by default):
#   table.txt      one row per bank in qa_content_coverage.py's format (text + LaTeX),
#                  followed by the mean +- SD summary that Tab. questiongeneration quotes
#   coverage.json  per-bank aggregates, per-POS breakdown and per-reference rows
#
# USAGE:
#   python src/experiments/qa/qa_coverage_stability.py
#   python src/experiments/qa/qa_coverage_stability.py --runs run01 run02 --out-dir /tmp/cov
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402  (sets sys.path + data paths; must import first)

from pos_retention import PosTagger  # noqa: E402  # type: ignore[import-not-found]

_spec = importlib.util.spec_from_file_location(
    "qa_content_coverage", Path(__file__).with_name("qa_content_coverage.py"))
cov = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cov)

ROOT = bootstrap.REPO / "results" / "main" / "qa_stability"
OUT_DIR = bootstrap.REPO / "results" / "appendix" / "qa_content_coverage_stability"
LANG = {"phoenix": "de", "csl": "zh"}
LABEL = {"phoenix": "PHOENIX14T", "csl": "CSL-Daily"}
SHORT = {"phoenix": "ph", "csl": "csl"}   # per-bank row names: ph01 .. csl10


def mean_sd(xs):
    return statistics.mean(xs), statistics.pstdev(xs)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Question yield and content coverage over the independent bank "
                    "generations (signed rows of Tab. questiongeneration).")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--datasets", nargs="+", default=["phoenix", "csl"], choices=list(LANG))
    p.add_argument("--runs", nargs="+", default=None, help="default: every run<NN> under --root")
    p.add_argument("--teacher", default="qwen2.5-32b", help="LLM directory name under each run.")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = args.runs or sorted(d.name for d in args.root.glob("run[0-9][0-9]") if d.is_dir())

    results, lines = [], []
    for ds in args.datasets:
        lang = LANG[ds]
        tagger = PosTagger(cov.SPACY_MODEL[lang], cache_path=cov.tag_cache_for(lang))
        per_bank = []
        for r in runs:
            bank = args.root / r / ds / args.teacher / "questions.jsonl"
            if not bank.exists():
                print(f"  {r}/{ds}: no bank, skipped", flush=True)
                continue
            res = cov.score_bank(f"{SHORT[ds]}{r[len('run'):]}", lang, bank, tagger)
            res["spacy_model"] = cov.SPACY_MODEL[lang]
            results.append(res)
            per_bank.append({"n_refs": res["n_refs"],
                             "nq_per_ref": res["n_questions"] / res["n_refs"],
                             "content_cov": 100 * res["content"]["mean"]})
            print(f"  {r}/{ds}: {per_bank[-1]['n_refs']} refs, {per_bank[-1]['nq_per_ref']:.3f} q/ref, "
                  f"cov {per_bank[-1]['content_cov']:.2f}%", flush=True)
        tagger.save()
        if not per_bank:
            continue
        nref, nq, cv = (mean_sd([b[k] for b in per_bank]) for k in ("n_refs", "nq_per_ref", "content_cov"))
        lines.append(f"{LABEL[ds]:<11} {lang}  banks={len(per_bank):<3} N_ref {nref[0]:7.1f}  "
                     f"N_Q {nq[0]:.2f} ± {nq[1]:.2f}  Cov. {cv[0]:.1f} ± {cv[1]:.2f}")
    if not results:
        raise SystemExit(f"no questions.jsonl under {args.root}/run<NN>/<dataset>/{args.teacher}/")

    summary = ("Tab. questiongeneration, signed rows: mean ± population SD over independent banks\n"
               f"root: {bootstrap.portable(args.root)}\n" + "\n".join(lines))
    text = cov.render_text(results) + "\n\n" + summary
    (args.out_dir / "table.txt").write_text(
        text + "\n\n" + cov.render_latex(results) + "\n", encoding="utf-8")
    (args.out_dir / "coverage.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + summary)
    print(f"\n-> {args.out_dir / 'table.txt'}\n-> {args.out_dir / 'coverage.json'}")


if __name__ == "__main__":
    main()
