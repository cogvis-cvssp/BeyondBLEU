#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# qa_cost_report.py: Tab. cost, bank-construction and answering cost of the QA
# pipeline, from the logs of the stability repeats (qa_stability_runs.sh).
#
# Each run log (<root>/logs/run<NN>_<dataset>.log) records the bank generation
# progress ("bank gen+QC: i/N ... Ts elapsed"), the QC outcome ("[bank] admitted A/C
# questions") and one answering pass per model ("<model>/baseline: n/n (100%) Ts
# elapsed"). From those:
#   Generation  N_ref, |Q| admitted, candidates, wall-clock, GPU-h  (per run)
#   Answering   calls per pass, ans/s, wall-clock, GPU-h             (per run: mean over
#               its passes; ans/s = calls / mean pass time)
# reported as mean and population SD across runs, the paper's convention.
# GPU-h = wall-clock x --gpus (the LLM was served on one GPU).
#
# Reads only the logs; no LLM, no GPU.
#
# OUTPUT (in --out-dir, default --root): cost_table.txt, cost.json
#
# USAGE:
#   python src/experiments/slt/qa_cost_report.py
#   python src/experiments/slt/qa_cost_report.py --root <dir holding logs/run<NN>_<dataset>.log>
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402  (sets sys.path + data paths; must import first)

ROOT = bootstrap.REPO / "results" / "main" / "qa_stability"
LABEL = {"phoenix": "Phoenix-2014T", "csl": "CSL-Daily"}

GEN = re.compile(r"bank gen\+QC: (\d+)/(\d+) .*?(\d+)s elapsed")
# Two spellings of the QC line, both accepted:
# "[bank] admitted A/C questions over N references" (the logs of the published runs) or
# "[bank] A questions admitted of C over N references" (this release's pipeline)
QC = re.compile(r"\[bank\] (?:admitted (\d+)/(\d+) questions|(\d+) questions admitted of (\d+)) "
                r"over (\d+) references")
PASS = re.compile(r"(\w+)/baseline: (\d+)/(\d+) \(\s*100%\)\s+(\d+)s elapsed")


def parse_log(path: Path) -> dict | None:
    txt = path.read_text(errors="ignore").replace("\r", "\n")
    gen, m = GEN.findall(txt), QC.search(txt)
    qc = None if not m else (None, m[1] or m[3], m[2] or m[4], m[5])
    passes = {}
    for model, _, calls, secs in PASS.findall(txt):
        passes[model] = (int(calls), int(secs))     # last 100% line per model wins
    if not gen or not qc or not passes:
        return None
    calls = statistics.mean(c for c, _ in passes.values())
    secs = statistics.mean(s for _, s in passes.values())
    # N_ref is the number of references the bank was built from (the test split), as in
    # the paper; qc[3] would be those that kept at least one question.
    return {"log": path.name, "gen_wall_s": int(gen[-1][2]), "admitted": int(qc[1]),
            "candidates": int(qc[2]), "n_ref": int(gen[-1][1]), "passes": len(passes),
            "ans_calls": calls, "ans_wall_s": secs, "ans_per_s": calls / secs}


def ms(xs):
    return statistics.mean(xs), (statistics.pstdev(xs) if len(xs) > 1 else 0.0)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Tab. cost: bank-construction and answering cost from the stability-run logs.")
    p.add_argument("--root", type=Path, default=ROOT, help="stability root holding logs/")
    p.add_argument("--datasets", nargs="+", default=["phoenix", "csl"])
    p.add_argument("--gpus", type=int, default=1, help="GPUs serving the LLM")
    p.add_argument("--out-dir", type=Path, default=None, help="default: --root")
    args = p.parse_args()
    out_dir = args.out_dir or args.root
    out_dir.mkdir(parents=True, exist_ok=True)

    res, gen_rows, ans_rows = {}, [], []
    for ds in args.datasets:
        runs = [r for f in sorted((args.root / "logs").glob(f"run[0-9][0-9]_{ds}.log"))
                if (r := parse_log(f))]
        if not runs:
            print(f"{ds}: no complete run logs under {args.root / 'logs'}")
            continue
        g = {k: ms([r[k] for r in runs]) for k in ("n_ref", "admitted", "candidates", "gen_wall_s")}
        a = {k: ms([r[k] for r in runs]) for k in ("ans_calls", "ans_per_s", "ans_wall_s")}
        res[ds] = {"runs": len(runs), "passes": sum(r["passes"] for r in runs),
                   "generation": g, "answering": a, "per_run": runs}
        gh = lambda m: (m[0] * args.gpus / 3600, m[1] * args.gpus / 3600)
        gen_rows.append(f"{LABEL.get(ds, ds):<13} {g['n_ref'][0]:7.0f} {g['admitted'][0]:7.0f} ±{g['admitted'][1]:3.0f}"
                        f" {g['gen_wall_s'][0]:7.0f} ±{g['gen_wall_s'][1]:3.0f}"
                        f" {gh(g['gen_wall_s'])[0]:7.3f} ±{gh(g['gen_wall_s'])[1]:.3f}"
                        f"   candidates {g['candidates'][0]:,.0f} ±{g['candidates'][1]:.0f}  ({len(runs)} runs)")
        ans_rows.append(f"{LABEL.get(ds, ds):<13} {a['ans_calls'][0]:7.0f} {a['ans_per_s'][0]:7.1f} ±{a['ans_per_s'][1]:3.1f}"
                        f" {a['ans_wall_s'][0]:7.0f} ±{a['ans_wall_s'][1]:3.0f}"
                        f" {gh(a['ans_wall_s'])[0]:7.3f} ±{gh(a['ans_wall_s'])[1]:.3f}"
                        f"   ({res[ds]['passes']} passes)")

    text = "\n".join([
        "Tab. cost: mean ± population SD across runs",
        f"root: {bootstrap.portable(args.root)}",
        "",
        f"{'Generation':<13} {'N_ref':>7} {'|Q|':>12} {'wall (s)':>12} {'GPU-h':>13}",
        *gen_rows,
        "",
        f"{'Answering':<13} {'calls':>7} {'ans/s':>12} {'wall (s)':>12} {'GPU-h':>13}",
        *ans_rows,
    ])
    (out_dir / "cost_table.txt").write_text(text + "\n", encoding="utf-8")
    (out_dir / "cost.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(text + f"\n-> {out_dir / 'cost_table.txt'}")


if __name__ == "__main__":
    main()
