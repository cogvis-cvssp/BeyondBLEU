#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# qa_stability_report.py: run-to-run variability of the QA metric (Tab. stability).
#
# Aggregates the repeated baseline runs produced by qa_stability_runs.sh
# (results/main/qa_stability/run<NN>/<dataset>/<llm>/results.json). Tab. cost is
# built from the same runs by qa_cost_report.py.
#
#   ACCURACY   per model: mean QA %, SD across runs, min/max, CV, and (for scale)
#              the mean within-run bootstrap 95% CI half-width over instances. The
#              comparison that matters for the paper is SD_across_runs vs that
#              half-width: if the pipeline noise is well inside the sampling CI the
#              table's intervals already dominate it.
#   COVERAGE   per dataset: references that received >=1 QC-passing question, bank
#              size, questions per covered reference, as mean +- SD across runs. This
#              is the bank-generation half of the noise (which questions survive QC),
#              separate from the answering half.
#   RANKING    the paper orders models by QA. Per run we re-rank and report each
#              model's rank distribution, the modal ordering, the share of runs that
#              reproduce it, and mean Kendall tau against it.
#   BLEU-4     recomputed every run from the same predictions. It is scored on the
#              question-bearing samples, so it moves ONLY when coverage shifts: runs
#              admitting the same reference set give bit-identical BLEU, so any residual
#              SD is that subset shift, not scorer nondeterminism.
#
# Reads ONLY the stored results.json files: no LLM, no GPU, runs in seconds.
#
# OUTPUTS (in --root):
#   stability_table.txt   text tables + LaTeX (accuracy, coverage, ranking)
#   stability.json        the same numbers, machine-readable
#
# USAGE:
#   python src/experiments/slt/qa_stability_report.py
#   python src/experiments/slt/qa_stability_report.py --root results/main/qa_stability
#   python src/experiments/slt/qa_stability_report.py --rank-models c2rl cico fla_llm gfslt_vlp signcl
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402  (sets sys.path + data paths; must import first)

import numpy as np  # noqa: E402

from model_registry import DISPLAY_ORDER, models_for  # noqa: E402  # type: ignore[import-not-found]
from slt_predictions import AblationPredictionsLoader  # noqa: E402  # type: ignore[import-not-found]

ROOT = bootstrap.REPO / "results" / "main" / "qa_stability"
PRED_ROOT = bootstrap.SLT_PREDICTIONS_DIR
DATASET_LABEL = {"phoenix": "Phoenix-2014T", "csl": "CSL-Daily"}
CONDITION = "baseline"


# ── loading ───────────────────────────────────────────────────────────────────

def _run_dirs(root: Path, dataset: str, include_partial: bool = False):
    """(run_name, results.json) for every FINISHED repeat of `dataset`, in run order.

    The experiment rewrites results.json after every scored model (crash-safety), so a
    run still in flight has a readable but incomplete file; averaging one in would mix
    a 2-model run with 6-model runs. The driver's `.done` marker is the completion
    signal, so a repeat without it is skipped unless --include-partial is passed."""
    out, skipped = [], []
    for run in sorted(root.glob("run*")):
        ds_dir = run / dataset
        if not ds_dir.is_dir():
            continue
        done = (ds_dir / ".done").exists()
        for teacher in sorted(d for d in ds_dir.iterdir() if d.is_dir()):
            res = teacher / "results.json"
            if not res.is_file():
                continue
            if done or include_partial:
                out.append((run.name, res))
            else:
                skipped.append(run.name)
    if skipped:
        print(f"[{dataset}] in-flight/unfinished repeats skipped (no .done): "
              f"{', '.join(skipped)}", file=sys.stderr)
    return out


def _load_run(res_path: Path):
    """-> (meta, {model: {'qa','bleu4','n','per_sample'}}) for the baseline condition."""
    d = json.loads(res_path.read_text(encoding="utf-8"))
    per_model = {}
    for entry in d.get("models", []):
        for cond in entry.get("conditions", []):
            if cond["condition"] != CONDITION:
                continue
            per_model[entry["model"]] = {
                "qa": cond["qa"], "bleu4": cond["bleu4"], "n": cond["n"],
                "acc": [r["qa_acc"] for r in cond.get("per_sample", [])],
                "n_q": [r["n_q"] for r in cond.get("per_sample", [])],
            }
    return d.get("meta", {}), per_model


# ── statistics ────────────────────────────────────────────────────────────────

def _sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def _summary(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    m = statistics.mean(xs)
    s = _sd(xs)
    return {"n_runs": len(xs), "mean": m, "sd": s, "min": min(xs), "max": max(xs),
            "range": max(xs) - min(xs), "cv": (s / m) if m else None, "values": xs}


def _boot_ci(acc, n_boot: int, seed: int, alpha: float = 0.05):
    """Percentile bootstrap 95% CI (in %) of the mean per-instance accuracy."""
    if len(acc) < 2:
        return None
    a = np.asarray(acc, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [alpha / 2 * 100, (1 - alpha / 2) * 100])
    return {"lo": float(lo), "hi": float(hi), "half_width": float((hi - lo) / 2)}


def _kendall_tau(order_a, order_b):
    """Kendall tau-a between two orderings of the same items (1.0 = identical)."""
    pos_a = {m: i for i, m in enumerate(order_a)}
    pos_b = {m: i for i, m in enumerate(order_b)}
    items = [m for m in order_a if m in pos_b]
    conc = disc = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            x, y = items[i], items[j]
            s = (pos_a[x] - pos_a[y]) * (pos_b[x] - pos_b[y])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    tot = conc + disc
    return (conc - disc) / tot if tot else 1.0


# ── aggregation ───────────────────────────────────────────────────────────────

# Test-split sizes, for when the (unreleased) prediction tree is not on disk.
TEST_SPLIT_SIZE = {"phoenix": 642, "csl": 1176}


def _split_size(dataset: str):
    """Size of the test split (the coverage denominator), from the predictions on disk,
    else the known split size."""
    try:
        loader = AblationPredictionsLoader(PRED_ROOT, dataset=dataset)
        models = loader.models()
        if models:
            return len(loader.references(models[0]))
    except Exception:  # noqa: BLE001  (a report must never die on a missing prediction tree)
        pass
    return TEST_SPLIT_SIZE.get(dataset)


def analyse_dataset(root: Path, dataset: str, rank_models, n_boot: int, seed: int,
                    include_partial: bool = False):
    runs = _run_dirs(root, dataset, include_partial)
    if not runs:
        return None

    labels = models_for(dataset)
    per_run = []
    for run_name, res_path in runs:
        meta, models = _load_run(res_path)
        if not models:
            continue
        per_run.append({"run": run_name, "path": str(res_path), "meta": meta, "models": models})
    if not per_run:
        return None

    model_keys = sorted({m for r in per_run for m in r["models"]},
                        key=lambda k: (DISPLAY_ORDER.index(labels[k]) if labels.get(k) in DISPLAY_ORDER else 99, k))

    # ---- accuracy + BLEU per model -----------------------------------------
    acc_stats = {}
    for k in model_keys:
        qa = [r["models"][k]["qa"] for r in per_run if k in r["models"]]
        bleu = [r["models"][k]["bleu4"] for r in per_run if k in r["models"]]
        n_scored = [r["models"][k]["n"] for r in per_run if k in r["models"]]
        cis = [_boot_ci(r["models"][k]["acc"], n_boot, seed) for r in per_run if k in r["models"]]
        cis = [c for c in cis if c]
        acc_stats[k] = {
            "label": labels.get(k, k),
            "qa": _summary(qa),
            "bleu4": _summary(bleu),
            "n_scored": _summary(n_scored),
            "mean_ci_half_width": statistics.mean(c["half_width"] for c in cis) if cis else None,
            "last_ci": cis[-1] if cis else None,
        }

    # ---- coverage (bank-level, identical for every model in a run) ----------
    n_refs = [r["meta"].get("n_refs_with_q") for r in per_run]
    n_bank = [r["meta"].get("n_bank") for r in per_run]
    q_per_ref = [(b / n) if (b and n) else None for b, n in zip(n_bank, n_refs)]
    # Coverage denominator = the FULL test split. Only samples that received a question
    # are scored, so n_scored tracks coverage rather than bounding it; taking the split
    # size from the predictions on disk keeps the denominator fixed across runs.
    pool = _split_size(dataset) or max(
        (s["n_scored"]["max"] for s in acc_stats.values() if s["n_scored"]), default=None)
    cov_pct = [(n / pool * 100) if (n and pool) else None for n in n_refs]
    uncovered = [(pool - n) if (n and pool) else None for n in n_refs]
    # per-instance question count, pooled over the models of a run (same bank -> same list)
    nq_mean = []
    for r in per_run:
        first = next(iter(r["models"].values()))
        nq = [x for x in first["n_q"] if x]
        nq_mean.append(statistics.mean(nq) if nq else None)
    coverage = {
        "pool": pool,
        "refs_with_questions": _summary(n_refs),
        "refs_with_questions_pct": _summary(cov_pct),
        "refs_without_questions": _summary(uncovered),
        "bank_size": _summary(n_bank),
        "questions_per_covered_ref": _summary(q_per_ref),
        "questions_per_scored_sample": _summary(nq_mean),
    }

    # ---- ranking stability --------------------------------------------------
    rank_keys = [k for k in (rank_models or model_keys) if k in model_keys]
    orders, ranks = [], {k: [] for k in rank_keys}
    for r in per_run:
        avail = [k for k in rank_keys if k in r["models"]]
        if len(avail) != len(rank_keys):
            continue
        order = sorted(avail, key=lambda k: -r["models"][k]["qa"])
        orders.append(tuple(order))
        for i, k in enumerate(order):
            ranks[k].append(i + 1)
    modal = Counter(orders).most_common(1)[0] if orders else None
    ranking = {
        "models": rank_keys,
        "n_runs": len(orders),
        "modal_order": [labels.get(k, k) for k in modal[0]] if modal else None,
        "modal_share": (modal[1] / len(orders)) if modal else None,
        "distinct_orders": len(set(orders)),
        "mean_tau_vs_modal": (statistics.mean(_kendall_tau(list(modal[0]), list(o)) for o in orders)
                              if modal else None),
        "per_model_ranks": {labels.get(k, k): {"ranks": ranks[k],
                                               "modal_rank": Counter(ranks[k]).most_common(1)[0][0] if ranks[k] else None,
                                               "n_distinct": len(set(ranks[k]))}
                            for k in rank_keys},
    }

    return {"dataset": dataset, "n_runs": len(per_run),
            "runs": [r["run"] for r in per_run],
            "meta": per_run[-1]["meta"],
            "accuracy": acc_stats, "coverage": coverage, "ranking": ranking}


# ── rendering ─────────────────────────────────────────────────────────────────

def _f(x, nd=2, dash="--"):
    return dash if x is None else f"{x:.{nd}f}"


def render_text(results):
    out = []
    for res in results:
        ds = res["dataset"]
        out.append(f"{DATASET_LABEL.get(ds, ds)}: {res['n_runs']} independent runs "
                   f"({', '.join(res['runs'])})")
        out.append("=" * 100)
        out.append("QA accuracy (%) across runs                                    | BLEU-4 (must be constant)")
        out.append(f"{'model':<14}{'mean':>8}{'SD':>8}{'min':>8}{'max':>8}{'range':>8}{'CV':>8}"
                   f"{'~CI/2':>8}  | {'mean':>8}{'SD':>8}")
        for k, s in res["accuracy"].items():
            qa, bl = s["qa"], s["bleu4"]
            out.append(f"{s['label']:<14}{_f(qa['mean']):>8}{_f(qa['sd']):>8}{_f(qa['min']):>8}"
                       f"{_f(qa['max']):>8}{_f(qa['range']):>8}{_f(qa['cv'], 4):>8}"
                       f"{_f(s['mean_ci_half_width']):>8}  | {_f(bl['mean']):>8}{_f(bl['sd'], 4):>8}")
        out.append("")
        out.append("  SD    = sample SD across the independent runs (the pipeline noise).")
        out.append("  ~CI/2 = mean half-width of the within-run bootstrap 95% CI over instances")
        out.append("          (the sampling noise the table already reports).")
        out.append("")

        c = res["coverage"]
        out.append("Coverage of the question bank across runs")
        out.append(f"{'quantity':<34}{'mean':>10}{'SD':>10}{'min':>10}{'max':>10}")
        rows = [("references with >=1 question", c["refs_with_questions"], 1),
                ("  ... as % of the test split", c["refs_with_questions_pct"], 2),
                ("references with 0 questions", c["refs_without_questions"], 1),
                ("questions admitted (bank size)", c["bank_size"], 1),
                ("questions / covered reference", c["questions_per_covered_ref"], 3),
                ("questions / scored sample", c["questions_per_scored_sample"], 3)]
        for name, s, nd in rows:
            if not s:
                continue
            out.append(f"{name:<34}{_f(s['mean'], nd):>10}{_f(s['sd'], nd):>10}"
                       f"{_f(s['min'], nd):>10}{_f(s['max'], nd):>10}")
        out.append(f"  test-split size (coverage denominator): {c['pool']}")
        out.append("")

        r = res["ranking"]
        out.append(f"Ranking stability (models ordered by QA, {r['n_runs']} runs)")
        out.append(f"  modal order   : {' > '.join(r['modal_order']) if r['modal_order'] else '--'}")
        out.append(f"  reproduced in : {_f((r['modal_share'] or 0) * 100, 1)}% of runs "
                   f"({r['distinct_orders']} distinct orderings)")
        out.append(f"  mean Kendall tau vs modal order: {_f(r['mean_tau_vs_modal'], 3)}")
        for label, d in r["per_model_ranks"].items():
            out.append(f"    {label:<12} rank {d['modal_rank']}  observed: {d['ranks']}")
        out.append("")
        out.append("")
    return "\n".join(out)


def render_latex(results):
    out = ["% Run-to-run stability of the QA pipeline (generated by qa_stability_report.py).",
           "\\begin{table}[t]", "\\centering", "\\small",
           "\\begin{tabular}{l r r r r}", "\\toprule",
           "\\textbf{Model} & \\textbf{QA \\%} & $\\sigma$ & Range & CV \\\\"]
    for res in results:
        out.append("\\midrule")
        out.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{{DATASET_LABEL.get(res['dataset'], res['dataset'])}}} "
                   f"({res['n_runs']} runs)}} \\\\")
        out.append("\\midrule")
        for k, s in res["accuracy"].items():
            qa = s["qa"]
            out.append(f"{s['label']} & {_f(qa['mean'])} & {_f(qa['sd'])} & "
                       f"{_f(qa['min'])}--{_f(qa['max'])} & {_f(qa['cv'], 4)} \\\\")
        c = res["coverage"]
        cov, bank = c["refs_with_questions_pct"], c["bank_size"]
        if cov and bank:
            out.append("\\addlinespace")
            out.append(f"\\emph{{coverage (\\% refs)}} & {_f(cov['mean'])} & {_f(cov['sd'])} & "
                       f"{_f(cov['min'])}--{_f(cov['max'])} & {_f(cov['cv'], 4)} \\\\")
            out.append(f"\\emph{{bank size}} & {_f(bank['mean'], 1)} & {_f(bank['sd'], 1)} & "
                       f"{_f(bank['min'], 0)}--{_f(bank['max'], 0)} & {_f(bank['cv'], 4)} \\\\")
    out += ["\\bottomrule", "\\end{tabular}",
            "\\caption{Run-to-run stability of the QA content score. Each run regenerates the "
            "question bank and re-answers it end to end against the same baseline predictions; "
            "$\\sigma$ is the sample standard deviation across runs. The variation comes from "
            "the second question-generation pass, which is sampled at temperature $0.9$, and "
            "from non-deterministic batching in the inference server.}",
            "\\label{tab:stability}", "\\end{table}"]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Run-to-run variability of the QA baseline scores.")
    p.add_argument("--root", type=Path, default=ROOT, help="Sweep root (holds run01/, run02/, ...).")
    p.add_argument("--datasets", nargs="+", default=["phoenix", "csl"])
    p.add_argument("--rank-models", nargs="+", default=["c2rl", "cico", "fla_llm", "gfslt_vlp", "signcl"],
                   help="Models entering the ranking-stability analysis (default: all but SingleStream).")
    p.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples for the within-run CI.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--include-partial", action="store_true",
                   help="Also aggregate repeats still in flight (no .done marker), "
                        "for a live progress peek, not for the reported numbers.")
    args = p.parse_args()

    results = [r for r in (analyse_dataset(args.root, ds, args.rank_models, args.n_boot,
                                           args.seed, args.include_partial)
                           for ds in args.datasets) if r]
    if not results:
        sys.exit(f"No finished runs under {args.root} (expected {args.root}/run*/<dataset>/<llm>/results.json).")

    text = render_text(results) + render_latex(results) + "\n"
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "stability_table.txt").write_text(text, encoding="utf-8")
    (args.root / "stability.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(text)
    print(f"-> {args.root}/stability_table.txt | stability.json")


if __name__ == "__main__":
    main()
