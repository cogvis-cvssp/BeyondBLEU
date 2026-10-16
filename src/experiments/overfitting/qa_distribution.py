#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# qa_distribution.py: per-instance distributions of sentence BLEU-4 and QA accuracy
# (Fig. performancedist), and the values per-segment QA accuracy can take at all.
#
# Fig. performancedist overlays, per model, the sentence BLEU-4 and per-segment QA
# histograms over the SAME question-bearing instances. Sentence BLEU-4 is computed from
# the decoded predictions when they are on disk and read from the text-free
# sentence_bleu_baseline_<dataset>.csv otherwise.
#
# The supporting pmf figure shows why QA is a coarse per-segment quantity:
#   (top)    the DISCRETE probability mass function of qa_acc, drawn as bars at the
#            attainable values: qa_acc = k/n_q is a rational with a small denominator,
#            so equal-width bins would invent density between spikes that cannot occur.
#   (bottom) the distribution of n_q, the number of QC-admitted questions per reference,
#            which sets the attainable grid (n_q = 5 means 20-point resolution).
# The point mass at 0 is by design: the `not stated` sentinel lets the answerer decline
# instead of guessing, so a prediction that conveys none of the reference's content
# scores 0 rather than chance.
#
# OUTPUTS (results/main/overfitting/)
#   qa_bleu_per_model.png             Fig. performancedist
#   sentence_bleu_baseline_<ds>.csv   sentence BLEU-4 per baseline prediction (no text)
#   qa_value_distribution.png         the pmf + n_q panels
#   qa_value_distribution.csv         pooled per-dataset value counts
#   qa_distribution_summary.csv       per (dataset, model) mean / %at0 / %at1 / tie rate
#
# USAGE (seconds, no LLM)
#   python src/experiments/overfitting/qa_distribution.py
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

import numpy as np  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")

import slt_corpus as sc  # noqa: E402  # type: ignore[import-not-found]
from ablation_scores import AblationQAScoresLoader, QA_RUN_DIRS  # noqa: E402  # type: ignore[import-not-found]
from metrics import sentence_bleu_for_lang  # noqa: E402  # type: ignore[import-not-found]
from model_registry import DISPLAY_ORDER, models_for  # noqa: E402  # type: ignore[import-not-found]
from overfitting_views import (  # noqa: E402  # type: ignore[import-not-found]
    plot_qa_bleu_per_model, plot_qa_distribution,
)

OUT_DIR = bootstrap.REPO / "results" / "main" / "overfitting"
DS_LABEL = {"phoenix": "Phoenix-2014T", "csl": "CSL-Daily"}


def pairwise_tie_rate(values: Sequence[float]) -> float:
    """Fraction of unordered segment PAIRS carrying an equal score.

    The statistic that actually characterises ties. (1 - n_distinct/n) is NOT a tie
    rate: with a few dozen distinct values over thousands of observations it reads ~99%
    while the real pairwise rate is far lower.
    """
    n = len(values)
    if n < 2:
        return 0.0
    counts = Counter(np.round(values, 6))
    tied = sum(k * (k - 1) // 2 for k in counts.values())
    return tied / (n * (n - 1) // 2)


def n_questions(dataset: str, teacher: str | None) -> Dict[str, int]:
    """{sample_id: n_q} from the QA run's per-sample records."""
    loader = AblationQAScoresLoader(bootstrap.REPO / "results" / "main")
    run = loader.run_dir(dataset, teacher)
    res = json.loads((run / "results.json").read_text(encoding="utf-8"))
    out: Dict[str, int] = {}
    for entry in res.get("models", []):
        for cond in entry.get("conditions", []):
            if cond.get("condition") != "baseline":
                continue
            for p in cond.get("per_sample", []):
                if p.get("n_q") is not None:
                    out[p["sample_id"]] = int(p["n_q"])
    return out


def per_instance_metrics(dataset: str, per_sample: Dict[str, Dict[str, float]]
                         ) -> Dict[str, Dict[str, List[float]]]:
    """{model_label: {"QA": [...], "BLEU": [...]}} on 0-100, over the SAME instances.

    Restricted to segments carrying a QC-admitted question, so the two distributions in a
    panel describe one population rather than two different ones.
    """
    sent_bleu = sentence_bleu_for_lang(sc.lang_of(dataset))
    labels = models_for(dataset)
    cached = _read_sentence_bleu(dataset)
    fresh: Dict[str, List[tuple]] = {}
    out: Dict[str, Dict[str, List[float]]] = {}
    for model, qa in sorted(per_sample.items()):
        path = (bootstrap.SLT_PREDICTIONS_DIR / model / "ablation_predictions"
                / dataset / "baseline.json")
        if path.exists():
            preds = json.loads(path.read_text(encoding="utf-8")).get("predictions", [])
            fresh[model] = [(r["sample_id"], sent_bleu(r["prediction"], r["reference"]))
                            for r in preds]
        scored = fresh.get(model, cached.get(model, []))
        rows = [(qa[sid] * 100.0, b) for sid, b in scored if sid in qa]
        if rows:
            out[labels.get(model, model)] = {"QA": [q for q, _ in rows],
                                             "BLEU": [b for _, b in rows]}
    if fresh:
        _write_sentence_bleu(dataset, {**cached, **fresh})
    return out


# Sentence BLEU-4 of each baseline prediction, cached without any text so the figure
# rebuilds when the (unreleased) predictions are not on disk. Refreshed whenever they are.
def _sentence_bleu_path(dataset: str) -> Path:
    return OUT_DIR / f"sentence_bleu_baseline_{dataset}.csv"


def _read_sentence_bleu(dataset: str) -> Dict[str, List[tuple]]:
    p = _sentence_bleu_path(dataset)
    out: Dict[str, List[tuple]] = {}
    if p.exists():
        with p.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out.setdefault(r["model"], []).append((r["sample_id"], float(r["sentence_bleu"])))
    return out


def _write_sentence_bleu(dataset: str, scored: Dict[str, List[tuple]]) -> None:
    with _sentence_bleu_path(dataset).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "sample_id", "sentence_bleu"])
        for model in sorted(scored):
            for sid, b in scored[model]:
                w.writerow([model, sid, repr(float(b))])


def _write_csv(path: Path, rows: Sequence[Dict]) -> None:
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Per-instance BLEU-4 and QA distributions (Fig. performancedist).")
    p.add_argument("--datasets", nargs="+", default=["phoenix", "csl"],
                   choices=list(QA_RUN_DIRS))
    p.add_argument("--teacher", default="qwen2.5-32b", help="LLM subdirectory of the QA scores.")
    p.add_argument("--bin-width", type=float, default=5.0,
                   help="Common bin width for the overlaid per-model QA/BLEU histograms.")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    spec: Dict[str, Dict] = {}
    value_rows: List[Dict] = []
    summary: List[Dict] = []
    per_model: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for dataset in args.datasets:
        labels = models_for(dataset)
        per_sample = AblationQAScoresLoader(bootstrap.REPO / "results" / "main").per_sample(
            dataset, condition="baseline", teacher=args.teacher)
        if not per_sample:
            print(f"  [skip] {dataset}: no per-sample QA records.")
            continue
        nq = n_questions(dataset, args.teacher)
        per_model[dataset] = per_instance_metrics(dataset, per_sample)

        pooled: List[float] = []
        for model, qa in sorted(per_sample.items()):
            vals = np.array(list(qa.values()), dtype=float)
            pooled += list(vals)
            summary.append({
                "dataset": dataset, "model": labels.get(model, model), "n": len(vals),
                "mean_qa": round(100 * float(vals.mean()), 2),
                "pct_at_0": round(100 * float((vals == 0).mean()), 2),
                "pct_at_1": round(100 * float((vals == 1).mean()), 2),
                "distinct_values": int(len(np.unique(vals))),
                "pairwise_tie_rate": round(100 * pairwise_tie_rate(vals), 2)})
        arr = np.array(pooled, dtype=float)
        summary.append({
            "dataset": dataset, "model": "POOLED", "n": len(arr),
            "mean_qa": round(100 * float(arr.mean()), 2),
            "pct_at_0": round(100 * float((arr == 0).mean()), 2),
            "pct_at_1": round(100 * float((arr == 1).mean()), 2),
            "distinct_values": int(len(np.unique(arr))),
            "pairwise_tie_rate": round(100 * pairwise_tie_rate(arr), 2)})

        counts = Counter(np.round(arr, 6))
        for v, c in sorted(counts.items()):
            value_rows.append({"dataset": dataset, "qa_acc": float(v), "count": c,
                               "pct": round(100 * c / len(arr), 4)})
        # n_q is a property of the reference, so count it once per sample id.
        nq_counts = Counter(nq.values())
        spec[dataset] = {
            "values": [float(v) for v in sorted(counts)],
            "pct": [100 * counts[v] / len(arr) for v in sorted(counts)],
            "nq": {int(k): v for k, v in sorted(nq_counts.items())},
            "pct_at_0": 100 * float((arr == 0).mean()),
            "pct_at_1": 100 * float((arr == 1).mean()),
            "n_models": len(per_sample),
        }
        print(f"[{dataset}] pooled n={len(arr)}  mean={100 * arr.mean():.1f}%  "
              f"at 0: {100 * (arr == 0).mean():.1f}%  at 1: {100 * (arr == 1).mean():.1f}%  "
              f"distinct={len(np.unique(arr))}  pairwise ties="
              f"{100 * pairwise_tie_rate(arr):.1f}%  median n_q={np.median(list(nq.values())):.0f}")

    _write_csv(args.out_dir / "qa_value_distribution.csv", value_rows)
    _write_csv(args.out_dir / "qa_distribution_summary.csv", summary)
    if spec:
        out = args.out_dir / "qa_value_distribution.png"
        plot_qa_distribution(spec, out, ds_labels=DS_LABEL)
        print(f"  -> {out}")
    per_model = {d: v for d, v in per_model.items() if v}
    if per_model:
        out = args.out_dir / "qa_bleu_per_model.png"
        plot_qa_bleu_per_model(per_model, out, model_order=DISPLAY_ORDER,
                               ds_labels=DS_LABEL, bin_width=args.bin_width)
        print(f"  -> {out}")


if __name__ == "__main__":
    main()
