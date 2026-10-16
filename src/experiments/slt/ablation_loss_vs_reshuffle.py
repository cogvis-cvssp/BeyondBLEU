#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# ablation_loss_vs_reshuffle.py: does input corruption destroy CONCEPTS or just
# RESHUFFLE tokens? The per-dataset numbers behind Fig. structdiff.
#
# For each corruption condition, from the decoded predictions we compute (vs the
# reference, as % of the model's baseline):
#   * reference-word RECALL, split content vs function POS  (coverage: which words
#     still surface; a loss signal, content-specific)
#   * 4-gram PRECISION                                      (local ordering/fluency)
# which combined_loss_vs_reshuffle.py plots in a coverage(y) vs ordering(x) plane.
# Temporal shuffling keeps recall but loses 4-gram precision (reshuffle); Gaussian
# noise collapses CONTENT recall while function recall survives (concept loss).
#
# Uses the PosTagger lemma+POS tagger and sacrebleu n-gram precisions. spaCy, NO LLM.
# Run in the SLT env (PY_SLT).
#
# OUTPUTS (results/main/ablation_loss_vs_reshuffle[_csl]/, one dir per dataset):
#   <model>_loss_vs_reshuffle.csv   per-condition raw + retention metrics
#   loss_vs_reshuffle_summary.csv   the aggregated (mean ± sd across models) points
#
# USAGE (SLT env):
#   python src/experiments/slt/ablation_loss_vs_reshuffle.py
#   python src/experiments/slt/ablation_loss_vs_reshuffle.py --dataset csl
#   python src/experiments/slt/ablation_loss_vs_reshuffle.py --models gfslt_vlp
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

from slt_predictions import AblationPredictionsLoader  # noqa: E402  # type: ignore[import-not-found]
from pos_retention import CONTENT_POS, FUNCTION_POS, PosTagger  # noqa: E402  # type: ignore[import-not-found]

OUT_DIR = bootstrap.REPO / "results" / "main" / "ablation_loss_vs_reshuffle"
PRED_ROOT = bootstrap.SLT_PREDICTIONS_DIR

# Condition order + compact labels (the rows of the retention heatmaps).
_COND_ORDER = ["baseline", "temporal_shuffle_frames",
               "mask_hands", "mask_face", "mask_face_hands",
               "gaussian_noise"]
_COND_LABEL = {"temporal_shuffle_frames": "shuffle", "gaussian_noise": "gauss",
               "baseline": "baseline",
               "mask_hands": "mask-hands", "mask_face": "mask-face",
               "mask_face_hands": "mask-F+H"}
# sacrebleu tokenizer per dataset language (13a for German, zh for Chinese).
_TOKENIZE = {"phoenix": "13a", "csl": "zh"}
# spaCy pipeline per dataset language. The zh models carry no lemmatizer, so
# PosTagger falls back to the surface form, which is fine for Chinese (no inflection).
_SPACY = {"phoenix": "de_dep_news_trf", "csl": "zh_core_web_trf"}

# CSL-Daily hypotheses come off the mBART zh tokenizer with a space between every
# character ("我 想 吃 米 饭"), while the references are written normally ("我想吃米饭").
# Both sides must reach the zh word segmenter in the same unspaced form: given the
# spaced text spaCy tags every character as its own token, so a reference word like
# 面条 can never match the prediction's 面 + 条 and lemma recall collapses for reasons
# unrelated to the ablation. Strip whitespace adjacent to any CJK character (this also
# closes "5 岁" -> "5岁", the normal orthography).
_CJK = r"㐀-䶿一-鿿豈-﫿　-〿＀-￯"
_SPACE_BEFORE_CJK = re.compile(rf"\s+(?=[{_CJK}])")
_SPACE_AFTER_CJK = re.compile(rf"(?<=[{_CJK}])\s+")


def _despace_cjk(text: str) -> str:
    return _SPACE_AFTER_CJK.sub("", _SPACE_BEFORE_CJK.sub("", text or "")).strip()


def _normalizer(dataset: str):
    """Per-dataset text normalisation applied to BOTH references and predictions
    before tagging/scoring (identity for phoenix)."""
    return _despace_cjk if dataset == "csl" else (lambda t: (t or "").strip())


def _group_recall(ref_tags, pred_all, group):
    """Reference-lemma recall over a POS group: |ref∩pred| / |ref| (None if the ref
    has no lemma of that group). pred_all pools all predicted lemmas (POS-agnostic)."""
    ref = set().union(*[v for k, v in ref_tags.items() if k in group]) if \
        any(k in group for k in ref_tags) else set()
    return (len(ref & pred_all) / len(ref)) if ref else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    arr = np.asarray(xs, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))


def _compute(model, loader, tagger, conds, tokenize, norm=None):
    from sacrebleu.metrics import BLEU
    bleu = BLEU(tokenize=tokenize)
    content, function = set(CONTENT_POS), set(FUNCTION_POS)
    norm = norm or (lambda t: t)
    refs = {s: norm(t) for s, t in loader.references(model).items()}
    sids = sorted(refs)
    preds_by_cond = {c: {s: norm(t) for s, t in loader.predictions(model, c).items()}
                     for c in conds}
    # pre-tag references + all predictions (cached on disk)
    texts = [refs[s] for s in sids]
    for c in conds:
        pr = preds_by_cond[c]
        texts += [pr[s] for s in sids if s in pr]
    print(f"[{model}] tagging {len(set(texts))} unique sentences ...", flush=True)
    tagger.tag_many(texts)
    tagger.save()
    ref_tags = {s: tagger.tag(refs[s]) for s in sids}

    out = []
    for c in conds:
        pr = preds_by_cond[c]
        ss = [s for s in sids if s in pr]
        if not ss:
            continue
        crec, frec = [], []
        for s in ss:
            pt = tagger.tag(pr[s])
            pred_all = set().union(*pt.values()) if pt else set()
            crec.append(_group_recall(ref_tags[s], pred_all, content))
            frec.append(_group_recall(ref_tags[s], pred_all, function))
        res = bleu.corpus_score([pr[s] for s in ss], [[refs[s] for s in ss]])
        out.append({"condition": c, "label": _COND_LABEL.get(c, c), "n": len(ss),
                    "content_recall": _mean(crec), "function_recall": _mean(frec),
                    "p1": res.precisions[0], "p4": res.precisions[3], "bleu4": res.score})
    return out


def _add_retention(rows):
    base = next((r for r in rows if r["condition"] == "baseline"), None)
    if base is None:
        raise SystemExit("baseline condition required to compute retention.")
    for r in rows:
        r["is_baseline"] = r["condition"] == "baseline"
        r["content_ret"] = 100.0 * r["content_recall"] / base["content_recall"]
        r["function_ret"] = 100.0 * r["function_recall"] / base["function_recall"]
        r["p4_ret"] = 100.0 * r["p4"] / base["p4"] if base["p4"] else 0.0
    return rows


def _aggregate_across_models(model_rows, cond_order):
    by_condition = {c: [] for c in cond_order}
    for model, rows in model_rows.items():
        for row in rows:
            by_condition.setdefault(row["condition"], []).append(row)

    agg_rows = []
    for condition in cond_order:
        rows = by_condition.get(condition, [])
        if not rows:
            continue

        x_values = [r["p4_ret"] for r in rows]
        content_values = [r["content_ret"] for r in rows]
        function_values = [r["function_ret"] for r in rows]

        x_mean, x_std = _mean_std(x_values)
        content_mean, content_std = _mean_std(content_values)
        function_mean, function_std = _mean_std(function_values)

        agg_rows.append({
            "condition": condition,
            "label": _COND_LABEL.get(condition, condition),
            "n_models": len(rows),

            "x_mean": x_mean,
            "x_std": x_std,

            "content_mean": content_mean,
            "content_std": content_std,

            "function_mean": function_mean,
            "function_std": function_std,

            "is_baseline": condition == "baseline",
        })

    # A condition whose predictions are missing for some model would otherwise be
    # averaged over a different model set than its neighbours with no visible sign of
    # it. Say so in the marker label instead (matters while a run is still in flight).
    if agg_rows:
        full = max(r["n_models"] for r in agg_rows)
        for r in agg_rows:
            if r["n_models"] < full:
                r["label"] = f"{r['label']} ({r['n_models']}/{full} models)"
    return agg_rows


def main() -> None:
    p = argparse.ArgumentParser(description="Concept loss vs token reshuffling under input corruption.")
    p.add_argument("--dataset", choices=["phoenix", "csl"], default="phoenix")
    p.add_argument("--models", nargs="+", default=None,
                   help="Model names to include; defaults to all models with baseline predictions.")
    p.add_argument("--spacy-model", default=None,
                   help="spaCy pipeline for lemma+POS; defaults to the dataset's language "
                        "(de_dep_news_trf for phoenix, zh_core_web_trf for csl).")
    p.add_argument("--pred-root", type=Path, default=PRED_ROOT)
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Output dir; defaults to results/main/ablation_loss_vs_reshuffle[_csl].")
    args = p.parse_args()
    # Dataset-scoped defaults: the two languages need different taggers, and each
    # dataset gets its own output dir + tag cache so a csl run cannot overwrite the
    # phoenix figure or mix zh tags into the de cache.
    tag = "" if args.dataset == "phoenix" else f"_{args.dataset}"
    args.spacy_model = args.spacy_model or _SPACY[args.dataset]
    args.out_dir = args.out_dir or OUT_DIR.with_name(OUT_DIR.name + tag)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    loader = AblationPredictionsLoader(args.pred_root, dataset=args.dataset)
    tagger = PosTagger(args.spacy_model,
                       cache_path=bootstrap.REPO / "results" / f"pos_tok_cache{tag}.json")
    tok = _TOKENIZE.get(args.dataset, "13a")

    models = args.models or loader.models()
    if not models:
        raise SystemExit("No models with baseline predictions were found.")

    per_model_rows = {}
    for mdl in models:
        avail = set(loader.conditions(mdl))
        conds = [c for c in _COND_ORDER if c in avail]
        if "baseline" not in conds:
            print(f"  [skip] {mdl}: no baseline predictions.")
            continue
        rows = _add_retention(_compute(mdl, loader, tagger, conds, tok,
                                       norm=_normalizer(args.dataset)))
        per_model_rows[mdl] = rows
        # dump per-condition metrics for traceability
        with open(args.out_dir / f"{mdl}_loss_vs_reshuffle.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "condition",
                "n",
                "content_recall",
                "function_recall",
                "p1",
                "p4",
                "bleu4",
                "content_ret",
                "function_ret",
                "p4_ret",
            ])

            for r in rows:
                w.writerow([
                    r["condition"],
                    r["n"],
                    f"{r['content_recall']:.4f}",
                    f"{r['function_recall']:.4f}",
                    f"{r['p1']:.2f}",
                    f"{r['p4']:.2f}",
                    f"{r['bleu4']:.2f}",
                    f"{r['content_ret']:.1f}",
                    f"{r['function_ret']:.1f}",
                    f"{r['p4_ret']:.1f}",
                ])

    agg_rows = _aggregate_across_models(per_model_rows, _COND_ORDER)
    summary = args.out_dir / "loss_vs_reshuffle_summary.csv"
    with open(summary, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "condition",
            "label",
            "n_models",
            "x_mean",
            "x_std",
            "content_mean",
            "content_std",
            "function_mean",
            "function_std",
        ])

        for r in agg_rows:
            w.writerow([
                r["condition"],
                r["label"],
                r["n_models"],
                f"{r['x_mean']:.2f}",
                f"{r['x_std']:.2f}",
                f"{r['content_mean']:.2f}",
                f"{r['content_std']:.2f}",
                f"{r['function_mean']:.2f}",
                f"{r['function_std']:.2f}",
            ])
    print(f"-> {summary}")


if __name__ == "__main__":
    main()
