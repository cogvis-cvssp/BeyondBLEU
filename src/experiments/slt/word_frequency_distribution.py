#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# word_frequency_distribution.py: rank-frequency (Zipf) curves of the spoken-language
# REFERENCE vocabulary, split content vs function POS (Figs. wordfreq_*).
#
# Companion to Fig. bleuretention: that figure shows BLEU-4 is disproportionately
# attributed to FUNCTION words; this one shows the vocabulary structure that makes that
# possible. Per dataset we tag the reference corpus, group word types by the same
# CONTENT_POS split the attribution figures use, and plot each group's word types
# sorted by frequency in descending order, as two overlaid semi-transparent curves:
#   * function words: FEW types, each very frequent (short, tall curve);
#   * content words:  MANY types, mostly rare (long, flat curve with a hapax tail).
# So an n-gram metric can score well by getting the small, high-frequency function
# vocabulary right, while the large rare content vocabulary barely moves the count.
#
# One figure per dataset and axis scaling (Phoenix-2014T = German, CSL-Daily =
# Chinese). Tagging is spaCy (de_dep_news_trf / zh_core_web_trf), cached on disk; NO
# LLM, no GPU. Reference corpora are the dataset annotations, defaulting to the TEST
# split, which is what the pos_distributions.csv "Reference" rows cover, so the two
# figures describe the same text.
#
# OUTPUTS (results/appendix/word_frequency/):
#   word_frequency_<dataset>.png          log-log curves   (Fig. wordfreq_<dataset>_log)
#   word_frequency_<dataset>_linear.png   linear curves    (Fig. wordfreq_<dataset>_lin)
#   word_frequency_<dataset>.csv          per-word rank/count/group (traceability)
#   word_frequency_summary.csv            per-(dataset, group) types/tokens/hapax summary
#
# USAGE (runs in seconds, in the SLT env, PY_SLT):
#   python src/experiments/slt/word_frequency_distribution.py
#   python src/experiments/slt/word_frequency_distribution.py --splits train dev test --scale linear
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import csv
import pickle
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pos_retention import PosTagger  # noqa: E402  # type: ignore[import-not-found]
from metric_attribution import CONTENT_POS  # noqa: E402  # type: ignore[import-not-found]
from word_frequency import default_groups, plot_word_frequency  # noqa: E402  # type: ignore[import-not-found]

OUT_DIR = bootstrap.REPO / "results" / "appendix" / "word_frequency"

# spaCy pipeline per dataset language (same choices as the other POS experiments).
_SPACY = {"phoenix": "de_dep_news_trf", "csl": "zh_core_web_trf"}
_DS_LABEL = {"phoenix": "Phoenix-2014T (German)", "csl": "CSL-Daily (Chinese)"}
# Tags that are not words, dropped before the content/function split.
_NON_WORD_POS = {"PUNCT", "X", "SPACE", "SYM", ""}


def _phoenix_sentences(ann_dir: Path, splits) -> list[str]:
    """German `translation` column of the PHOENIX-2014-T corpus CSVs."""
    out: list[str] = []
    for sp in splits:
        path = ann_dir / f"PHOENIX-2014-T.{sp}.corpus.csv"
        bootstrap.require(path, f"Phoenix {sp} annotations")
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="|"):
                text = (row.get("translation") or "").strip()
                if text:
                    out.append(text)
    return out


def _csl_sentences(label_dir: Path, splits) -> list[str]:
    """CSL-Daily sentences, reconstructed by joining label_char (CJK is unspaced)."""
    pkl = label_dir / "csl2020ct_v2.pkl"
    split_file = label_dir / "split_1.txt"
    bootstrap.require(pkl, "CSL-Daily sentence labels")
    bootstrap.require(split_file, "CSL-Daily split file")
    split_of = {}
    for line in split_file.read_text(encoding="utf-8").splitlines()[1:]:
        if "|" in line:
            name, sp = line.split("|")[:2]
            split_of[name.strip()] = sp.strip()
    with open(pkl, "rb") as f:
        info = pickle.load(f)["info"]
    want = set(splits)
    out: list[str] = []
    for rec in info:
        if split_of.get(rec["name"]) in want:
            text = "".join(rec.get("label_char") or []).strip()
            if text:
                out.append(text)
    return out


_LOADERS = {"phoenix": lambda splits: _phoenix_sentences(bootstrap.SLT_PHOENIX_ANNOTATIONS, splits),
            "csl": lambda splits: _csl_sentences(bootstrap.SLT_CSLDAILY_LABELS, splits)}


def _word_counts(sentences, tagger) -> tuple[Counter, Counter]:
    """Tag every sentence and count word types per group. Returns
    (content {word: count}, function {word: count})."""
    tagger.tag_many(sentences)
    tagger.save()
    content: Counter = Counter()
    function: Counter = Counter()
    for text in sentences:
        for word, pos in tagger.tag_tokens(text):
            if pos in _NON_WORD_POS or not word.strip():
                continue
            # Same split as the attribution figures: content = CONTENT_POS, and
            # everything else that survived the exclusions counts as function.
            (content if pos in CONTENT_POS else function)[word] += 1
    return content, function


def _dump_words(path: Path, content: Counter, function: Counter) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "rank", "word", "count"])
        for name, counts in (("content", content), ("function", function)):
            ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            for i, (word, n) in enumerate(ranked, start=1):
                w.writerow([name, i, word, n])


def _summary_rows(dataset: str, splits, content: Counter, function: Counter) -> list[dict]:
    rows = []
    for name, counts in (("content", content), ("function", function)):
        vals = sorted(counts.values(), reverse=True)
        tokens = sum(vals)
        rows.append({
            "dataset": dataset,
            "splits": "+".join(splits),
            "group": name,
            "types": len(vals),
            "tokens": tokens,
            "hapax_types": sum(1 for v in vals if v == 1),
            "hapax_pct_of_types": (100.0 * sum(1 for v in vals if v == 1) / len(vals)) if vals else 0.0,
            "top_count": vals[0] if vals else 0,
            "top10_share_pct": (100.0 * sum(vals[:10]) / tokens) if tokens else 0.0,
            "mean_count": (tokens / len(vals)) if vals else 0.0,
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(
        description="Content-vs-function word-frequency (Zipf) curves per dataset.")
    p.add_argument("--datasets", nargs="+", default=["phoenix", "csl"],
                   choices=["phoenix", "csl"])
    p.add_argument("--splits", nargs="+", default=["test"],
                   choices=["train", "dev", "test"],
                   help="Corpus splits to pool. Default: test (matches the "
                        "'Reference' rows of pos_distributions.csv).")
    p.add_argument("--scale", nargs="+", default=["loglog", "linear"],
                   choices=["loglog", "logx", "logy", "linear"],
                   help="Axis scalings to render, one figure each (default: loglog and "
                        "linear, the two the paper shows).")
    p.add_argument("--spacy-model", default=None,
                   help="Override the per-dataset spaCy pipeline.")
    p.add_argument("--no-annotate", action="store_true",
                   help="Do not label each group's most frequent word.")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary: list[dict] = []
    for dataset in args.datasets:
        sentences = _LOADERS[dataset](args.splits)
        if not sentences:
            print(f"  [skip] {dataset}: no sentences for splits {args.splits}.")
            continue
        model = args.spacy_model or _SPACY[dataset]
        # Own tag cache per dataset: the cache is keyed by sentence text only, so a
        # shared file would let one language's tagger answer for the other's.
        tagger = PosTagger(model, cache_path=bootstrap.REPO / "results" /
                           f"pos_tok_cache_words_{dataset}.json")
        print(f"[{dataset}] {len(sentences)} sentences ({'+'.join(args.splits)}), "
              f"tagging with {model} ...", flush=True)
        content, function = _word_counts(sentences, tagger)

        _dump_words(args.out_dir / f"word_frequency_{dataset}.csv", content, function)
        rows = _summary_rows(dataset, args.splits, content, function)
        summary += rows
        for r in rows:
            print(f"  {r['group']:8s} {r['types']:5d} types  {r['tokens']:6d} tokens  "
                  f"top={r['top_count']:4d}  hapax={r['hapax_pct_of_types']:.0f}%  "
                  f"top-10 share={r['top10_share_pct']:.0f}%")

        # Scale goes in the filename (except loglog) so the linear and log variants of a
        # dataset coexist instead of overwriting each other.
        for scale in args.scale:
            scale_tag = "" if scale == "loglog" else f"_{scale}"
            out_png = args.out_dir / f"word_frequency_{dataset}{scale_tag}.png"
            plot_word_frequency(
                default_groups(content, function), out_path=out_png, scale=scale,
                annotate_top=not args.no_annotate,
                title=(f"Reference word-frequency distribution by POS group: "
                       f"{_DS_LABEL[dataset]}, {'+'.join(args.splits)}"))
            plt.close("all")

    if summary:
        with open(args.out_dir / "word_frequency_summary.csv", "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            for r in summary:
                w.writerow({k: (f"{v:.1f}" if isinstance(v, float) else v)
                            for k, v in r.items()})
        print(f"\n-> figures + CSVs in {args.out_dir}")


if __name__ == "__main__":
    main()
