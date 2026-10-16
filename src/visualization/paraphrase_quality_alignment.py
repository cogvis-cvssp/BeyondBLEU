#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# paraphrase_quality_alignment.py: Fig. opsim, metric sensitivity to human content
# similarity on OPUS-Parcus.
#
# x-axis = human quality (--x-mode bins -> Q1 bad .. Q4 good; --x-mode levels ->
# the seven raw annot_score values 1.0..4.0, i.e. the mean of the two annotators'
# 1-4 ratings); y-axis = mean metric score at that step. Two curves, QA content
# preservation (violet) and BLEU-4 (blue), show how each metric climbs with human-judged similarity. The bold
# mean ACROSS languages; the thick shaded band around it is +/-1 std across
# languages (the spread of the per-language values that make up each point), so a
# metric that separates the bands strongly AND consistently reads as a steep,
# tight curve. Faint traces show the individual languages. QA rises far more
# steeply than BLEU: it is far more sensitive to content similarity.
#
# Palette + darkgrid style are shared with paraphrase_quality_ranks.py via
# plot_style.py. Data is loaded per LLM from
# results/main/opusparcus_quality/<slug>/results.json (see opusparcus_data.py).
#
# OUTPUT: results/main/opusparcus_quality/<slug>/paraphrase_quality_alignment.png
#
# USAGE:
#   python src/visualization/paraphrase_quality_alignment.py                         # qwen2.5-32b, Q1..Q4 bins
#   python src/visualization/paraphrase_quality_alignment.py --model qwen2.5-32b --x-mode levels  # 7 raw score levels
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
import bootstrap  # noqa: E402  (sets sys.path + data paths; must import first)

import matplotlib  # noqa: E402
matplotlib.use("Agg")  # headless: render straight to PNG
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_style import (  # noqa: E402  # type: ignore[import-not-found]
    METRIC_COLORS, METRIC_LIGHT, METRIC_LABELS, set_style,
)
from opusparcus_data import (  # noqa: E402  # type: ignore[import-not-found]
    BIN_KEYS, BIN_LABELS, OUT_DIR, SCORE_LEVELS,
    load_model_stats, model_run_dir, ordered_langs,
)

TITLE = "Sensitivity to Content Similarity"

# Printed one column wide in a two-column paper, so type is scaled up to stay
# legible after reduction. The LLM, grain and language count are left to the caption.
FONT_SCALE = 1.25

# Per-metric normalized-record fields, per x-axis mode.
_FIELD = {
    "bins":   {"QA": "qa_bins",   "BLEU": "bleu_bins"},
    "levels": {"QA": "qa_levels", "BLEU": "bleu_levels"},
}


def _axis_spec(stats: dict, langs: list[str], x_mode: str):
    """Resolve the x categories / positions / labels for the chosen mode.
    Raises SystemExit if raw levels are requested but results.json has no per-instance
    rows."""
    L = stats["langs"]
    if x_mode == "levels":
        missing = [l for l in langs if "qa_levels" not in L[l]]
        if missing:
            raise SystemExit(
                "--x-mode levels needs the per-instance rows of results.json. "
                f"model {stats.get('model')!r} (source={stats.get('source')}) has no "
                f"per-score levels for {missing}. Run src/experiments/qa/opusparcus_quality.py "
                "to produce results.json, or use --x-mode bins.")
        cats = SCORE_LEVELS
        x = np.array(cats, dtype=float)
        labels = [f"{v:g}" for v in cats]
        xlabel = "Human annotation score  (mean of two annotators, 1–4)"
        pad = 0.18
    else:
        cats = BIN_KEYS
        x = np.arange(len(cats), dtype=float)
        labels = [BIN_LABELS[b] for b in cats]
        xlabel = "Human quality band"
        pad = 0.15
    return cats, x, labels, xlabel, pad


def plot_alignment(stats: dict, title: str = TITLE, out: Path | None = None,
                   x_mode: str = "bins"):
    """Render the mean-across-languages sensitivity curves with a spread band.
    x_mode="bins" -> Q1..Q4 bands; "levels" -> the seven raw annot_score values.
    Returns the matplotlib Figure."""
    set_style(scale=FONT_SCALE)
    langs = ordered_langs(stats)
    L = stats["langs"]
    cats, x, labels, xlabel, pad = _axis_spec(stats, langs, x_mode)
    field = _FIELD[x_mode]

    # Compressed vertically: the curves are read for their shape and separation, not
    # for precise values, so the panel does not need the height; it buys column space
    # back for the text.
    fig, ax = plt.subplots(figsize=(5 if x_mode == "levels" else 6.4, 3.3))

    for metric in ("QA", "BLEU"):
        color, light = METRIC_COLORS[metric], METRIC_LIGHT[metric]
        f = field[metric]
        # rows = languages, cols = categories; missing/None -> NaN (gap-safe).
        M = np.array([[(lambda v: np.nan if v is None else v)(L[l][f].get(c))
                       for c in cats] for l in langs], dtype=float)
        mean = np.nanmean(M, axis=0)
        sd = np.nanstd(M, axis=0)

        # faint per-language traces (the underlying distribution)
        for row in M:
            ax.plot(x, row, color=color, alpha=0.16, linewidth=0.9, zorder=1)
        # thick band = +/-1 std across languages
        ax.fill_between(x, mean - sd, mean + sd, color=light, alpha=0.45,
                        linewidth=0, zorder=2)
        # mean curve
        ax.plot(x, mean, color=color, linewidth=2.6, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=0.7, zorder=3,
                label=METRIC_LABELS[metric])

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_xlabel(xlabel)
    # Wrapped: a rotated label's vertical extent is its longest line, and the
    # one-line form does not fit the compressed height.
    ax.set_ylabel("Mean metric score\n(QA %, BLEU-4 points)", linespacing=1.1)
    ax.set_ylim(0, None)
    ax.legend(loc="upper left")

    ax.set_title(title)
    fig.tight_layout()

    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        print(f"Saved -> {out}")
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description="OPUS-Parcus quality-band sensitivity figure.")
    p.add_argument("--model", default="qwen2.5-32b",
                   help="LLM whose results/ run to plot (default: qwen2.5-32b, the paper's).")
    p.add_argument("--x-mode", choices=["bins", "levels"], default="bins",
                   help="x-axis granularity: 'bins' = Q1..Q4 quality bands (default; "
                        "the paper's); 'levels' = the seven raw annot_score values "
                        "1.0..4.0.")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR,
                   help="opusparcus_quality outputs root (per-model subdirs).")
    p.add_argument("--out", type=Path, default=None,
                   help="Figure path (default: <out-dir>/<slug>/paraphrase_quality_alignment[_levels].png).")
    args = p.parse_args()

    stats = load_model_stats(args.model, out_dir=args.out_dir)
    print(f"model={stats['model']}  source={stats['source']}  "
          f"x_mode={args.x_mode}  langs={ordered_langs(stats)}")
    suffix = "_levels" if args.x_mode == "levels" else ""
    out = args.out or (model_run_dir(args.model, args.out_dir)
                       / f"paraphrase_quality_alignment{suffix}.png")
    plot_alignment(stats, out=out, x_mode=args.x_mode)


if __name__ == "__main__":
    main()
