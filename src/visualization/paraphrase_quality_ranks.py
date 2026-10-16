#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# paraphrase_quality_ranks.py: Fig. oprank, alignment of automatic metrics with human
# paraphrase-quality judgments on OPUS-Parcus.
#
# 3x1 grid: one row per correlation coefficient (Pearson r, Spearman rho, Kendall
# tau). Within each row the x-axis is the language group; each language shows two
# bars: BLEU-4 (blue) and QA content preservation (violet). Higher = better
# tracking of the human annot_score. Palette + darkgrid style are shared with
# paraphrase_quality_alignment.py via plot_style.py.
#
# Data is loaded per LLM from results/main/opusparcus_quality/<slug>/results.json
# (see opusparcus_data.py).
#
# OUTPUT: results/main/opusparcus_quality/<slug>/paraphrase_quality_ranks.png
#
# USAGE:
#   python src/visualization/paraphrase_quality_ranks.py                  # qwen2.5-32b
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
    BLEU_COLOR, QA_COLOR, METRIC_LABELS, set_style,
)
from opusparcus_data import (  # noqa: E402  # type: ignore[import-not-found]
    CORR_KEYS, OUT_DIR, load_model_stats, model_run_dir, ordered_langs,
)

TITLE = "Alignment with Human Content Similarity Evaluation"

# The figure is printed one column wide in a two-column paper, so it is reduced
# hard: type is scaled up to stay legible at that size. The LLM and corpus are left
# to the caption, so the colour key sits directly under a one-line title.
FONT_SCALE = 1.25


def plot_ranks(stats: dict, title: str = TITLE, out: Path | None = None):
    """Render the 3x1 grouped-bar ranks figure. Returns the matplotlib Figure."""
    set_style(scale=FONT_SCALE)
    langs = ordered_langs(stats)
    L = stats["langs"]
    x = np.arange(len(langs))
    width = 0.38

    # Compressed vertically: three panels of six short bars do not need
    # the height, and the figure is one column wide, so its printed height is what it
    # costs the layout.
    fig, axes = plt.subplots(len(CORR_KEYS), 1, sharex=True,
                             figsize=(5, 4.2))

    handles = None
    for ax, (key, label) in zip(axes, CORR_KEYS):
        bleu = [L[l]["bleu"][key] for l in langs]
        qa = [L[l]["qa"][key] for l in langs]
        b1 = ax.bar(x - width / 2, bleu, width, color=BLEU_COLOR,
                    edgecolor="white", linewidth=0.5, label=METRIC_LABELS["BLEU"])
        b2 = ax.bar(x + width / 2, qa, width, color=QA_COLOR,
                    edgecolor="white", linewidth=0.5, label=METRIC_LABELS["QA"])
        handles = [b1, b2]
        ax.bar_label(b1, fmt="%.2f", fontsize=7.6, padding=1.5)
        ax.bar_label(b2, fmt="%.2f", fontsize=7.6, padding=1.5)
        top = max([v for v in bleu + qa if v is not None] or [1.0])
        ax.set_ylim(0, top * 1.20)
        ax.set_ylabel(label)
        ax.margins(x=0.015)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([l.upper() for l in langs])
    axes[-1].set_xlabel("Language")

    # Colour key labelling the two metrics (shared, directly below the title).
    fig.legend(handles=handles, labels=[METRIC_LABELS["BLEU"], METRIC_LABELS["QA"]],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.962),
               fontsize=9.5, columnspacing=1.4, handlelength=1.2)

    # Single-line title: the LLM and corpus are stated in the caption. The panel
    # top is set by subplots_adjust AFTER tight_layout rather than by its `rect`,
    # because tight_layout also reserves room for the suptitle and the two together
    # left a band of empty figure between the colour key and the first panel.
    fig.suptitle(title, fontsize=12.5, y=0.995)
    fig.tight_layout(h_pad=0.25)
    fig.subplots_adjust(top=0.878)

    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        print(f"Saved -> {out}")
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description="OPUS-Parcus metric-vs-human ranks figure.")
    p.add_argument("--model", default="qwen2.5-32b",
                   help="LLM whose results/ run to plot (default: qwen2.5-32b, the paper's).")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR,
                   help="opusparcus_quality outputs root (per-model subdirs).")
    p.add_argument("--out", type=Path, default=None,
                   help="Figure path (default: <out-dir>/<slug>/paraphrase_quality_ranks.png).")
    args = p.parse_args()

    stats = load_model_stats(args.model, out_dir=args.out_dir)
    print(f"model={stats['model']}  source={stats['source']}  "
          f"langs={ordered_langs(stats)}")
    out = args.out or (model_run_dir(args.model, args.out_dir) / "paraphrase_quality_ranks.png")
    plot_ranks(stats, out=out)


if __name__ == "__main__":
    main()
