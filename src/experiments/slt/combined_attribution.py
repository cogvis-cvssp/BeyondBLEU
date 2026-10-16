#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# combined_attribution.py: Fig. bleuretention, one figure per dataset combining the
# gloss/text POS distributions with the BLEU-4 attribution, collapsed across models
# (from precomputed CSVs; no recompute, no GPU, no LLM).
#
# Rows (top to bottom):
#   (1) POS token frequency: sign GLOSS INPUT vs spoken TEXT OUTPUT.
#   (2) the content|function split of BLEU-4, averaged across models, with a
#       cross-model error bar on the split point.
#   (3) BLEU-4 attribution collapsed to a single heatmap row: per POS, mean +/-
#       std of BLEU-4 points across models (colour = mean % of model BLEU-4).
#
# Inputs (results/main/pos_bleu_attribution/, CSL-Daily under csl/):
#   pos_distributions.csv   row 1
#   bleu_attribution.csv    rows 2 + 3
#
# OUTPUT:
#   results/main/combined_attribution/combined_attribution.png       (--dataset phoenix)
#   results/main/combined_attribution_csl/combined_attribution.png   (--dataset csl)
#
# USAGE:
#   python src/experiments/slt/combined_attribution.py
#   python src/experiments/slt/combined_attribution.py --dataset csl
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pos_bleu_attribution import (  # noqa: E402  # type: ignore[import-not-found]
    MODEL_SHORT, filtered_pos_list, load_bleu_stats,
)
from metric_attribution import content_function_split  # noqa: E402  # type: ignore[import-not-found]
from combined_attribution import plot_combined  # noqa: E402  # type: ignore[import-not-found]

OUT_DIR = bootstrap.REPO / "results" / "main" / "combined_attribution"
POS_BLEU = bootstrap.POS_BLEU_DIR
# Per-dataset resource dir (POS distribution + BLEU-4 attribution CSVs). Phoenix ships
# at the top level, CSL-Daily under a subdir; both spellings of CSL are accepted.
RESOURCE_DIR = {"phoenix": POS_BLEU, "csldaily": POS_BLEU / "csl", "csl": POS_BLEU / "csl"}
DS_LABEL = {"phoenix": "Phoenix-2014T", "csldaily": "CSL-Daily", "csl": "CSL-Daily"}


def _bleu_bar(bleu_data, models):
    """Cross-model content|function aggregate for the BLEU-4 strip."""
    pts_data = bleu_data[0]
    contents = []
    for lbl in models:
        c, _f = content_function_split(pts_data[lbl])
        contents.append(c)
    return {"label": "BLEU-4", "content": float(np.mean(contents)),
            "content_std": float(np.std(contents)), "n": len(contents)}


def main() -> None:
    p = argparse.ArgumentParser(description="Fig. bleuretention: POS distributions + BLEU-4 attribution.")
    p.add_argument("--dataset", default="phoenix", choices=["phoenix", "csldaily", "csl"],
                   help="Selects the default resource dir and output.")
    p.add_argument("--pos-dist-csv", type=Path, default=None, help="Override (default: per --dataset).")
    p.add_argument("--bleu-csv", type=Path, default=None, help="Override (default: per --dataset).")
    p.add_argument("--out-dir", type=Path, default=None, help="Override (default: per --dataset).")
    p.add_argument("--title", default=None, help="Override (default: per --dataset).")
    args = p.parse_args()

    # Resolve per-dataset defaults (explicit flags win).
    res_dir = RESOURCE_DIR.get(args.dataset, POS_BLEU)
    tag = "" if args.dataset == "phoenix" else "_csl"
    pos_csv = args.pos_dist_csv or res_dir / "pos_distributions.csv"
    bleu_csv = args.bleu_csv or res_dir / "bleu_attribution.csv"
    out_dir = args.out_dir or (OUT_DIR.parent / f"combined_attribution{tag}")
    # Every dataset names itself in the title, so a figure is identifiable on its own.
    title = args.title or f"BLEU-4 attribution ({DS_LABEL[args.dataset]})"
    out_dir.mkdir(parents=True, exist_ok=True)

    pos_list, gloss_counts, ref_counts = filtered_pos_list(pos_csv)
    bleu_data = load_bleu_stats(bleu_csv)
    # Known models first (canonical order), then any others present; never a subset.
    ordered = [m for m in MODEL_SHORT if m in bleu_data[0]]
    models = ordered + sorted(m for m in bleu_data[0] if m not in ordered)

    bar = _bleu_bar(bleu_data, models)
    out = out_dir / "combined_attribution.png"
    plot_combined(pos_list, gloss_counts, ref_counts, bleu_data, bar,
                  models=models, out_path=out, title=title, dataset=args.dataset)
    plt.close("all")
    print(f"-> {out}  (BLEU-4 n={bar['n']})")


if __name__ == "__main__":
    main()
