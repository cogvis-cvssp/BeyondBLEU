#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# ablation_retention_heatmap.py: merged input-corruption BLEU-4 retention heatmap
# (Fig. input_modification with segmentation masks; the BLEU-4 half of
# Fig. maskvariantsretentions with bounding-box masks).
#
# Six SLT models (Phoenix-2014T + CSL-Daily) were run under temporal and spatial
# input modifications; each cell is the PERCENTAGE OF THE MODEL'S BASELINE BLEU-4
# RETAINED under that condition (baseline = 100 %, shared 0-100 % scale), Phoenix in
# blue, CSL-Daily in orange.
#
# It reads the PRECOMPUTED per-model scores under results/main/ablation_bleu_scores/
# (decoding is the separate GPU pipeline ablation_predictions.py; those caches store
# only aggregate BLEU-4). Retention math lives in metrics.retention_table, the condition
# schema + loader in data/dataloaders/ablation_scores.py.
#
# OUTPUT (results/main/ablation_retention_heatmap/, overwritten each run):
#   ablation_heatmap_merged_retention_main.png
#
# USAGE (no GPU, runs in seconds):
#   python src/experiments/slt/ablation_retention_heatmap.py        # segmentation masks
#   python src/experiments/slt/ablation_retention_heatmap.py --columns baseline \
#       mask_hands_bbox mask_face_bbox mask_face_hands_bbox temporal_shuffle_frames \
#       gaussian_noise                                             # bounding-box masks
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "bootstrap.py").exists())))  # locate src/ (robust to repo layout)
import bootstrap  # noqa: E402  (sets sys.path + data paths; must import first)

import matplotlib  # noqa: E402
matplotlib.use("Agg")  # headless: render straight to PNG
import matplotlib.pyplot as plt  # noqa: E402

from ablation_scores import ALL_CONDITIONS, AblationScoresLoader  # noqa: E402  # type: ignore[import-not-found]
from ablation_heatmap import plot_heatmap_merged  # noqa: E402  # type: ignore[import-not-found]

OUT_DIR = bootstrap.REPO / "results" / "main" / "ablation_retention_heatmap"

TITLE = "BLEU-4 Retention under Corruption\nPhoenix-2014T (blue) | CSL-Daily (orange)"
# The rows of Fig. input_modification (segmentation masks), in the paper's order.
DEFAULT_COLUMNS = ["baseline", "mask_hands", "mask_face", "mask_face_hands",
                   "temporal_shuffle_frames", "gaussian_noise"]


def main() -> None:
    p = argparse.ArgumentParser(description="Merged SLT input-corruption BLEU-4 retention heatmap.")
    p.add_argument("--scores-dir", type=Path, default=bootstrap.ABLATION_SCORES_DIR,
                   help="Precomputed ablation scores root.")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--columns", nargs="+", default=DEFAULT_COLUMNS, metavar="STEM",
                   help="Condition stems to show, in order (default: the segmentation-mask "
                        "rows of Fig. input_modification).")
    args = p.parse_args()

    loader = AblationScoresLoader(args.scores_dir)
    df_phoenix = loader.load_scores(dataset="phoenix")
    df_csl = loader.load_scores(dataset="csl")
    print(f"Phoenix models: {list(df_phoenix.index)}")
    print(f"CSL models:     {list(df_csl.index)}")

    cond_map = {c[0]: c for c in ALL_CONDITIONS}
    unknown = [s for s in args.columns if s not in cond_map]
    if unknown:
        p.error(f"unknown condition stem(s): {unknown}. Choose from: "
                f"{', '.join(c[0] for c in ALL_CONDITIONS)}")
    cols = [cond_map[s] for s in args.columns]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "ablation_heatmap_merged_retention_main.png"
    plot_heatmap_merged(df_phoenix, df_csl, columns=cols, title=TITLE, out=out)
    plt.close("all")
    print(f"  wrote {out.name} ({len(cols)} columns)")


if __name__ == "__main__":
    main()
