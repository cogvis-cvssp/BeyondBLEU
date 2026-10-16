#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# mask_variant_figure.py: Fig. maskvariants, contrasting the TWO spatial-mask
# variants on BOTH datasets.
#
# The main results occlude the region a segmentation model traces (`mask_*`); the
# appendix ablation occludes each blob's bounding box instead (`mask_*_bbox`). The
# two differ in a way that is easier to see than to describe: the segmentation hole
# keeps the outline of the articulator, so a hand-shaped void still shows the
# handshape, while the box removes it at the cost of covering nearby background.
#
# Layout: one row per (dataset x variant), original vs the joint face+hands
# occlusion, sized for a single column. The occlusion is drawn in the
# DATASET's own identity colour rather than black: black reads as a hole in the
# frame and hides the mask boundary against dark clothing, whereas the theme colour
# separates from the image and ties the panel to the dataset it belongs to.
#
# CPU-only, runs in the SLT env (PY_SLT) (needs cv2 + the frame roots):
#   python src/experiments/slt/mask_variant_figure.py
# OUTPUT: results/appendix/spatial_mask_samples/mask_variants_appendix.png
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))
import bootstrap  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import spatial_masks as sm  # noqa: E402
from plot_style import DATASET_COLORS  # noqa: E402  # type: ignore[import-not-found]

# (column title, regions occluded). None = the untouched frame.
COLUMNS = [
    ("Original", None),
    ("Face+Hands", ("face", "hands")),
]
# (row label, dataset, boxify)
ROWS = [
    ("Phoenix\nsegmentation", "phoenix", False),
    ("Phoenix\nbounding box", "phoenix", True),
    ("CSL-Daily\nsegmentation", "csl", False),
    ("CSL-Daily\nbounding box", "csl", True),
]

DEFAULT_SAMPLE = {"phoenix": "01April_2010_Thursday_heute-6704",
                  "csl": "S000040_P0008_T00"}
SEG_ROOT = bootstrap.SLT_SEG_ROOT


def _hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def _frames(dataset: str, sample: str, split: str = "test"):
    """Sorted frame paths for one sample. Phoenix nests under images/<split>/ as
    .png; CSL-Daily is flat per sample as .jpg."""
    if dataset == "csl":
        root = Path(bootstrap.SLT_CSLDAILY_ROOT)
        if not (root / sample).is_dir() and (root / "sentences" / "frames_512x512").is_dir():
            root = root / "sentences" / "frames_512x512"   # tolerate either root
        return sorted((root / sample).glob("*.jpg"))
    return sorted((Path(bootstrap.SLT_PHOENIX_ROOT) / "images" / split / sample).glob("*.png"))


def _seg_path(dataset: str, sample: str, split: str = "test") -> Path:
    return sm.seg_path_for(SEG_ROOT, dataset, sample, split=split)


def _render(img, seg, t, regions, boxify, colour, opacity: float = 0.92):
    """Frame with `regions` painted in `colour`. Slightly translucent so the reader
    can still tell where the articulator was, which a solid fill hides."""
    out = img.astype(np.float32).copy()
    if not regions:
        return out.astype(np.uint8)
    m = sm._region_union(seg, regions, t, boxify, 0.0)
    out[m] = (1 - opacity) * out[m] + opacity * _hex2rgb(colour)
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    global SEG_ROOT
    ap = argparse.ArgumentParser(description="Appendix figure: segmentation vs bbox masks.")
    ap.add_argument("--phoenix-sample", default=DEFAULT_SAMPLE["phoenix"])
    ap.add_argument("--csl-sample", default=DEFAULT_SAMPLE["csl"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--frame-frac", type=float, default=0.5,
                    help="Which frame of the clip to show (0-1 through the video).")
    ap.add_argument("--seg-root", type=Path, default=SEG_ROOT)
    ap.add_argument("--width", type=float, default=3.15,
                    help="Figure width in inches (one column; use 6.3 to span both).")
    ap.add_argument("--out-dir", type=Path,
                    default=bootstrap.REPO / "results" / "appendix" / "spatial_mask_samples")
    args = ap.parse_args()
    SEG_ROOT = args.seg_root
    sample_of = {"phoenix": args.phoenix_sample, "csl": args.csl_sample}

    import cv2
    cache = {}
    for ds in ("phoenix", "csl"):
        s = sample_of[ds]
        paths = _frames(ds, s, args.split)
        npz = _seg_path(ds, s, args.split)
        if not paths:
            raise SystemExit(f"No frames on disk for {ds}/{s}")
        if not npz.exists():
            raise SystemExit(f"No mask NPZ at {npz}")
        seg = sm.load_masks(npz)
        t = min(int(args.frame_frac * min(len(paths), seg["face"].shape[0])),
                min(len(paths), seg["face"].shape[0]) - 1)
        img = cv2.cvtColor(cv2.imread(str(paths[t])), cv2.COLOR_BGR2RGB)
        cache[ds] = (img, seg, t)
        print(f"  {ds}: {s}  frame {t}/{len(paths)}")

    nrow, ncol = len(ROWS), len(COLUMNS)
    # Each row is as tall as ITS OWN frames are: Phoenix is portrait (210x260) and
    # CSL-Daily square (512x512), so a shared height letterboxes the square panels
    # and opens a band of dead space across the figure.
    aspects = [cache[ds][0].shape[0] / cache[ds][0].shape[1] for _, ds, _ in ROWS]
    cell_w = (args.width - 0.34) / ncol
    fig, axes = plt.subplots(nrow, ncol, squeeze=False,
                             figsize=(args.width, cell_w * sum(aspects) + 0.30),
                             gridspec_kw={"height_ratios": aspects})
    fig.subplots_adjust(left=0.34 / args.width, right=0.999, top=0.955, bottom=0.004,
                        wspace=0.03, hspace=0.03)

    for r, (row_label, ds, boxify) in enumerate(ROWS):
        img, seg, t = cache[ds]
        colour = DATASET_COLORS[ds]
        for c, (title, regions) in enumerate(COLUMNS):
            ax = axes[r][c]
            ax.imshow(_render(img, seg, t, regions, boxify, colour))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4); sp.set_color("#cccccc")
            if r == 0:
                ax.set_title(title, fontsize=8, pad=3)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=7, rotation=90, ha="center",
                              va="center", labelpad=5, color="#3F3F46")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dest = args.out_dir / "mask_variants_appendix.png"
    fig.savefig(dest, dpi=220, bbox_inches="tight", pad_inches=0.01)
    print(f"Saved -> {dest}")
    plt.close(fig)


if __name__ == "__main__":
    main()
