from __future__ import annotations

# -----------------------------------------------------------------------------
# combined_attribution.py: Fig. bleuretention, which fuses the POS distributions and
# BLEU-4 attribution (pos_bleu_attribution) with the content-vs-function split
# (metric_attribution), collapsed across models.
#
# Three vertically-stacked rows, top to bottom:
#   Row 1  POS token frequency in the sign GLOSS INPUT vs the spoken TEXT OUTPUT
#          (pos_bleu_attribution.draw_freq_bar), columns washed by POS group.
#   Row 2  the content|function split of BLEU-4 as one thin 0-100% strip, AVERAGED
#          across models with a cross-model error bar on the split point.
#   Row 3  BLEU-4 attribution collapsed across models into a SINGLE heatmap row:
#          cell text = mean BLEU-4 pts +/- std across models, colour = mean % of
#          the model BLEU-4 total. Shares the POS x-axis with Row 1.
#
# The plotting is data-agnostic: callers pass precomputed aggregates. The entry
# script src/experiments/slt/combined_attribution.py wires up the CSVs.
# -----------------------------------------------------------------------------

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib as mpl
import numpy as np
import seaborn as sns

# The frequency-bar drawer and model ordering of the BLEU-4 attribution.
from pos_bleu_attribution import MODEL_SHORT, draw_freq_bar  # type: ignore[import-not-found]
# Content / function colours and POS set shared with the other attribution figures.
from metric_attribution import CONTENT_POS, _C_COLOR, _F_COLOR  # type: ignore[import-not-found]
from plot_style import (  # type: ignore[import-not-found]
    CONTENT_TINT, DATASET_CMAPS, FUNCTION_TINT, GLOSS_COLOR, TEXT_COLOR, dataset_key,
)

# Three colour jobs, kept apart so the reader never confuses the questions the
# figure asks (all from plot_style, shared with the other SLT figures):
#   row 1  gloss vs text          beige vs salmon (input vs output tokens)
#   row 2  content vs function    deep purple vs light violet
#   row 3  BLEU-4 attribution     the DATASET ramp: Blues for Phoenix, Oranges for
#                                 CSL-Daily, so the heat row names its own dataset


def _heat_cmap(dataset: str = "phoenix"):
    """The dataset's sequential ramp, truncated to start at 0.22.

    Most POS earn a small share of BLEU-4, so on the raw ramp the majority of cells
    land in its near-white tail and the row reads as empty; starting further in keeps
    every cell a visible colour. Blues for Phoenix, Oranges for CSL-Daily, matching
    the retention heatmaps, so the two datasets stay distinguishable at a glance."""
    base = mpl.colormaps[DATASET_CMAPS[dataset_key(dataset)]]
    return mpl.colors.LinearSegmentedColormap.from_list(
        "ds_trunc", base(np.linspace(0.22, 1.0, 256)))
# Count labels wear neutral ink rather than the series colour: the ramp's light end
# has 1.4:1 contrast on the panel, unreadable as text, and its dark end would collide
# with the other series' label. Position over the bar carries the identity.
_COUNT_INK = "#3F3F46"


def bleu_cross_model_stats(bleu_data, pos_list: List[str],
                           models: Optional[List[str]] = None):
    """Collapse the per-(model, POS) BLEU-4 attribution to per-POS cross-model
    aggregates. Returns (mean_pts, std_pts, mean_pct, n_models) where the first
    three are pos -> float dicts. mean_pts/std_pts are over BLEU-4 points;
    mean_pct is over each model's %-of-BLEU-4-total (drives the cell colour)."""
    pts_data, pct_data, _ = bleu_data
    labels = models if models is not None else [m for m in MODEL_SHORT if m in pts_data]
    labels = labels or sorted(pts_data)
    mean_pts, std_pts, mean_pct = {}, {}, {}
    for pos in pos_list:
        pts = [pts_data[l][pos] for l in labels if pos in pts_data.get(l, {})]
        pct = [pct_data[l][pos] for l in labels if pos in pct_data.get(l, {})]
        if pts:
            mean_pts[pos] = float(np.mean(pts))
            std_pts[pos] = float(np.std(pts))          # population std across models
            mean_pct[pos] = float(np.mean(pct)) if pct else np.nan
    return mean_pts, std_pts, mean_pct, len(labels)


def draw_heat_strip(ax, fig, pos_list: List[str], mean_pts: Dict[str, float],
                    std_pts: Dict[str, float], mean_pct: Dict[str, float],
                    n_models: int, show_xticks: bool = True,
                    cell_fontsize: float = 8, tick_fontsize: float = 9,
                    row_fontsize: float = 8, colorbar: bool = True,
                    caption: Optional[str] = None, row_rotation: float = 0,
                    cmap="YlOrRd", dark_text_frac: float = 0.60) -> None:
    """Single-row BLEU-4 heatmap: cell = 'mean\\n+/-std' pts, colour = mean % of
    the model BLEU-4 total. Column layout matches draw_freq_bar (POS on x)."""
    n = len(pos_list)
    row_pct = np.array([[mean_pct.get(p, np.nan) for p in pos_list]])
    finite = row_pct[np.isfinite(row_pct)]
    vmax = float(finite.max()) if len(finite) else 1.0
    norm = mpl.colors.Normalize(vmin=0.0, vmax=vmax)
    im = ax.pcolormesh(np.arange(n + 1) - 0.5, np.arange(2), row_pct,
                       cmap=cmap, norm=norm, linewidth=0.4)
    for pi, pos in enumerate(pos_list):
        m = mean_pts.get(pos, np.nan)
        s = std_pts.get(pos, np.nan)
        pc = mean_pct.get(pos, np.nan)
        if np.isfinite(m):
            col = "white" if (np.isfinite(pc) and pc > vmax * dark_text_frac) else "black"
            ax.text(pi, 0.5, f"{m:.2f}\n±{s:.2f}", ha="center", va="center",
                    fontsize=cell_fontsize, color=col, fontweight="bold",
                    linespacing=0.9)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.5])
    # Rotated, the label reads up the axis on one line; two stacked lines would eat
    # the row height this panel is trying to save.
    label = "BLEU-4"
    ax.set_yticklabels([label], fontsize=row_fontsize, rotation=row_rotation,
                       va="center")
    ax.tick_params(axis="y", length=0)
    if show_xticks:
        ax.set_xticks(range(n))
        ax.set_xticklabels(pos_list, fontsize=tick_fontsize)
        ax.tick_params(axis="x", labelbottom=True, length=0)
    else:
        ax.tick_params(axis="x", labelbottom=False, length=0)
    if colorbar:
        cb = fig.colorbar(im, cax=ax.inset_axes([1.01, 0.05, 0.012, 0.9]),
                          orientation="vertical")
        cb.ax.tick_params(labelsize=7)
        cb.set_label("% of model BLEU-4", fontsize=7, labelpad=4)
    if caption:
        # Replaces the colorbar when it is suppressed: the shading scale costs figure
        # WIDTH, while every cell already prints its own value, so a caption line
        # under the POS labels carries the same information for free vertical space.
        ax.set_xlabel(caption, fontsize=max(7.0, row_fontsize - 2), labelpad=6,
                      color="#444")


def fit_xtick_labels(ax, fig, start_fontsize: float, min_fontsize: float = 7.0,
                     gap_px: float = 4.0) -> float:
    """Shrink the x tick labels until adjacent ones actually clear each other.

    Sizing POS labels by a column-count formula is guesswork: how wide 'CCONJ' is
    depends on the font, and Phoenix (11 columns) and CSL-Daily (12, with more long
    labels) disagree about what fits. Measuring the rendered extents settles it."""
    labels = ax.get_xticklabels()
    if len(labels) < 2:
        return start_fontsize
    fs = start_fontsize
    while fs >= min_fontsize:
        for lb in labels:
            lb.set_fontsize(fs)
        fig.canvas.draw()
        boxes = sorted((lb.get_window_extent(renderer=fig.canvas.get_renderer())
                        for lb in labels), key=lambda b: b.x0)
        if all(boxes[i + 1].x0 - boxes[i].x1 >= gap_px for i in range(len(boxes) - 1)):
            return fs
        fs -= 0.5
    for lb in labels:
        lb.set_fontsize(min_fontsize)
    return min_fontsize


def fit_ytick_labels(ax, fig, start_fontsize: float, min_fontsize: float = 7.5,
                     gap_px: float = 3.0) -> float:
    """Vertical twin of fit_xtick_labels, for ROTATED y tick labels.

    Rotated 90 degrees a label's text length becomes its height, so on a compressed
    log panel the decade labels can overlap: CSL-Daily spans four decades where
    Phoenix spans two. Shrink first; if that is not enough, drop every other tick
    rather than let '1000' and '10000' collide."""
    def _boxes():
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        return sorted((lb.get_window_extent(renderer=r)
                       for lb in ax.get_yticklabels() if lb.get_text()),
                      key=lambda b: b.y0)

    for _ in range(2):
        fs = start_fontsize
        while fs >= min_fontsize:
            for lb in ax.get_yticklabels():
                lb.set_fontsize(fs)
            bs = _boxes()
            if len(bs) < 2 or all(bs[i + 1].y0 - bs[i].y1 >= gap_px
                                  for i in range(len(bs) - 1)):
                return fs
            fs -= 0.5
        ticks = [t for t in ax.get_yticks()
                 if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
        if len(ticks) < 3:
            break
        ax.set_yticks(ticks[::2])
        for lb in ax.get_yticklabels():
            lb.set_rotation(90)
            lb.set_va("center")
    return min_fontsize


def draw_cf_strip(ax, bar: Dict, value_fontsize: float = 13,
                  show_xticks: bool = False) -> None:
    """The content|function split as a single thin full-width strip, all chrome off.

    Sits directly above the BLEU-4 heat row and borrows its row label, so the split
    reads as a summary OF that row. Each share is labelled in place ('63-C', '37-F');
    with no legend, axis or title, the suffix is what identifies the segments."""
    c = float(bar["content"])
    f = 100.0 - c
    ax.barh(0, c, color=_C_COLOR, edgecolor="white", height=1.0, zorder=3)
    ax.barh(0, f, left=c, color=_F_COLOR, edgecolor="white", height=1.0, zorder=3)
    ax.text(c / 2, 0, f"{c:.0f}-C", ha="center", va="center", color="white",
            fontsize=value_fontsize, fontweight="bold")
    ax.text(c + f / 2, 0, f"{f:.0f}-F", ha="center", va="center", color="white",
            fontsize=value_fontsize, fontweight="bold")
    std = float(bar.get("content_std") or 0.0)
    if std > 0:
        ax.errorbar(c, 0, xerr=std, color="black", capsize=3, capthick=1.1,
                    elinewidth=1.1, zorder=5)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    if show_xticks:
        ax.tick_params(axis="x", labelsize=9)
    else:
        ax.set_xticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.grid(False)


def plot_combined(pos_list: List[str], gloss_counts: Dict[str, int],
                  ref_counts: Dict[str, int], bleu_data, cf_bar: Dict,
                  models: Optional[List[str]] = None,
                  out_path: Optional[Path] = None,
                  title: str = "BLEU-4 attribution (Phoenix-2014T)",
                  dataset: str = "phoenix"):
    """Assemble the figure: frequency bars, the thin content|function strip, then the
    BLEU-4 heat row. Rows 1 and 3 share the POS x-axis; the strip runs 0-100% on its
    own axes. Nothing is drawn outside the axes (the frequency legend sits just above
    them and the heat row carries no colourbar, since every cell prints its value).
    Returns the figure."""
    sns.set_theme(style="darkgrid", context="paper", font_scale=1.0)
    import matplotlib.pyplot as plt

    mean_pts, std_pts, mean_pct, n_models = bleu_cross_model_stats(bleu_data, pos_list, models)

    fig = plt.figure(figsize=(8.0, 4.9))
    outer = fig.add_gridspec(1, 1)
    top = outer[0].subgridspec(3, 1, height_ratios=[0.86, 0.085, 0.34], hspace=0.09)
    ax_freq = fig.add_subplot(top[0])
    ax_bar = fig.add_subplot(top[1])
    ax_heat = fig.add_subplot(top[2], sharex=ax_freq)

    # Each POS column carries its group's wash, so the strip's C|F split can be traced
    # back to the individual tags it summarises.
    column_bg = [(CONTENT_TINT if p in CONTENT_POS else FUNCTION_TINT) for p in pos_list]
    draw_freq_bar(ax_freq, pos_list, gloss_counts, ref_counts, legend_inside=True,
                  count_fontsize=9.5, tick_fontsize=11, legend_fontsize=11,
                  tick_rotation=90, gloss_color=GLOSS_COLOR,
                  text_color=TEXT_COLOR, gloss_label_color=_COUNT_INK,
                  text_label_color=_COUNT_INK, legend_ncol=1,
                  column_bg=column_bg, column_bg_alpha=0.10)
    ax_freq.set_title(title, fontweight="bold", fontsize=15, pad=24)
    # Cells share the column width; start from a size that suits Phoenix's 11
    # columns and let the measured fit below settle the POS labels.
    cell_fs = min(10.5, 118.0 / max(len(pos_list), 1))
    draw_heat_strip(ax_heat, fig, pos_list, mean_pts, std_pts, mean_pct, n_models,
                    show_xticks=True, cell_fontsize=cell_fs, tick_fontsize=12.5,
                    row_fontsize=11, colorbar=False, row_rotation=90,
                    cmap=_heat_cmap(dataset), caption=None)
    draw_cf_strip(ax_bar, cf_bar, value_fontsize=13)
    fit_xtick_labels(ax_heat, fig, 12.5, min_fontsize=8.0)
    fit_ytick_labels(ax_freq, fig, 11, min_fontsize=8.0)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", dpi=180)
        print(f"Saved -> {out_path}")
    return fig
