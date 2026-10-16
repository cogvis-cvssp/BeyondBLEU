from __future__ import annotations

# -----------------------------------------------------------------------------
# ablation_heatmap.py: merged Phoenix/CSL input-corruption retention heatmap
# (Figs. input_modification, maskvariantsretentions, qaretheat).
#
# Side-by-side heatmap: Phoenix-2014T (blue) left, CSL-Daily (orange) right, sharing
# row order and abbreviated condition labels. Each cell is a percentage of that model's
# baseline (baseline = 100 %, shared 0-100 % colour scale), computed by
# metrics.retention_table.
#
# The plotter is signal-agnostic: it takes (model x condition) score frames, so the
# same figure renders BLEU-4 (ablation-scores loader) or QA accuracy (QA loader).
# -----------------------------------------------------------------------------

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
import bootstrap  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from metrics import retention_table  # noqa: E402  # type: ignore[import-not-found]
from ablation_scores import COLUMNS_MAIN, LABEL_ABBREV  # noqa: E402  # type: ignore[import-not-found]

plt.rcParams.update({
    "font.size": 9, "font.family": "serif", "axes.linewidth": 0.5, "figure.dpi": 150,
})


def _draw_cf_panel(ax, bar: dict, fontsize: float = 6.5) -> None:
    """One content|function split bar, sized to sit under a single heatmap block.

    No legend, y labels or 0/50/100 ticks: at this width they all collide (with each other and with the neighbouring panel), and the function
    share can be ~0 %, so its value cannot live inside its own segment. Instead BOTH
    shares are named in one label inside the content bar, and the axis carries no other
    chrome. No 50 % reference line either: the label straddles mid-bar, so a dashed line
    there reads as the content|function divider, which sits at 95 %+ instead.
    """
    from metric_attribution import _C_COLOR, _F_COLOR  # type: ignore[import-not-found]

    c = float(bar["content"])
    f = 100.0 - c
    ax.barh(0, c, color=_C_COLOR, edgecolor="white", height=1.0, zorder=3)
    ax.barh(0, f, left=c, color=_F_COLOR, edgecolor="white", height=1.0, zorder=3)
    std = float(bar.get("content_std") or 0.0)
    if std > 0:
        ax.errorbar(c, 0, xerr=std, color="black", capsize=2, capthick=0.9,
                    elinewidth=0.9, zorder=5)
    # One label, inside the content segment, naming both shares.
    ax.text(c / 2, 0, f"{c:.0f}-C  ·  {f:.0f}-F", ha="center", va="center",
            color="white", fontsize=fontsize, fontweight="bold", zorder=6)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)


def plot_heatmap_merged(
    df_phoenix,
    df_csl,
    columns: Optional[List[Tuple[str, str, str]]] = None,
    title: str = "",
    out: Optional[str | Path] = None,
    cf_phoenix: Optional[Dict] = None,
    cf_csl: Optional[Dict] = None,
    style: Optional[str] = None,
    row_label_rotation: float = 25,
    col_label_rotation: float = 40,
):
    """Merged Phoenix (blue) | CSL-Daily (orange) retention heatmap.

    Args:
        df_phoenix / df_csl: model x condition score frames (BLEU-4 from the
                 ablation-scores loader, or QA % from the QA loader).
        columns: condition tuples (stem, label, group); default COLUMNS_MAIN.
        title:   optional suptitle.
        out:     if given, save the PNG here.
        cf_phoenix / cf_csl: optional content-vs-function summary for that dataset,
                 {label, content, content_std, n} from
                 metric_attribution.cross_model_cf_bars. Each adds ONE horizontal
                 0-100 % bar directly beneath its own panel, saying what share of that
                 dataset's score content words earn. These are BASELINE attributions,
                 so the row summarises the metric itself, not any ablation column.
        style:   optional seaborn style ("darkgrid") applied for this figure only and
                 restored afterwards, so sibling figures keep their own look.
        row_label_rotation / col_label_rotation: tick-label angles (25 / 40 for the
                 BLEU-4 figure, 0 / 45 for the QA figure).
    Returns the matplotlib Figure.
    """
    if columns is None:
        columns = COLUMNS_MAIN

    # Opt-in restyle, snapshotted so a sibling figure rendered later in the same process
    # is unaffected.
    _saved_rc = dict(plt.rcParams) if style else None
    if style:
        sns.set_theme(style=style, context="paper")
        plt.rcParams.update({"font.size": 9, "font.family": "serif",
                             "axes.linewidth": 0.5, "figure.dpi": 150})

    stems = [c[0] for c in columns]
    row_labels = [LABEL_ABBREV.get(c[1], c[1]) for c in columns]
    group_names = [c[2] for c in columns]

    # Retention math lives in metrics.py; do it at the (model x condition) level.
    phx_data = retention_table(df_phoenix).reindex(columns=stems).T
    csl_data = retention_table(df_csl).reindex(columns=stems).T
    phx_data.index = row_labels
    csl_data.index = row_labels

    fmt = ".0f"
    n_rows, n_phx, n_csl = len(stems), len(df_phoenix), len(df_csl)

    cell_w, cell_h = 0.22, 0.22
    lbl_w, xlbl_h, grp_w = 0.38, 0.50, 0.45
    title_h = 0.48 if title else 0.0   # reserve top space so the title clears the cells
    fig_h = max(1.2, n_rows * cell_h) + xlbl_h + title_h
    fig_w = lbl_w + (n_phx + n_csl) * cell_w + grp_w

    # Each content|function bar is an independent 0-100 % axis pinned under ITS OWN
    # panel, so the split reads against that dataset's columns. Positions are set
    # explicitly in inches: a gridspec knows nothing about tick-label extents, and
    # hspace alone let the rotated model labels slide under the bar panel.
    has_cf = bool(cf_phoenix or cf_csl)
    cf_bar_h = 0.26 if has_cf else 0.0    # single bar per panel
    cf_axis_h = 0.06 if has_cf else 0.0   # bottom margin only (bars carry no ticks/caption)
    cf_h = cf_bar_h + cf_axis_h
    # The rotated model labels are drawn INTO the xlbl_h band, which is sized for the
    # no-bar layout. With a bar pinned underneath, the longest label ("GFSLT-VLP")
    # runs into it, so widen the band to push the bar clear of the tick text.
    if has_cf:
        xlbl_h += 0.14
    ax_cf_phx = ax_cf_csl = None
    if has_cf:
        hm_h = max(1.2, n_rows * cell_h)
        total_h = title_h + hm_h + xlbl_h + cf_h
        fig = plt.figure(figsize=(fig_w, total_h))
        left, plot_w = lbl_w / fig_w, (n_phx + n_csl) * cell_w / fig_w
        w_phx = plot_w * n_phx / (n_phx + n_csl)
        hm_bottom = (cf_h + xlbl_h) / total_h
        ax_phx = fig.add_axes([left, hm_bottom, w_phx, hm_h / total_h])
        ax_csl = fig.add_axes([left + w_phx, hm_bottom, plot_w - w_phx, hm_h / total_h])
        cf_bottom, cf_frac = cf_axis_h / total_h, cf_bar_h / total_h
        # A hair of horizontal padding keeps the two bars from reading as one.
        pad = 0.012 * plot_w
        ax_cf_phx = fig.add_axes([left, cf_bottom, w_phx - pad, cf_frac])
        ax_cf_csl = fig.add_axes([left + w_phx + pad, cf_bottom,
                                  plot_w - w_phx - pad, cf_frac])
    else:
        fig, (ax_phx, ax_csl) = plt.subplots(
            1, 2, figsize=(fig_w, fig_h),
            gridspec_kw={"wspace": 0.005, "width_ratios": [n_phx, n_csl]},
        )
        if title_h:
            fig.subplots_adjust(top=1 - title_h / fig_h)

    vmax_phx = vmax_csl = 100.0
    cmap_phx = sns.color_palette("Blues", as_cmap=True)
    cmap_csl = sns.color_palette("Oranges", as_cmap=True)
    annot_kws = {"size": 6.0, "weight": "bold"}

    for ax, data, cmap, vmax, show_ylabels in (
        (ax_phx, phx_data, cmap_phx, vmax_phx, True),
        (ax_csl, csl_data, cmap_csl, vmax_csl, False),
    ):
        hm = sns.heatmap(data, ax=ax, cmap=cmap, vmin=0, vmax=vmax, annot=True,
                         fmt=fmt, annot_kws=annot_kws, linewidths=0.05,
                         linecolor="white", cbar=False)
        ax.xaxis.set_ticks_position("bottom")
        ax.xaxis.set_label_position("bottom")
        ax.tick_params(axis="x", bottom=True, top=False, labeltop=False,
                       labelbottom=True, pad=1)
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=6.5, fontweight="bold",
                           rotation=col_label_rotation, ha="right", va="top")
        ax.tick_params(axis="y", left=show_ylabels, labelleft=show_ylabels, pad=1)
        if show_ylabels:
            ax.set_yticklabels(ax.get_yticklabels(), fontsize=6.5,
                               rotation=row_label_rotation, ha="right",
                               va="top" if row_label_rotation else "center")
        ax.set_xlabel(""); ax.set_ylabel("")

        seen: dict[str, int] = {}
        for i, g in enumerate(group_names):
            seen.setdefault(g, i)
        for y in list(seen.values())[1:]:
            ax.axhline(y=y, color="black", linewidth=1.2)

        thresh = np.nanmean(data.values.astype(float))
        for text in hm.texts:
            try:
                text.set_color("white" if float(text.get_text()) > thresh else "#1a1a2e")
            except ValueError:
                pass

    # Group span labels on the right of the CSL block.
    group_spans: dict[str, list[int]] = {}
    for i, g in enumerate(group_names):
        group_spans.setdefault(g, [i, i])[1] = i
    for g, (start, end) in group_spans.items():
        if g in {"Baseline", "G"}:
            continue
        mid = (start + end + 1) / 2
        ax_csl.text(n_csl + 0.15, mid, g, ha="center", va="center", fontsize=7,
                    color="#444", style="italic", rotation=270,
                    transform=ax_csl.transData, clip_on=False)

    if has_cf:
        # The bars are self-describing (each names its own C/F split inside the bar),
        # so they carry no caption.
        for ax, bar in ((ax_cf_phx, cf_phoenix), (ax_cf_csl, cf_csl)):
            if bar is None:
                ax.set_axis_off()
                continue
            _draw_cf_panel(ax, bar)

    if title:
        denom = (title_h + max(1.2, n_rows * cell_h) + xlbl_h + cf_h) if has_cf else fig_h
        fig.suptitle(title, fontsize=7.5, fontweight="bold", linespacing=1.4,
                     y=1 - 0.5 * title_h / denom, va="center")

    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(f"Saved -> {out}")
    if _saved_rc is not None:
        plt.rcParams.update(_saved_rc)
    return fig
