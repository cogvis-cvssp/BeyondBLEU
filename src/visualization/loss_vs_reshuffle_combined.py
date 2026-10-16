from __future__ import annotations

# -----------------------------------------------------------------------------
# loss_vs_reshuffle_combined.py: Fig. structdiff, the coverage-vs-ordering diagram
# with the two datasets stacked as panels (a)/(b), sized for one column.
#
# x = retained 4-gram precision (word order); y = retained reference-word recall
# (coverage); one content and one function marker per corruption condition, joined by
# a connector. Layout:
#
#   * ONE shared x axis (labels only under panel b) and ONE shared y label, so the
#     vertical budget goes to data instead of repeated axis furniture.
#   * conditions are identified by a NUMBER in the panel plus a numbered key in panel
#     (b): text labels would neither fit at ~3.1 in wide nor disambiguate the
#     conditions that collapse to the same x (gauss / mask-F+H).
#     Number placement is automatic, see _key_positions: on its own connector when the
#     condition stands alone, above the error bar when its two markers coincide, and
#     otherwise in a leader-line column beside an x-crowded group.
#   * the marker key lives in panel (a) and the condition key in panel (b), both
#     inside otherwise-empty plot area, so neither costs figure height.
#   * style aligned with results/main/combined_attribution: seaborn "darkgrid" + "paper"
#     context, the default sans face, the same ink greys and content/function palette.
# -----------------------------------------------------------------------------

from pathlib import Path
from typing import Dict, List, Optional, Sequence

from metric_attribution import _C_COLOR, _F_COLOR  # type: ignore[import-not-found]
from plot_style import DATASET_TINTS, dataset_key  # type: ignore[import-not-found]
from ablation_scores import ALL_CONDITIONS  # type: ignore[import-not-found]

# stem -> display label, shared with the retention heatmaps.
_COND_LABELS = {stem: label for stem, label, _ in ALL_CONDITIONS}

_BASE_COLOR = "#222222"      # undistorted-baseline star
_CONNECT_COLOR = "#5f5f6b"   # content <-> function connector + leader lines
_CONNECT_DASH = (0, (2.2, 1.6))
# y = x guide. SOLID, and a shade darker than the white darkgrid gridlines so it reads
# as neither a gridline nor a pair connector (dashing belongs to the connector now).
_GUIDE_COLOR = "#a6a6b4"
_INK = "#3F3F46"             # secondary-label grey, as combined_attribution._COUNT_INK

# Axis window. Padded beyond 0-100 on purpose: the top/bottom strips host the two
# regime annotations at no cost in figure height, and the right edge must fit
# CSL-Daily's temporal-shuffle x error bar (85 +- 27 %).
_XLIM = (-6.0, 118.0)
_YLIM = (-11.0, 117.0)
_TICKS = [0, 25, 50, 75, 100]

_XLABEL = "word order: 4-gram precision (% of baseline)"
_YLABEL = "coverage: reference-word recall (% of baseline)"
_TOP_NOTE = r"words kept, order broken $\rightarrow$ reshuffling"
_BOTTOM_NOTE = r"content words gone $\rightarrow$ concept loss"
_NOTE_X = -5.0     # notes start at the left edge; the default sans face is wide
# Both keys sit lower-right but lifted clear of the bottom annotation strip: y = 0 is at
# axes fraction 0.086 for _YLIM, so anchor their bottom edge just above it.
_LEGEND_ANCHOR = (0.988, 0.10)

# Font sizes (pt), chosen so nothing needs shrinking: the figure is drawn at the
# column width it will be included at, so 6.5 pt here really is 6.5 pt on paper.
_FS_TITLE = 7.5
_FS_LABEL = 6.8
_FS_TICK = 6.5
_FS_LEGEND = 6.3
_FS_NOTE = 6.2
_FS_KEY = 6.5      # the condition number drawn in the panel


def _apply_style() -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Same theme call as combined_attribution.plot_combined: darkgrid, paper context,
    # unscaled fonts and the default sans face (no font.family override).
    sns.set_theme(style="darkgrid", context="paper", font_scale=1.0)
    plt.rcParams.update({
        "grid.linewidth": 0.45,
        "xtick.major.width": 0.4,
        "ytick.major.width": 0.4,
        "xtick.major.size": 1.8,
        "ytick.major.size": 1.8,
        "figure.dpi": 200,
        "savefig.dpi": 400,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _units_per_point(ax):
    """(x, y) data units per typographic point.

    Derived from the axes' figure-fraction position (no renderer needed, so label
    placement can be computed while the panel is still being built) together with the
    fixed _XLIM/_YLIM window.
    """
    fig = ax.figure
    bb = ax.get_position()
    w_pt = bb.width * fig.get_figwidth() * 72.0
    h_pt = bb.height * fig.get_figheight() * 72.0
    return ((_XLIM[1] - _XLIM[0]) / w_pt, (_YLIM[1] - _YLIM[0]) / h_pt)


def _spread(ys: List[float], min_sep: float) -> List[float]:
    """Nudge an ascending list of label positions apart to `min_sep`, upwards."""
    out = list(ys)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + min_sep)
    return out


def _anchor_choice(cluster: Sequence[Dict], min_sep: float) -> List[float]:
    """Pick, for each condition in an x-crowded cluster, WHICH of its two markers the
    leader points at.

    Conditions that share an x also share a connector, so a number on the connector
    would be ambiguous; the leader must instead land on one specific marker, and land
    on it unmistakably, i.e. far from EVERY marker of the cluster's other conditions
    (not merely from the other chosen anchors: on Phoenix-2014T the two low-x conditions have
    content recall 1 pt apart, so a leader to either content marker is unreadable even
    though the two anchors would be 40 pts apart). Score of an assignment is therefore
    the smallest anchor-to-foreign-marker gap; the 2^k assignments are brute-forced
    (k <= 5) and ties keep the lowest mask, i.e. prefer content markers.
    """
    options = [(r["content_mean"], r["function_mean"]) for r in cluster]
    best, best_score = 0, -1.0
    for mask in range(1 << len(options)):
        anchors = [o[(mask >> i) & 1] for i, o in enumerate(options)]
        score = min(abs(anchors[i] - m)
                    for i in range(len(options))
                    for j, o in enumerate(options) if j != i
                    for m in o)
        if score > best_score:
            best, best_score = mask, score
        if best_score >= min_sep:
            break
    return [options[i][(best >> i) & 1] for i in range(len(options))]


def _key_positions(ax, conds: Sequence[Dict]) -> List[Dict]:
    """Where to draw each condition's number, and whether it needs a leader line.

    Three modes, in order of preference:
      "mid"    : on the midpoint of the condition's own content<->function connector.
                 Unambiguous and ink-free, and the default for an isolated condition.
      "out"    : clear of the error bars, when the two markers nearly coincide so the
                 connector is too short to host a label (temporal shuffle). Such a
                 pair sits high, so the label goes BELOW it: above would push into the
                 top strip that carries the regime annotation.
      "leader" : a decluttered column of numbers set beside an x-crowded group, each
                 joined by a hairline to one of its markers. Needed because several
                 conditions collapse to x ~ 0 (all frame content destroyed), where
                 their connectors lie on top of each other.
    """
    ux, uy = _units_per_point(ax)
    min_sep = 9.5 * uy      # vertical clearance between two numbers
    x_near = 14.0 * ux      # x distance below which two numbers can overlap
    gap_min = 15.0 * uy     # shortest connector that can host a number
    inset = 4.0 * uy        # keep a mid-placed number clear of its own markers
    col_off = 14.0 * ux     # leader column offset from the crowded group

    # Single-linkage grouping along x.
    clusters: List[List[Dict]] = []
    for r in sorted(conds, key=lambda r: r["x_mean"]):
        if clusters and r["x_mean"] - clusters[-1][-1]["x_mean"] < x_near:
            clusters[-1].append(r)
        else:
            clusters.append([r])

    placed: List[Dict] = []
    for ci, cluster in enumerate(clusters):
        if len(cluster) == 1:
            r = cluster[0]
            yc, yf = r["content_mean"], r["function_mean"]
            lo, hi = min(yc, yf), max(yc, yf)
            if hi - lo >= gap_min:
                placed.append({"row": r, "xy": (r["x_mean"], 0.5 * (lo + hi)),
                               "mode": "mid"})
            elif hi > 85.0:     # near the top: label below, keeping the strip free
                err = r["content_std"] if yc <= yf else r["function_std"]
                placed.append({"row": r, "xy": (r["x_mean"], lo - err - 4.0 * uy),
                               "mode": "below"})
            else:
                err = r["content_std"] if yc >= yf else r["function_std"]
                placed.append({"row": r, "xy": (r["x_mean"], hi + err + 4.0 * uy),
                               "mode": "above"})
            continue

        # Column x: right of the group, but clear of the next group's markers.
        x_col = max(r["x_mean"] for r in cluster) + col_off
        if ci + 1 < len(clusters):
            x_col = min(x_col, clusters[ci + 1][0]["x_mean"] - col_off)
        if x_col <= max(r["x_mean"] for r in cluster):   # no room on the right
            x_col = min(r["x_mean"] for r in cluster) - col_off

        anchors = _anchor_choice(cluster, min_sep)
        order = sorted(range(len(cluster)), key=lambda i: anchors[i])
        ys = _spread([anchors[i] for i in order], min_sep)
        for slot, i in enumerate(order):
            placed.append({"row": cluster[i], "xy": (x_col, ys[slot]), "mode": "leader",
                           "anchor": (cluster[i]["x_mean"], anchors[i])})
    return placed


def _draw_panel(ax, rows: Sequence[Dict], title: str) -> None:
    conds = [r for r in rows if not r.get("is_baseline")]
    base = next((r for r in rows if r.get("is_baseline")), None)

    # y = x: coverage and ordering degraded equally. Everything sits above it, i.e.
    # 4-gram precision is the first thing a distortion costs.
    ax.plot([0, 100], [0, 100], lw=0.7, color=_GUIDE_COLOR, zorder=1)

    for r in conds:
        x, x_std = r["x_mean"], r["x_std"]
        # Dashed, so the pair-connector is never mistaken for an error bar.
        ax.plot([x, x], [r["content_mean"], r["function_mean"]],
                color=_CONNECT_COLOR, lw=0.7, ls=_CONNECT_DASH, zorder=2)
        for y, y_std, color in ((r["content_mean"], r["content_std"], _C_COLOR),
                                (r["function_mean"], r["function_std"], _F_COLOR)):
            ax.errorbar(x, y, xerr=x_std, yerr=y_std, fmt="s", ms=3.6, color=color,
                        markeredgecolor="white", markeredgewidth=0.4,
                        elinewidth=0.6, capsize=1.1, capthick=0.6, zorder=4)

    if base is not None:
        ax.scatter([base["x_mean"]], [base["content_mean"]], marker="*", s=60,
                   color=_BASE_COLOR, edgecolor="white", linewidth=0.4, zorder=5)

    for p in _key_positions(ax, conds):
        arrow = None
        if p["mode"] == "leader":
            arrow = dict(arrowstyle="-", lw=0.4, color=_CONNECT_COLOR,
                         shrinkA=1.0, shrinkB=2.6)
        ax.annotate(str(p["row"]["key"]), xy=p.get("anchor", p["xy"]), xytext=p["xy"],
                    textcoords="data", arrowprops=arrow, ha="center",
                    va={"above": "bottom", "below": "top"}.get(p["mode"], "center"),
                    fontsize=_FS_KEY, color="#15151c", fontweight="bold", zorder=6,
                    # panel-coloured patch: masks the grid/connector under the digit
                    # without punching a white hole in the darkgrid background.
                    bbox=dict(boxstyle="round,pad=0.12", fc=ax.get_facecolor(),
                              ec="none", alpha=0.88))

    # Regime annotations live in the padded strips above/below the 0-100 data range,
    # which the "below" label mode and the lifted legends keep clear of everything else.
    ax.annotate(_TOP_NOTE, (_NOTE_X, _YLIM[1] - 1.5), fontsize=_FS_NOTE, style="italic",
                color=_INK, ha="left", va="top")
    ax.annotate(_BOTTOM_NOTE, (_NOTE_X, _YLIM[0] + 1.5), fontsize=_FS_NOTE,
                style="italic", color=_INK, ha="left", va="bottom")

    ax.set_xlim(*_XLIM)
    ax.set_ylim(*_YLIM)
    ax.set_xticks(_TICKS)
    ax.set_yticks(_TICKS)
    ax.tick_params(labelsize=_FS_TICK, pad=1.2)
    ax.set_title(title, fontsize=_FS_TITLE, fontweight="bold", loc="left", pad=2.5)


def _marker_legend(ax) -> None:
    from matplotlib.lines import Line2D

    # The y=x guide is deliberately absent: it is annotated in the panel itself and
    # a legend row for it competes with the four entries that carry data.
    handles = [
        Line2D([], [], ls="", marker="s", ms=3.6, color=_C_COLOR, label="content"),
        Line2D([], [], ls="", marker="s", ms=3.6, color=_F_COLOR, label="function"),
        Line2D([], [], ls="", marker="*", ms=7.0, color=_BASE_COLOR, label="baseline"),
        Line2D([], [], ls=_CONNECT_DASH, lw=0.7, color=_CONNECT_COLOR,
               label="same corruption"),
    ]
    leg = ax.legend(handles=handles, loc="lower right", fontsize=_FS_LEGEND,
                    title="mean ± s.d. across models", title_fontsize=_FS_LEGEND,
                    handlelength=1.4, handletextpad=0.5, labelspacing=0.32,
                    borderpad=0.4, borderaxespad=0.0, bbox_to_anchor=_LEGEND_ANCHOR,
                    framealpha=0.92,
                    edgecolor="#cccccc", fancybox=False)
    leg.get_frame().set_linewidth(0.4)
    leg.get_title().set_color(_INK)


def _cond_label(row: Dict) -> str:
    """Heatmap-registry label for a condition row, falling back to the row's own."""
    stem = row.get("key_stem") or row.get("stem") or row.get("condition") or ""
    return _COND_LABELS.get(stem, row.get("long_label", row["label"]))


def _condition_legend(ax, conds: Sequence[Dict]) -> None:
    """Numbered condition key: text-only rows, so the digits are the same glyphs as
    the numbers drawn in the panels."""
    from matplotlib.lines import Line2D

    # Names come from the shared condition registry, so the key reads with exactly
    # the labels used by the retention heatmaps rather than a second vocabulary.
    handles = [Line2D([], [], ls="", marker="", label=f"{r['key']}  {_cond_label(r)}")
               for r in conds]
    leg = ax.legend(handles=handles, loc="lower right", fontsize=_FS_LEGEND,
                    title="Corruption type", title_fontsize=_FS_LEGEND,
                    handlelength=0.0, handletextpad=0.0, labelspacing=0.32,
                    borderpad=0.4, borderaxespad=0.0, bbox_to_anchor=_LEGEND_ANCHOR,
                    framealpha=0.92,
                    edgecolor="#cccccc", fancybox=False)
    leg.get_frame().set_linewidth(0.4)
    leg.get_title().set_color(_INK)


def plot_loss_vs_reshuffle_panels(
    panels: Sequence[Dict],
    out_path: Optional[Path] = None,
    width: float = 3.15,
    panel_height: float = 1.45,
):
    """Stacked (a)/(b) coverage-vs-ordering figure sized for one column.

    panels: one dict per panel, in draw order:
        {"title": str,                  # e.g. "(a) Phoenix-2014T"
         "rows":  [ {label, long_label, key, x_mean, x_std, content_mean, content_std,
                     function_mean, function_std, is_baseline}, ... ]}
        `key` is the small integer drawn on the connector; `long_label` (falling back
        to `label`) is what the numbered key in the last panel spells out.
    out_path: the PNG to write.
    Returns the figure.
    """
    _apply_style()
    import matplotlib.pyplot as plt

    n = len(panels)
    gap = 0.20          # in, room for each lower panel's title
    top_pad = 0.13      # in, first panel's title
    bottom_pad = 0.30   # in, x tick labels + shared x label
    left_pad = 0.33     # in, y tick labels + shared y label
    right_pad = 0.03
    height = top_pad + n * panel_height + (n - 1) * gap + bottom_pad

    fig, axes = plt.subplots(n, 1, sharex=True, sharey=True,
                             figsize=(width, height))
    axes = list(axes) if n > 1 else [axes]
    fig.subplots_adjust(left=left_pad / width, right=1 - right_pad / width,
                        top=1 - top_pad / height, bottom=bottom_pad / height,
                        hspace=gap / panel_height)

    for ax, panel in zip(axes, panels):
        _draw_panel(ax, panel["rows"], panel["title"])
        # Faint dataset wash behind each panel: blue for Phoenix, orange for
        # CSL-Daily, matching the retention heatmaps. Only the panel background
        # changes; the markers keep the content/function palette, so the tint says
        # "which dataset" without competing with what the markers say.
        tint = DATASET_TINTS[dataset_key(panel.get("dataset") or panel["title"])]
        ax.set_facecolor(tint)

    _marker_legend(axes[0])
    conds = [r for r in panels[-1]["rows"] if not r.get("is_baseline")]
    _condition_legend(axes[-1], conds)

    fig.supxlabel(_XLABEL, fontsize=_FS_LABEL, y=0.008)
    fig.supylabel(_YLABEL, fontsize=_FS_LABEL, x=0.010)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.012)
        print(f"Saved -> {out_path}")
    return fig
