from __future__ import annotations

# -----------------------------------------------------------------------------
# pos_bleu_attribution.py: POS distribution over the input (gloss) vs output
# (reference) space, and the per-(model, POS) BLEU-4 attribution, for
# Fig. bleuretention (drawn by combined_attribution.py).
#
# The message: BLEU-4 is disproportionately attributed to POS categories that are
# far more frequent in the spoken-language OUTPUT (reference) than in the sign
# GLOSS INPUT, i.e. BLEU rewards the fluent spoken-language scaffolding that the
# visual input does not carry. Reads the precomputed CSVs (no recompute needed):
#   results/main/pos_bleu_attribution/pos_distributions.csv   source,pos,count,proportion
#   results/main/pos_bleu_attribution/bleu_attribution.csv    model,bleu,pos,bleu_pts,...
# -----------------------------------------------------------------------------

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import matplotlib as mpl
import pandas as pd

# POS excluded from the plots + minimum gloss frequency for a POS to be shown.
_EXCLUDE_POS = {"PUNCT", "X", "SPACE"}
MIN_GLOSS_FREQ = 10

# bleu_attribution.csv model label -> the paper's system name (Tab. combined_results).
# Phoenix-2014T labels first, then the CSL-Daily ones; order = display order.
MODEL_SHORT: Dict[str, str] = {
    "C2RL/s0": "C2RL", "FlaLLM 1.8/s0": "Fla-LLM", "GFSLT 3.1": "GFSLT",
    "GFSLT-Cico 4.2/s0": "CiCo", "SignCL 3.1/s0": "SignCL", "SingleStream": "SingleStream",
    "C2RL": "C2RL", "FlaLLM 4.6": "Fla-LLM", "GFSLT-VLP": "GFSLT",
    "CiCo": "CiCo", "SignCL": "SignCL",
}

BleuAttrib = Tuple[dict, dict, dict]   # (pts, pct, totals) keyed by model label


def filtered_pos_list(pos_dist_csv: Path,
                      sort_order: Optional[List[str]] = None
                      ) -> Tuple[List[str], Dict[str, int], Dict[str, int]]:
    """POS tags sorted by gloss (input) frequency; returns (pos_list, gloss_counts,
    ref_counts). Gloss = sign-gloss INPUT, Reference = spoken-language OUTPUT."""
    df = pd.read_csv(pos_dist_csv)
    gloss_rows = df[df["source"] == "Gloss"].set_index("pos")["count"]
    ref_rows = df[df["source"] == "Reference"].set_index("pos")["count"]
    gloss_counts, ref_counts, freq_order = {}, {}, []
    for pos, cnt in gloss_rows.sort_values(ascending=False).items():
        pos, cnt = str(pos), int(cnt)
        if pos in _EXCLUDE_POS or cnt <= MIN_GLOSS_FREQ:
            continue
        freq_order.append(pos)
        gloss_counts[pos] = cnt
        ref_counts[pos] = int(ref_rows.get(pos, 0))
    if sort_order is not None:
        present = set(freq_order)
        pos_list = [p for p in sort_order if p in present]
        pos_list += [p for p in freq_order if p not in set(pos_list)]
    else:
        pos_list = freq_order
    return pos_list, gloss_counts, ref_counts


def load_bleu_stats(bleu_csv: Path) -> BleuAttrib:
    """Per-(model, POS) BLEU-4 attribution: (pts, pct-of-model-total, totals)."""
    pts, pct, totals = {}, {}, {}
    if not Path(bleu_csv).exists():
        return pts, pct, totals
    df = pd.read_csv(bleu_csv)
    for label, grp in df.groupby("model"):
        bleu_100 = float(grp["bleu"].iloc[0])
        totals[label] = bleu_100
        pts[label], pct[label] = {}, {}
        for _, row in grp.iterrows():
            pos = str(row["pos"]); bp = float(row["bleu_pts"])
            pts[label][pos] = bp
            pct[label][pos] = bp / bleu_100 * 100 if bleu_100 else 0.0
    return pts, pct, totals


def draw_freq_bar(ax, pos_list: List[str], gloss_counts: dict, ref_counts: dict,
                  legend_inside: bool = False, count_fontsize: float = 8,
                  tick_fontsize: float = 8, legend_fontsize: float = 8,
                  tick_rotation: float = 0, gloss_color: str = "#4393C3",
                  text_color: str = "#E6812C",
                  gloss_label_color: str = "#2166AC",
                  text_label_color: str = "#B35806",
                  legend_ncol: int = 2,
                  column_bg: Optional[Sequence[Optional[str]]] = None,
                  column_bg_alpha: float = 0.16) -> None:
    """Bars: gloss (input) vs reference (output) POS token counts (log scale).

    `legend_inside` parks the legend just above the axes instead of outside the
    right edge; the outside placement reserves figure width that the plot never
    uses, which matters when the figure is tuned for readability."""
    bw = 0.28
    xs = list(range(len(pos_list)))
    gloss_h = [gloss_counts.get(p, 0) for p in pos_list]
    ref_h = [ref_counts.get(p, 0) for p in pos_list]
    if column_bg is not None:
        # Tint each POS column with its content/function group colour. The POS are not
        # ordered by group in every dataset (CSL-Daily interleaves them), so the tint
        # has to be per column rather than one split down the middle.
        for xi, colour in zip(xs, column_bg):
            if colour:
                ax.axvspan(xi - 0.5, xi + 0.5, color=colour, alpha=column_bg_alpha,
                           lw=0, zorder=0.6)
    ax.bar([x - bw / 2 for x in xs], gloss_h, width=bw, color=gloss_color, alpha=0.82,
           label="Gloss", zorder=3)
    ax.bar([x + bw / 2 for x in xs], ref_h, width=bw, color=text_color, alpha=0.82,
           label="Text", zorder=3)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.tick_params(axis="x", labelbottom=False, length=0)
    ax.tick_params(axis="y", labelsize=tick_fontsize, labelrotation=tick_rotation)
    if tick_rotation:
        for lb in ax.get_yticklabels():
            lb.set_va("center")
    ax.set_xlim(-0.5, len(pos_list) - 0.5)
    if legend_inside:
        # The rotated count labels sit above every bar, so no in-axes corner is
        # reliably free: park the legend just above the axes instead. Costs a sliver
        # of height and no width, and cannot collide with the data.
        ax.set_ymargin(0.30)
        ax.autoscale(axis="y")
        leg = ax.legend(fontsize=legend_fontsize, loc="lower right",
                        bbox_to_anchor=(1.0, 1.005), ncol=legend_ncol, frameon=False,
                        handlelength=1.1, handletextpad=0.4, columnspacing=1.4,
                        labelspacing=0.3)
        leg.set_zorder(6)
    else:
        leg = ax.legend(
            fontsize=legend_fontsize,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            ncol=1,
            frameon=False,
            handlelength=1.0,
            handletextpad=0.4,
        )

    for xi, h in zip(xs, gloss_h):
        ax.text(xi - bw / 2, h * 1.2, str(h), ha="center", va="bottom",
                fontsize=count_fontsize, rotation=65, color=gloss_label_color)
    for xi, h in zip(xs, ref_h):
        ax.text(xi + bw / 2, h * 1.2, str(h), ha="center", va="bottom",
                fontsize=count_fontsize, rotation=65, color=text_label_color)
