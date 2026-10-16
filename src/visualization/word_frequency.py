from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import seaborn as sns
from matplotlib.ticker import ScalarFormatter

from metric_attribution import _C_COLOR, _F_COLOR  # type: ignore[import-not-found]

# -----------------------------------------------------------------------------
# word_frequency.py: rank-frequency (Zipf) curves of the spoken-language reference
# vocabulary, split into the same CONTENT vs FUNCTION POS groups the BLEU-4/QA
# attribution figures use.
#
# One curve per group: word types sorted by token frequency DESCENDING, so x is the
# word's rank within its own group and y is how often that word occurs. The two
# curves are drawn as semi-transparent filled areas over each other:
#   * function words  -> a short, tall curve: FEW types, each very frequent. n-gram
#     metrics see them constantly, and a language prior can supply them.
#   * content words   -> a long, flat curve: MANY types, most of them rare (a large
#     hapax tail). These are the words that actually carry the message, and each one
#     contributes almost nothing to a corpus-level n-gram count.
# The gap between the two curves' right-hand ends is the vocabulary-size asymmetry;
# the gap between their left-hand ends is the frequency asymmetry.
#
# Log-log axes by default: a Zipf distribution is near-linear there, and it is the
# only scaling that shows a 40-type group and a 1500-type group in one frame.
# -----------------------------------------------------------------------------

# Panels annotate the most frequent word of each group. CJK needs a font with Han
# coverage; DejaVu (the matplotlib default) renders tofu boxes.
_CJK_FONTS = ["Noto Sans CJK JP", "Noto Sans CJK SC", "Noto Serif CJK JP",
              "AR PL UMing TW MBE"]


def _cjk_font() -> Optional[str]:
    import matplotlib.font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    return next((f for f in _CJK_FONTS if f in have), None)


def _group_stats(freqs: Sequence[int]) -> Dict[str, float]:
    a = np.asarray(sorted(freqs, reverse=True), dtype=float)
    if a.size == 0:
        return {"types": 0, "tokens": 0, "hapax_pct": 0.0, "top": 0.0}
    return {"types": int(a.size), "tokens": int(a.sum()),
            "hapax_pct": 100.0 * float((a == 1).sum()) / a.size, "top": float(a[0])}


def plot_word_frequency(groups: List[Dict], out_path: Optional[Path] = None,
                        title: Optional[str] = None, scale: str = "loglog",
                        annotate_top: bool = True):
    """groups: [{name, label, color, freqs: [count, ...], top_words: [(word, count)]}],
    one entry per POS group. Draws the overlaid rank-frequency curves and returns
    the figure. `freqs` need not be pre-sorted."""
    sns.set_theme(style="darkgrid", context="paper", font_scale=1.0)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    cjk = _cjk_font()
    handles: List[Line2D] = []
    log_y = scale in ("loglog", "logy")
    # A log y-axis cannot show 0, so fills stop just under the count-1 floor; a
    # linear axis anchors them to a true zero baseline.
    base = 0.4 if log_y else 0.0

    for g in groups:
        freqs = np.asarray(sorted(g["freqs"], reverse=True), dtype=float)
        if freqs.size == 0:
            continue
        color = g["color"]
        ranks = np.arange(1, freqs.size + 1, dtype=float)
        st = _group_stats(g["freqs"])

        # Filled area + a defined edge on top: the fill carries the overlap, the
        # 2px edge keeps each curve readable where they cross.
        ax.fill_between(ranks, freqs, base, step="post", color=color, alpha=0.30,
                        linewidth=0, zorder=2)
        ax.step(ranks, freqs, where="post", color=color, lw=2.0, alpha=0.95,
                zorder=3, solid_joinstyle="round")

        handles.append(Line2D([0], [0], color=color, lw=2.5,
                              label=(f"{g['label']}: {st['types']:,} types, "
                                     f"{st['tokens']:,} tokens, "
                                     f"{st['hapax_pct']:.0f}% occur once")))

        # Selective direct label: the single most frequent word of the group.
        if annotate_top and g.get("top_words"):
            word, count = g["top_words"][0]
            kw = {"fontname": cjk} if (cjk and not word.isascii()) else {}
            ax.annotate(f"{word}  ({int(count):,})", (1.0, count),
                        textcoords="offset points", xytext=(9, 4), ha="left",
                        va="bottom", fontsize=8.5, color=color, fontweight="bold",
                        **kw)

    log_x = scale in ("loglog", "logx")
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")

    # Plain integer ticks on every linear axis: no 1e3 offset, no 10^n mantissa.
    # Ranks and counts are both counts of things, so scientific notation only costs
    # the reader a mental conversion.
    fmt = ScalarFormatter(useOffset=False, useMathText=False)
    fmt.set_scientific(False)
    if not log_x:
        ax.xaxis.set_major_formatter(fmt)
        ax.set_xlim(left=0)
    if not log_y:
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False, useMathText=False))
        ax.yaxis.get_major_formatter().set_scientific(False)

    # Both curves descend left-to-right, so the top-right corner is always empty:
    # the legend goes there rather than over the content group's rare-word tail.
    ax.set_ylim(bottom=0.7 if log_y else 0)
    ax.set_xlabel("word rank within its POS group  (most → least frequent)", fontsize=9.5)
    ax.set_ylabel("token frequency in the reference corpus", fontsize=9.5)
    ax.legend(handles=handles, fontsize=8.3, loc="upper right", framealpha=0.92)
    if title:
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", dpi=180)
        print(f"Saved -> {out_path}")
    return fig


def default_groups(content_freqs: Dict[str, int], function_freqs: Dict[str, int],
                   n_top: int = 5) -> List[Dict]:
    """Wrap two {word: count} maps in the group dicts plot_word_frequency expects,
    using the content/function colours shared with the attribution figures."""
    def top(d):
        return sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:n_top]

    return [
        {"name": "content", "label": "content words", "color": _C_COLOR,
         "freqs": list(content_freqs.values()), "top_words": top(content_freqs)},
        {"name": "function", "label": "function words", "color": _F_COLOR,
         "freqs": list(function_freqs.values()), "top_words": top(function_freqs)},
    ]
