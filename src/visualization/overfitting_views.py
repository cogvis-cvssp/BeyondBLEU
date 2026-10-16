from __future__ import annotations

# -----------------------------------------------------------------------------
# overfitting_views.py: the per-instance distribution figures drawn by
# src/experiments/overfitting/qa_distribution.py.
#
#  plot_qa_bleu_per_model()  Fig. performancedist: per-model sentence BLEU-4 and QA
#      histograms overlaid on one 0-100 axis, one row per dataset.
#  plot_qa_distribution()    the discrete pmf of per-segment QA accuracy and the n_q
#      distribution that sets its attainable grid.
#
# COLOUR. Blue = BLEU-4, orange = QA. Blue-orange is chosen over this repo's blue-violet
# metric pair (plot_style.py) because blue and violet are the pair colour-vision-deficient
# readers most often confuse, and these figures overlay two filled distributions.
# -----------------------------------------------------------------------------

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from plot_style import set_style  # type: ignore[import-not-found]

MODEL_COLOR = "#4C72B0"    # BLEU-4 (and the 100% mass in the pmf)
CEILING_COLOR = "#C4661F"  # QA (and the 0% mass in the pmf)


def _panel_title(ax, text: str) -> None:
    ax.set_title(text, loc="left", pad=6)


def plot_qa_bleu_per_model(data: Dict[str, Dict[str, Dict[str, Sequence[float]]]],
                           out_path: Path,
                           model_order: Sequence[str],
                           ds_labels: Optional[Dict[str, str]] = None,
                           bin_width: float = 5.0,
                           figsize: Optional[tuple] = None) -> None:
    """Per-instance QA and BLEU-4 distributions, one ROW per dataset and one COLUMN per
    model, with the two metrics overlaid in a shared panel.

    data: {dataset: {model: {"QA": [...], "BLEU": [...]}}}, values on 0-100.

    Both metrics are scored on the SAME instances and both live on 0-100, so they share
    one x axis and one common binning, which is what makes the overlay legible. The
    common binning is a deliberate compromise: QA is genuinely discrete (k/n_Q), so bins
    smear its spikes, and `plot_qa_distribution` remains the reference for QA's true
    shape. Here the goal is comparing two distributions, which needs shared support.

    y is shared ACROSS each row so the models of one dataset are directly comparable, and
    the first bin is the floor bin: mass there means "conveyed essentially nothing".
    """
    set_style()
    ds_labels = ds_labels or {}
    datasets = list(data)
    models = [m for m in model_order if any(m in data[d] for d in datasets)]
    if not models:
        return None
    fig, axes = plt.subplots(len(datasets), len(models), squeeze=False, sharex=True,
                             sharey="row",
                             figsize=figsize or (2.6 * len(models), 2.1 * len(datasets)))
    bins = np.arange(0, 100 + bin_width, bin_width)
    style = {"BLEU": (MODEL_COLOR, "BLEU-4 (sentence)"),
             "QA": (CEILING_COLOR, "QA (per segment)")}

    for r_i, dataset in enumerate(datasets):
        for c_i, model in enumerate(models):
            ax = axes[r_i][c_i]
            per_metric = data[dataset].get(model)
            if not per_metric:
                ax.set_axis_off()
                continue
            for metric, (color, label) in style.items():
                v = np.asarray(per_metric.get(metric) or [], dtype=float)
                if v.size == 0:
                    continue
                w = np.full(v.size, 100.0 / v.size)  # y as % of this model's instances
                ax.hist(v, bins=bins, weights=w, color=color, alpha=0.45,
                        histtype="stepfilled", edgecolor=color, linewidth=1.0,
                        label=label if (r_i == 0 and c_i == 0) else None, zorder=2)
            qa = np.asarray(per_metric.get("QA") or [], dtype=float)
            bl = np.asarray(per_metric.get("BLEU") or [], dtype=float)
            if qa.size and bl.size:
                # Means OF THE PLOTTED VALUES. For QA this is the reported metric; for
                # BLEU-4 it is the mean of SENTENCE scores, which is NOT the corpus BLEU-4
                # a paper reports (corpus BLEU aggregates n-gram counts and so weights long
                # sentences more). Labelled "mean" to keep the two from being conflated.
                # Stacked on three lines: the panels are narrow once models are columns.
                ax.annotate(f"mean QA {qa.mean():.0f}\n"
                            f"mean sent-BLEU {bl.mean():.0f}\n"
                            f"QA=0: {100 * (qa == 0).mean():.0f}%",
                            (0.975, 0.93), xycoords="axes fraction", ha="right", va="top",
                            fontsize=6.2, color="#3A3A3A", linespacing=1.25,
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none",
                                      alpha=0.72))
            if c_i == 0:
                # labelpad keeps the benchmark name clear of the y tick labels; the
                # figure-level supylabel is pinned further left still (see below), so
                # the two no longer cross.
                ax.set_ylabel(ds_labels.get(dataset, dataset), fontsize=8.5,
                              fontweight="bold", labelpad=2)
            if r_i == 0:
                _panel_title(ax, model)
            ax.set_xlim(0, 100)
            ax.tick_params(labelsize=7.5)

    fig.supxlabel("metric value on the instance (0–100)", fontsize=9)

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
                   fontsize=8.5, bbox_to_anchor=(0.5, -0.055))
    # The per-row ylabel carries the BENCHMARK name and the figure-level label
    # carries the UNIT, and both sit on the left edge. tight_layout with a left of 0
    # leaves the supylabel no strip of its own, so it was printed straight through
    # "Phoenix-2014T"/"CSL-Daily". Reserve a strip proportional to the figure width
    # (a fixed fraction shrinks in inches as models are added) and pin the label in it.
    left_strip = min(0.05, 0.55 / fig.get_size_inches()[0])
    fig.tight_layout(rect=(left_strip, 0.02, 1, 1))
    fig.supylabel("% of the model's scored instances", fontsize=9,
                  x=left_strip * 0.35)
    fig.savefig(out_path, bbox_inches="tight")
    return None


def plot_qa_distribution(spec_by_dataset: Dict[str, Dict], out_path: Path,
                         ds_labels: Optional[Dict[str, str]] = None,
                         figsize: Optional[tuple] = None) -> None:
    """Discrete pmf of per-segment QA accuracy (top row) and the n_q distribution that
    sets its attainable grid (bottom row), one column per dataset.

    spec_by_dataset: {dataset: {values, pct, nq, pct_at_0, pct_at_1, n_models}}.

    Bars at the attainable values rather than an equal-width histogram: qa_acc = k/n_q is
    a rational with a small denominator, so density between the spikes cannot occur and
    binning would invent it. The two extreme masses are called out directly because they
    carry the finding: a floor at 0 means "conveyed nothing the questions asked about".
    """
    set_style()
    ds_labels = ds_labels or {}
    datasets = list(spec_by_dataset)
    fig, axes = plt.subplots(2, len(datasets), squeeze=False,
                             figsize=figsize or (4.6 * len(datasets), 5.0),
                             gridspec_kw={"height_ratios": [2.0, 1.0]})

    for c_i, dataset in enumerate(datasets):
        spec = spec_by_dataset[dataset]
        ax = axes[0][c_i]
        vals = np.array(spec["values"], dtype=float) * 100.0
        pct = np.array(spec["pct"], dtype=float)
        # Colour the two extremes: 0 = conveyed nothing, 100 = conveyed everything asked.
        colors = [CEILING_COLOR if v <= 0 else (MODEL_COLOR if v >= 100 else "#9AA7B8")
                  for v in vals]
        ax.bar(vals, pct, width=1.9, color=colors, linewidth=0)
        ax.set_xlim(-3, 103)
        ax.set_xlabel("per-segment QA accuracy (%)", fontsize=8)
        ax.set_ylabel("% of scored segments", fontsize=8)
        ax.annotate(f"{spec['pct_at_0']:.1f}% score exactly 0",
                    (0, spec["pct_at_0"]), textcoords="offset points", xytext=(6, 4),
                    fontsize=7.5, color=CEILING_COLOR, fontweight="bold", ha="left")
        ax.annotate(f"{spec['pct_at_1']:.1f}% score exactly 100",
                    (100, spec["pct_at_1"]), textcoords="offset points", xytext=(-6, 4),
                    fontsize=7.5, color=MODEL_COLOR, fontweight="bold", ha="right")
        _panel_title(ax, f"{ds_labels.get(dataset, dataset)}  "
                         f"({spec.get('n_models', 0)} models pooled)")

        ax2 = axes[1][c_i]
        nq = spec.get("nq") or {}
        ks = sorted(nq)
        tot = sum(nq.values()) or 1
        ax2.bar(ks, [100 * nq[k] / tot for k in ks], width=0.7, color="#9AA7B8",
                linewidth=0)
        ax2.set_xticks(ks)
        ax2.set_xlabel("questions admitted per reference ($n_Q$)", fontsize=8)
        ax2.set_ylabel("% of references", fontsize=8)
        if ks:
            med = float(np.median([k for k in ks for _ in range(nq[k])]))
            ax2.axvline(med, color=CEILING_COLOR, lw=1.4, ls="--")
            ax2.annotate(f"median {med:.0f}\n(resolution {100 / med:.0f} pts)",
                         (med, ax2.get_ylim()[1] * 0.95), textcoords="offset points",
                         xytext=(6, 0), fontsize=7, color=CEILING_COLOR, va="top")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    return None
