#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# overfitting_onecol.py: the two one-column training-likeness figures (Fig. sensitivity
# and Fig. retained), plotted from the CSVs training_likeness_trends.py writes (no model
# loading, no embeddings).
#
# TWO VIEWS, and they are NOT the same figure:
#
#   --view retained     Fig. retained: R_m(f) = C_m(f) / C_m(1), the retained
#                       fraction. x is the included fraction f (test set admitted LEAST-training-like
#                       first), a secondary top axis gives the likeness of the last
#                       admitted instance, every curve ends at 100% by construction.
#                       Insensitive metric -> flat near 100%.
#                       Source: training_likeness_cumulative.csv
#
#   --view sensitivity  Fig. sensitivity: the LOCAL derivative d(metric)/d(likeness)
#                       in a sliding window, as a % of the model's own full-set score per likeness point. x
#                       is likeness itself, not a fraction; there is no 100% endpoint
#                       and no cumulation. Insensitive metric -> flat near 0.
#                       Source: training_likeness_sensitivity.csv
#
# Both average over the M models and band the min-max, which is the one thing the two
# views do share.
#
# LAYOUT: the two datasets are STACKED, one panel per row. They are independent
# evaluations that share only their y quantity, so stacking lets each keep its own x
# (the sensitivity view's likeness ranges barely overlap: 54-96 vs 28-72) and gives the
# curves the full column width (side by side gives each ~1.6in). --side-by-side draws
# the one-row layout instead.
#
# Space budget (single column of a two-column paper): dataset names annotated INSIDE the
# axes, ONE shared y label on the figure rather than one per panel, legend on the top
# margin in one row, the min-max/model-count note left to the caption, and -- for
# retained -- the secondary likeness axis reduced to tick labels unless --top-label.
#
# INPUT:  results/main/overfitting/training_likeness_{cumulative,sensitivity}.csv
# OUTPUT: results/main/overfitting/training_likeness_<view>_onecol.png
#
# USAGE:
#   python src/visualization/overfitting_onecol.py --view retained
#   python src/visualization/overfitting_onecol.py --view sensitivity --height 1.5
# -----------------------------------------------------------------------------

import argparse
import csv
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
import bootstrap  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_style import set_style  # noqa: E402  # type: ignore[import-not-found]

REPO = Path(__file__).resolve().parents[2]
OVER = REPO / "results" / "main" / "overfitting"

DS_LABEL = {"phoenix": "Phoenix-2014T", "csl": "CSL-Daily"}
# Blue BLEU-4, orange QA, as in Fig. performancedist (overfitting_views.py).
STYLE = {"BLEU": ("#4C72B0", "BLEU-4"), "QA": ("#DD8452", "QA")}


def _rows(path: Path) -> List[dict]:
    bootstrap.require(path, f"{path.name} (run src/experiments/overfitting/"
                            "training_likeness_trends.py)")
    with path.open() as fh:
        return list(csv.DictReader(fh))


def load_retained(path: Path) -> Dict[str, dict]:
    """dataset -> {x, thresholds, curves{metric: (M x len(x)) retained %}}.

    R_m(f) is formed per MODEL against that model's own C_m(1) before any averaging,
    which is the whole point of the normalisation: it removes level differences between
    models (and between the two metrics) so the band shows spread in RETENTION.
    """
    out: Dict[str, dict] = OrderedDict()
    for ds in ("phoenix", "csl"):
        rs = [r for r in _rows(path) if r["dataset"] == ds]
        if not rs:
            continue
        models = sorted({r["model"] for r in rs})
        xs = sorted({float(r["frac_included"]) for r in rs})
        # The sort key is the reference's likeness, which does not depend on the model,
        # so any model's threshold column is the same series.
        by_frac = {float(r["frac_included"]): r for r in rs if r["model"] == models[0]}
        curves = {}
        for metric, col in (("BLEU", "corpus_bleu4"), ("QA", "qa_mean")):
            M = np.full((len(models), len(xs)), np.nan)
            for i, m in enumerate(models):
                seen = {float(r["frac_included"]): float(r[col])
                        for r in rs if r["model"] == m}
                row = np.array([seen.get(f, np.nan) for f in xs])
                if np.isnan(row[-1]) or row[-1] == 0:
                    continue
                M[i] = 100.0 * row / row[-1]
            curves[metric] = M
        out[ds] = {"x": 100.0 * np.array(xs),
                   "thresholds": [float(by_frac[f]["likeness_threshold"]) for f in xs],
                   "curves": curves, "n_models": len(models)}
    return out


def load_sensitivity(path: Path, column: str = "slope_pct_of_full") -> Dict[str, dict]:
    """dataset -> {x = window centres in likeness points, curves{metric: M x len(x)}}."""
    out: Dict[str, dict] = OrderedDict()
    all_rows = _rows(path)
    for ds in ("phoenix", "csl"):
        rs = [r for r in all_rows if r["dataset"] == ds]
        if not rs:
            continue
        models = sorted({r["model"] for r in rs})
        xs = sorted({float(r["likeness_centre"]) for r in rs})
        curves = {}
        for metric in ("BLEU", "QA"):
            M = np.full((len(models), len(xs)), np.nan)
            for i, m in enumerate(models):
                # Windows dropped for having too few segments simply have no row; they
                # stay NaN so the line breaks rather than interpolating over the gap.
                seen = {float(r["likeness_centre"]): float(r[column])
                        for r in rs if r["model"] == m and r["metric"] == metric}
                M[i] = [seen.get(x, np.nan) for x in xs]
            curves[metric] = M
        out[ds] = {"x": np.array(xs), "curves": curves, "n_models": len(models)}
    return out


def plot(data: Dict[str, dict], view: str, out: Path | None = None,
         width: float = 3.4, height: float | None = None, top_label: bool = False,
         end_labels: bool = True, stacked: bool = True):
    set_style()
    datasets = list(data)
    if height is None:
        height = (2.6 if view == "retained" else 2.3) if stacked else 1.75
    if stacked:
        # sharex only where the x means the same thing in both panels: the retained
        # view's f is a fraction of the test set, the sensitivity view's x is a raw
        # likeness and the two datasets sit on different ranges.
        fig, axes = plt.subplots(len(datasets), 1, squeeze=False,
                                 sharey=True, sharex=(view == "retained"),
                                 figsize=(width, height))
        axes = axes[:, 0]
    else:
        fig, axes = plt.subplots(1, len(datasets), squeeze=False, sharey=True,
                                 figsize=(width, height))
        axes = axes[0]
    n_models = max(d["n_models"] for d in data.values())

    for ax, ds in zip(axes, datasets):
        d = data[ds]
        x = d["x"]
        for metric, (color, label) in STYLE.items():
            M = d["curves"].get(metric)
            if M is None or np.all(np.isnan(M)):
                continue
            mean = np.nanmean(M, axis=0)
            ok = ~np.isnan(mean)
            ax.fill_between(x[ok], np.nanmin(M, axis=0)[ok], np.nanmax(M, axis=0)[ok],
                            color=color, alpha=0.18, linewidth=0, zorder=2)
            ax.plot(x[ok], mean[ok], color=color, lw=1.15, zorder=3,
                    label=label if ax is axes[0] else None)
            # Left end only: for `retained` the right end is 100% by construction, and
            # for `sensitivity` neither end is a headline number.
            if end_labels and view == "retained":
                ax.annotate(f"{mean[ok][0]:.0f}%", (x[ok][0], mean[ok][0]),
                            textcoords="offset points", xytext=(1.5, -0.5),
                            fontsize=4.6, color=color, va="top", ha="left", zorder=6)

        ax.annotate(DS_LABEL.get(ds, ds), (0.035, 0.965), xycoords="axes fraction",
                    ha="left", va="top", fontsize=5.6, fontweight="bold",
                    color="#2A2A3A", zorder=7)
        ax.tick_params(labelsize=5.0, pad=1.2)

        if view == "retained":
            ax.set_xlim(0, 101)
            ax.set_ylim(0, 104)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_xticks([0, 25, 50, 75, 100])
            top = ax.secondary_xaxis("top")
            xs, th = d["x"], d["thresholds"]
            picks = [25.0, 50.0, 75.0, 100.0]
            idx = [int(np.argmin(np.abs(xs - p))) for p in picks]
            top.set_xticks([xs[j] for j in idx])
            top.set_xticklabels([f"{th[j]:.0f}" for j in idx], fontsize=4.6)
            top.tick_params(pad=0.8, length=1.6)
            if top_label:
                top.set_xlabel("likeness at last admitted", fontsize=5.0, labelpad=1.0)
        else:
            ax.axhline(0, color="#9A9A9A", lw=0.6, ls=":", zorder=1)
            ax.margins(x=0.01)

    if view == "retained":
        ylabel = "% of full-test-set score retained"
        xlabel = "% of test set included, admitted least-training-like first"
    else:
        ylabel = "% of own score per likeness point"
        xlabel = "training-likeness of the reference"

    if stacked:
        # One shared y label on the figure: two per-panel labels would repeat the same
        # string and eat width the curves need.
        fig.supylabel(ylabel, fontsize=5.8, x=0.012)
    else:
        axes[0].set_ylabel(ylabel.replace(" score retained", "\nscore retained")
                           .replace(" per likeness", "\nper likeness"),
                           fontsize=5.6, linespacing=1.1)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=5.4, columnspacing=1.0, handlelength=1.2, handletextpad=0.4,
               bbox_to_anchor=(0.5, 1.03 if view == "retained" else 1.005))
    fig.supxlabel(xlabel, fontsize=5.8, y=0.005)
    if stacked:
        # The retained panels each carry a secondary top axis, so they need real space
        # between them; the sensitivity panels only need room for panel 1's own ticks.
        fig.subplots_adjust(left=0.125, right=0.995,
                            top=0.90 if view == "retained" else 0.955,
                            bottom=0.145,
                            hspace=0.42 if view == "retained" else 0.30)
    else:
        fig.subplots_adjust(left=0.135, right=0.995,
                            top=0.855 if view == "retained" else 0.90,
                            bottom=0.215, wspace=0.07)

    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        print(f"Saved -> {out}")
    return fig


def main() -> None:
    p = argparse.ArgumentParser(
        description="One-column training-likeness figures, replotted from the CSVs.")
    p.add_argument("--view", default="retained", choices=("retained", "sensitivity"),
                   help="retained = R_m(f), the paper's cumulative view; "
                        "sensitivity = the local derivative view.")
    p.add_argument("--width", type=float, default=3.4, help="inches (one column)")
    p.add_argument("--height", type=float, default=None,
                   help="inches; default depends on the view and the layout.")
    p.add_argument("--side-by-side", action="store_true",
                   help="One row of panels instead of stacking the datasets.")
    p.add_argument("--top-label", action="store_true",
                   help="Title the secondary likeness axis (retained view); costs a "
                        "line of height, so it is off by default.")
    p.add_argument("--no-end-labels", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    if args.view == "retained":
        data = load_retained(OVER / "training_likeness_cumulative.csv")
    else:
        data = load_sensitivity(OVER / "training_likeness_sensitivity.csv")

    out = args.out or (OVER / f"training_likeness_{args.view}_onecol.png")
    plot(data, args.view, out=out, width=args.width, height=args.height,
         top_label=args.top_label, end_labels=not args.no_end_labels,
         stacked=not args.side_by_side)

    for ds, d in data.items():
        for metric, M in d["curves"].items():
            mean = np.nanmean(M, axis=0)
            ok = ~np.isnan(mean)
            print(f"{DS_LABEL.get(ds, ds):>14} {metric:>4}  "
                  f"left {mean[ok][0]:7.2f}  right {mean[ok][-1]:7.2f}  "
                  f"max {np.nanmax(mean):7.2f}  (M={d['n_models']})")


if __name__ == "__main__":
    main()
