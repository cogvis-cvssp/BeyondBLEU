#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# qa_stability.py: Fig. qastability, the QA accuracy of every system across the ten
# end-to-end repeats.
#
# One panel per dataset (Phoenix-2014T on a blue wash, CSL-Daily on an orange one, the
# dataset identity used throughout the paper), repeat on x, QA accuracy on y, one line
# per system. Keeping the absolute accuracy axis shows both whether the leaderboard
# holds (lines that cross are pairs the metric cannot separate) and the margin each
# ordering has to clear. The y-axes are independent and zoomed to the data, so a spread
# of a few tenths of a point stays legible.
#
# INPUT:  results/main/qa_stability/stability.json  (from src/experiments/slt/
#         qa_stability_report.py; no LLM, no GPU)
# OUTPUT: results/main/qa_stability/qa_stability.png
#
# USAGE:
#   python src/visualization/qa_stability.py
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
import bootstrap  # noqa: E402  (sets sys.path + data paths; must import first)

import matplotlib  # noqa: E402
matplotlib.use("Agg")  # headless: render straight to PNG
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402

from plot_style import (  # noqa: E402  # type: ignore[import-not-found]
    CSL_PANEL, MODEL_COLORS, PHOENIX_PANEL, set_style,
)
from model_registry import DISPLAY_ORDER  # noqa: E402  # type: ignore[import-not-found]

IN_JSON = bootstrap.REPO / "results" / "main" / "qa_stability" / "stability.json"
OUT_PNG = bootstrap.REPO / "results" / "main" / "qa_stability" / "qa_stability.png"

# One column of a two-column paper, so type is scaled up (see plot_style.set_style).
FONT_SCALE = 1.25
DATASET_LABEL = {"phoenix": "Phoenix-2014T", "csl": "CSL-Daily"}
# Older stability.json files label SingleStream by its former short name.
LEGACY_LABELS = {"SiSt": "SingleStream"}
# Dataset identity is carried by the panel wash, so the boxes are free to encode the
# SYSTEM (one model = one colour, from the validated palette in plot_style).
DATASET_PANEL = {"phoenix": PHOENIX_PANEL, "csl": CSL_PANEL}
INK = "#111111"   # all type is black; colour is reserved for the marks


def _rows(entry: dict):
    """(label, run values, mean, sd) per system, in the paper's display order."""
    rows = [(LEGACY_LABELS.get(s["label"], s["label"]), s["qa"]["values"],
             s["qa"]["mean"], s["qa"]["sd"]) for s in entry["accuracy"].values()]
    return sorted(rows, key=lambda r: (DISPLAY_ORDER.index(r[0])
                                       if r[0] in DISPLAY_ORDER else 99))


def plot_lines(data: list, out: Path | None = None, width: float = 3.4,
               height: float = 2.05):
    """QA accuracy of every system across the ten repeats.

    Panels keep independent y axes: Phoenix-2014T spans ten points, CSL-Daily fifty,
    and forcing one scale would flatten the panel where the near-ties live.
    """
    set_style(scale=FONT_SCALE)
    order = [d for k in ("phoenix", "csl") for d in data if d["dataset"] == k]

    fig, axes = plt.subplots(1, len(order), figsize=(width, height),
                             gridspec_kw={"wspace": 0.42})
    axes = np.atleast_1d(axes)

    for ax, entry in zip(axes, order):
        ds = entry["dataset"]
        rows = _rows(entry)
        n_runs = len(rows[0][1])
        x = np.arange(1, n_runs + 1)
        ax.set_facecolor(DATASET_PANEL[ds])

        for lab, vals, mean, sd in rows:
            ax.plot(x, vals, color=MODEL_COLORS.get(lab, "#666666"), lw=1.7,
                    marker="o", markersize=2.8, markeredgecolor="white",
                    markeredgewidth=0.4, zorder=3, solid_capstyle="round")
        # CSL-Daily lines are flat and far apart, so its right margin is the natural
        # place for the one label column the figure needs. Labels are nudged apart
        # where two systems land close together (GFSLT-VLP and SignCL are 2 points
        # apart on a 50-point axis and collide at this type size).
        if ds == "csl":
            ax.set_ylim(auto=True)
            fig.canvas.draw()                      # ylim must be final to space labels
            lo, hi = ax.get_ylim()
            min_gap = (hi - lo) * 0.075
            placed = sorted(((vals[-1], lab) for lab, vals, _, _ in rows), reverse=True)
            ys = []
            for val, lab in placed:
                y = val if not ys else min(val, ys[-1] - min_gap)
                ys.append(y)
            for (val, lab), y in zip(placed, ys):
                ax.annotate(f" {lab}", xy=(n_runs, y), xytext=(6, 0),
                            textcoords="offset points", va="center", ha="left",
                            fontsize=6.0 * FONT_SCALE, color=INK,
                            annotation_clip=False, zorder=5)

        ax.set_xlim(0.6, n_runs + 0.4)
        ax.set_xticks([1, 5, 10][: n_runs])
        ax.set_xlabel("repeat")
        if ds == "phoenix":
            ax.set_ylabel("QA Acc (%)", color=INK, labelpad=2)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="x", visible=False)
        ax.tick_params(colors=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(DATASET_LABEL[ds], color=INK, fontsize=6.4 * FONT_SCALE, pad=2.5)

    fig.tight_layout()

    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        print(f"Saved -> {out}")
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description="Run-to-run stability figure.")
    p.add_argument("--in-json", type=Path, default=IN_JSON)
    p.add_argument("--out", type=Path, default=OUT_PNG)
    p.add_argument("--width", type=float, default=3.4, help="inches (one column)")
    p.add_argument("--height", type=float, default=2.05, help="inches")
    args = p.parse_args()

    bootstrap.require(args.in_json, "stability.json (run src/experiments/slt/"
                                    "qa_stability_report.py)")
    data = json.loads(args.in_json.read_text(encoding="utf-8"))
    plot_lines(data, out=args.out, width=args.width, height=args.height)

    # Which neighbouring systems are NOT separated by their run-to-run spread: the
    # question the figure lets a reader answer by eye.
    for e in data:
        rows = sorted(_rows(e), key=lambda r: -r[2])
        print(f"\n{e['dataset']}: neighbouring systems, mean +/- 1 SD over runs")
        for (la, _, ma, sa), (lb, _, mb, sb) in zip(rows, rows[1:]):
            overlap = (ma - sa) <= (mb + sb)
            print(f"  {la:>12} {ma:5.2f}+-{sa:.2f}  vs {lb:>12} {mb:5.2f}+-{sb:.2f}"
                  f"   gap {ma - mb:5.2f}  {'OVERLAP' if overlap else 'separated'}")


if __name__ == "__main__":
    main()
