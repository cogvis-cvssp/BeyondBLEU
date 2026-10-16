#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# human_concordance_lowbleu.py: Fig. wmt (single column), per-campaign Kendall
# concordance of BLEU-4 and QA with human preferences, restricted to the campaigns
# whose systems score at or below a BLEU-4 cutoff (default 30), with a thin strip
# underneath carrying the BLEU-4 level itself.
#
# WHY THE CUTOFF: the full history mixes campaigns whose systems sit near 17 BLEU with
# ones near 36, and a metric's ordering power is not independent of the level it is
# ordering at -- above ~30 the surviving differences are increasingly ones sentence
# BLEU-4 cannot see. Holding the level roughly fixed makes the bars comparable as a
# group. The strip is what makes that claim checkable: it shows how far below the cutoff
# each campaign actually is, so a bar cannot be read without its level.
#
# The cutoff is applied per CAMPAIGN (the plotted unit), not per language pair, so a
# campaign is kept or dropped whole and the n= under each tick counts its language
# pairs. --per-pair-cutoff applies it to the individual test sets
# instead, which changes the bar means (a campaign can then be plotted from a subset of
# its pairs).
#
# Sized for one column of a two-column paper: no suptitle (the caption carries it),
# short regime tags instead of the three-line band captions, horizontal year ticks.
#
# INPUT:  results/main/human_concordance/<model>/results.json
# OUTPUT: results/main/human_concordance/<model>/human_concordance_lowbleu.png
#
# USAGE:
#   python src/visualization/human_concordance_lowbleu.py --model qwen2.5-32b
#   python src/visualization/human_concordance_lowbleu.py --max-bleu 25 --title
# -----------------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
import bootstrap  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_style import (  # noqa: E402  # type: ignore[import-not-found]
    BLEU_COLOR, QA_COLOR, set_style,
)
from human_concordance_history import (  # noqa: E402  # type: ignore[import-not-found]
    REGIME_BAND, REGIME_SEQ, aggregate, campaign_of,
)
from system_bleu_history import collect  # noqa: E402  # type: ignore[import-not-found]

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "results" / "main" / "human_concordance"

# Short tags: at one-column width the three-line REGIME_BAND captions would be wider
# than the bands they label.
REGIME_TAG = {"RR": "RR", "daRR": "daRR", "MQM": "MQM"}

# The year is the only part of the campaign name that has to survive at 5pt; TED shares
# 2021 with wmt21 so it keeps its name instead.
def tick_label(g: dict) -> str:
    return "TED" if g["campaign"] == "ted" else str(g["year"])


# Every type size in this figure is a literal multiplied by FONT_SCALE. The figure is
# 3.4in wide (one column of a two-column paper at roughly 1:1), so those literals are
# absolute points on the printed page, and the whole hierarchy has to move together to
# stay legible.
FONT_SCALE = 1.25


def plot(payload: dict, out: Path | None = None, model: str = "",
         max_bleu: float = 30.0, per_pair_cutoff: bool = False,
         level: str = "segment", title: bool = False,
         width: float = 3.4, height: float = 2.45):
    set_style(scale=FONT_SCALE)

    rows = [r for r in payload["datasets"] if not r["underpowered"]]
    rows.sort(key=lambda r: (REGIME_SEQ.index(r["regime"]), r["year"], r["pair"]))

    # BLEU-4 level per campaign (and per test set, for --per-pair-cutoff), from the
    # per-system means (system_bleu_history.collect).
    lvl = {g["campaign"]: g for g in collect(rows, "bleu", 1.0)}
    if per_pair_cutoff:
        keep = {r["key"] for r in rows
                if next((p["mean"] for p in lvl[campaign_of(r["key"])]["per_pair"]
                         if p["pair"] == r["pair"]), None) is not None
                and next(p["mean"] for p in lvl[campaign_of(r["key"])]["per_pair"]
                         if p["pair"] == r["pair"]) <= max_bleu}
        rows = [r for r in rows if r["key"] in keep]
        lvl = {g["campaign"]: g for g in collect(rows, "bleu", 1.0)}

    groups = aggregate(rows, level)
    groups = [g for g in groups if g["bleu"] is not None or g["qa"] is not None]
    dropped = [(g["label"], lvl[g["campaign"]]["mean"]) for g in groups
               if lvl[g["campaign"]]["mean"] > max_bleu]
    groups = [g for g in groups if lvl[g["campaign"]]["mean"] <= max_bleu]
    if not groups:
        raise SystemExit(f"No campaign has mean BLEU-4 <= {max_bleu}.")
    for g in groups:
        g["bleu_level"] = lvl[g["campaign"]]["mean"]
        g["bleu_level_sd"] = lvl[g["campaign"]]["sd"]

    x = np.arange(len(groups))
    bleu = [g["bleu"] for g in groups]
    qa = [g["qa"] for g in groups]
    bleu_e = [g["bleu_sd"] or 0.0 for g in groups]
    qa_e = [g["qa_sd"] or 0.0 for g in groups]
    width_bar = 0.38

    fig, (ax, axl) = plt.subplots(
        2, 1, sharex=True, figsize=(width, height),
        gridspec_kw={"height_ratios": [3.0, 0.42]})

    # --- regime background bands -------------------------------------------
    start = 0
    for i in range(len(groups) + 1):
        if i == len(groups) or groups[i]["regime"] != groups[start]["regime"]:
            _, colour = REGIME_BAND[groups[start]["regime"]]
            for a in (ax, axl):
                a.axvspan(start - 0.5, i - 0.5, color=colour, zorder=0)
            ax.annotate(REGIME_TAG[groups[start]["regime"]],
                        xy=((start + i - 1) / 2, 1.0),
                        xycoords=("data", "axes fraction"),
                        xytext=(0, -2.5), textcoords="offset points",
                        ha="center", va="top", fontsize=5.4 * FONT_SCALE, color="#3B3B4F", zorder=8)
            if i < len(groups):
                for a in (ax, axl):
                    a.axvline(i - 0.5, color="white", lw=1.2, zorder=1)
            start = i

    # --- row 1: the concordance bars -----------------------------------------
    b1 = ax.bar(x - width_bar / 2, bleu, width_bar, yerr=bleu_e, color=BLEU_COLOR,
                edgecolor="white", linewidth=0.4, zorder=3,
                error_kw={"lw": 0.7, "ecolor": "#2F4B7C", "capsize": 1.4})
    b2 = ax.bar(x + width_bar / 2, qa, width_bar, yerr=qa_e, color=QA_COLOR,
                edgecolor="white", linewidth=0.4, zorder=3,
                error_kw={"lw": 0.7, "ecolor": "#5B4494", "capsize": 1.4})
    ax.axhline(0, color="#555", lw=0.6, zorder=4)
    ax.set_ylabel("Kendall τ-like\n" + ("(matched pairs)" if level == "segment"
                                        else "(τ_b over systems)"), fontsize=6.2 * FONT_SCALE,
                  linespacing=1.15)
    vals = [v for v in bleu + qa if v is not None]
    lo = min(0.0, min(v - e for v, e in zip(bleu + qa, bleu_e + qa_e)
                      if v is not None))
    # Headroom for the regime tags, which sit inside the axes to save a row.
    ax.set_ylim(lo - 0.02, max(vals) * 1.42)
    ax.set_yticks([t for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
                   if lo - 0.02 <= t <= max(vals) * 1.42])
    ax.tick_params(labelsize=5.6 * FONT_SCALE, pad=1.5)
    ax.margins(x=0)
    ax.grid(axis="x", visible=False)

    # --- row 2: the BLEU-4 level the bars above were measured at ------------
    axl.bar(x, [g["bleu_level"] for g in groups], 0.62, color="#8FA6C9",
            edgecolor="white", linewidth=0.4, zorder=3)
    axl.axhline(max_bleu, color="#444", lw=0.6, ls=":", zorder=5)
    axl.set_ylim(0, max_bleu * 1.18)
    axl.set_yticks([0, max_bleu])
    axl.set_yticklabels(["0", f"{max_bleu:g}"], fontsize=5.2 * FONT_SCALE)
    axl.set_ylabel("BLEU-4", fontsize=5.6 * FONT_SCALE, labelpad=2)
    axl.tick_params(labelsize=5.2 * FONT_SCALE, pad=1.2)
    axl.grid(axis="both", visible=False)
    for i, g in enumerate(groups):
        axl.annotate(f"{g['bleu_level']:.0f}", xy=(i, g["bleu_level"]),
                     xytext=(0, 0.6), textcoords="offset points", ha="center",
                     va="bottom", fontsize=4.4 * FONT_SCALE, color="#22223B", zorder=6)

    axl.set_xlim(-0.5, len(groups) - 0.5)
    axl.set_xticks(x)
    axl.set_xticklabels([f"{tick_label(g)}\n$_{{n={g['n_pairs']}}}$" for g in groups],
                        fontsize=5.6 * FONT_SCALE, linespacing=0.95)
    # Wording kept short deliberately: at FONT_SCALE the long form ("n = language
    # pairs") overruns the 3.4in width and the closing bracket is clipped. The caption
    # spells out that n counts the campaign's language pairs.
    axl.set_xlabel(f"WMT campaign  (systems ≤ {max_bleu:g} BLEU-4; n = pairs)",
                   fontsize=5.8 * FONT_SCALE, labelpad=1.5)

    handles = [b1, b2, mpatches.Patch(facecolor="#E3E3EC", edgecolor="#BBB")]
    labels = ["BLEU-4", "QA", "label regime"]
    ax.legend(handles=handles, labels=labels, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=5.4 * FONT_SCALE, columnspacing=0.9,
              handlelength=1.1, handletextpad=0.45, borderpad=0.3, borderaxespad=0.15,
              frameon=False)

    if title:
        fig.suptitle(f"{model} · segment agreement with human preferences",
                     fontsize=6.4 * FONT_SCALE, y=1.06)
    fig.subplots_adjust(left=0.155, right=0.995, top=0.90, bottom=0.20, hspace=0.10)

    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
        print(f"Saved -> {out}")
    return fig, groups, dropped


def main() -> None:
    p = argparse.ArgumentParser(
        description="Single-column concordance bars for the low-BLEU campaigns.")
    p.add_argument("--model", default="qwen2.5-32b")
    p.add_argument("--max-bleu", type=float, default=30.0,
                   help="Keep campaigns whose mean per-system BLEU-4 is <= this.")
    p.add_argument("--per-pair-cutoff", action="store_true",
                   help="Apply the cutoff to individual test sets rather than whole "
                        "campaigns (changes the bar means).")
    p.add_argument("--level", default="segment", choices=("segment", "system"))
    p.add_argument("--title", action="store_true",
                   help="Add a one-line title; off by default so the LaTeX caption "
                        "carries it.")
    p.add_argument("--width", type=float, default=3.4, help="inches (one column)")
    p.add_argument("--height", type=float, default=2.45, help="inches")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    res = OUT_ROOT / args.model / "results.json"
    bootstrap.require(res, "human_concordance results.json "
                           "(run src/experiments/qa/human_concordance.py)")
    payload = json.loads(res.read_text())
    suffix = "" if args.level == "segment" else "_system"
    out = args.out or (OUT_ROOT / args.model /
                       f"human_concordance_lowbleu{suffix}.png")
    _, groups, dropped = plot(payload, out=out, model=args.model,
                              max_bleu=args.max_bleu,
                              per_pair_cutoff=args.per_pair_cutoff,
                              level=args.level, title=args.title,
                              width=args.width, height=args.height)
    print(f"\nkept {len(groups)} campaigns (mean BLEU-4 <= {args.max_bleu:g}):")
    for g in groups:
        print(f"  {g['label']:>14}  BLEU-4 {g['bleu_level']:5.2f}   "
              f"τ bleu {g['bleu']:+.3f}  τ qa {g['qa']:+.3f}  (n={g['n_pairs']})")
    if dropped:
        print("dropped:")
        for label, m in dropped:
            print(f"  {label:>14}  BLEU-4 {m:5.2f}")


if __name__ == "__main__":
    main()
