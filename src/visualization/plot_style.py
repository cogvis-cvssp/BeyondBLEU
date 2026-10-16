from __future__ import annotations

# -----------------------------------------------------------------------------
# plot_style.py: shared seaborn "darkgrid" setup and palettes for the paper figures.
#
#   METRIC_COLORS   BLEU-4 blue vs QA violet (Figs. oprank, opsim, wmt)
#   dataset / content|function / gloss|text palette  (the SLT corruption and
#                   attribution figures)
#   MODEL_COLORS    one colour per SLT system (Fig. qastability)
# -----------------------------------------------------------------------------

import matplotlib.pyplot as plt
import seaborn as sns

# Two-metric palette.
BLEU_COLOR = "#4C72B0"   # blue   -> BLEU-4
QA_COLOR = "#8763C9"     # violet -> QA content preservation
# Lighter tints for error bands / faint per-language traces.
BLEU_LIGHT = "#A6BCDD"
QA_LIGHT = "#C7B2E8"

METRIC_COLORS = {"BLEU": BLEU_COLOR, "QA": QA_COLOR}
METRIC_LIGHT = {"BLEU": BLEU_LIGHT, "QA": QA_LIGHT}

# Human-readable labels for the two metrics (legend / colour key).
METRIC_LABELS = {"BLEU": "BLEU-4 (n-gram overlap)", "QA": "QA (content preservation)"}


def set_style(scale: float = 1.0) -> None:
    """Apply the shared seaborn darkgrid theme + rc tweaks. Call once per figure.

    `scale` multiplies every type size. It exists because a figure printed one
    column wide in a two-column paper is reduced far more than one printed full
    width, so the same 9pt base reads comfortably in the second case and too small
    in the first. Callers that render single-column pass scale>1; the default
    leaves every other figure in the paper exactly as it was.
    """
    sns.set_theme(style="darkgrid", context="paper")
    plt.rcParams.update({
        "font.size": 9 * scale,
        "font.family": "serif",
        "axes.titlesize": 10 * scale,
        "axes.titleweight": "bold",
        "axes.labelsize": 9 * scale,
        "xtick.labelsize": 8.8 * scale,
        "ytick.labelsize": 8.8 * scale,
        "legend.fontsize": 8.5 * scale,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
    })


# ── SLT figure palette (corruption + attribution figures) ─────────────────────
# One palette for the SLT figures, so a colour means the same thing wherever it
# appears:
#
#   dataset identity   Phoenix-2014T = blue, CSL-Daily = orange. Used for the
#                      per-dataset sequential ramps (heatmap cells / attribution
#                      row) and for the faint panel tints in the scatter.
#   content|function   deep purple vs light violet: the split that recurs in the
#                      attribution strip, the retention bars and the
#                      coverage-vs-ordering scatter.
#   gloss|text         beige vs salmon: the input (gloss) and output (text) token
#                      distributions.
#
# Dataset identity owns blue and orange, so content|function takes the purples and
# gloss|text the warm neutrals; within each pair the two steps are separated by
# LIGHTNESS, not hue alone, since a same-hue pair distinguished only by saturation
# collapses under red-green colour-vision deficiency. Every pair that co-occurs in one
# chart was checked for separation (OKLab distance, Machado CVD simulation).
PHOENIX_COLOR = "#2A6FB5"   # dataset identity: Phoenix-2014T
CSL_COLOR     = "#E07B25"   # dataset identity: CSL-Daily
PHOENIX_TINT  = "#EDF3FA"   # faint panel wash behind Phoenix panels
CSL_TINT      = "#FDF3E8"   # faint panel wash behind CSL-Daily panels
PHOENIX_CMAP  = "Blues"     # sequential ramp for Phoenix heat rows
CSL_CMAP      = "Oranges"   # sequential ramp for CSL-Daily heat rows

CONTENT_COLOR  = "#8A2D7A"  # deep purple: content words
FUNCTION_COLOR = "#BD97DA"  # light violet: function words
# Column washes behind the gloss/text bars separate the content POS from the
# function POS by VALUE, not hue: a neutral darkening vs lightening of the darkgrid
# panel. A coloured wash here would be a third hue competing with the bars in front
# of it and the C|F strip below, and the group identity is already stated explicitly
# by that strip; the wash only needs to group the columns visually.
CONTENT_TINT  = "#5A5A66"   # darkens the panel under content-POS columns
FUNCTION_TINT = "#FFFFFF"   # lightens it under function-POS columns
GLOSS_COLOR    = "#D6C49A"  # soft beige: gloss (input) tokens
TEXT_COLOR     = "#E0998B"  # salmon pink: spoken-language (output) tokens

DATASET_COLORS = {"phoenix": PHOENIX_COLOR, "csl": CSL_COLOR, "csldaily": CSL_COLOR}
DATASET_TINTS  = {"phoenix": PHOENIX_TINT,  "csl": CSL_TINT,  "csldaily": CSL_TINT}
DATASET_CMAPS  = {"phoenix": PHOENIX_CMAP,  "csl": CSL_CMAP,  "csldaily": CSL_CMAP}


# ── Per-model categorical palette (one model = one colour) ────────────────────
# Used where the SYSTEM is the category and the dataset is carried by something else
# (e.g. the panel wash in the run-to-run stability figure). Fixed order, never
# cycled: a colour belongs to a model, not to its rank, so adding or dropping a
# system must not repaint the others.
#
# These are the Okabe-Ito steps, designed for colour-vision deficiency. Measured on
# the tinted panel washes below (OKLab ΔE x100, Machado severity-1.0 simulation,
# ALL pairs, since a reader compares any two systems, not just neighbours):
#   worst all-pairs CVD ΔE 7.6 (deutan, green vs pink) · tritan 8.5
#   worst all-pairs normal-vision ΔE 15.6 (amber vs vermillion), clearing the 15 floor
#   contrast vs wash 1.8-4.6:1
# The CVD figure sits in the 6-8 "floor" band and the two lightest steps are under
# 3:1, both of which are admissible ONLY because identity is never carried by colour
# alone here: every box is directly labelled with its model name on the x axis. Six
# hues cannot clear 3:1 against a light surface and stay mutually separable, which is
# why the labels are load-bearing rather than decorative.
MODEL_COLORS: dict[str, str] = {
    "SingleStream": "#0072B2",  # blue
    "CiCo": "#D55E00",       # vermillion
    "FLA-LLM": "#009E73",    # bluish green
    "SignCL": "#CC79A7",     # pink
    "GFSLT-VLP": "#E69F00",  # amber
    "C2RL": "#56B4E9",       # sky
}

# Panel washes for the per-model figures: the dataset identity hues taken to roughly
# the lightness of the seaborn "darkgrid" panel (#EAEAF2, L 0.94), so a panel reads as
# a tinted version of the grid style the other figures use rather than as a pale tint.
PHOENIX_PANEL = "#DCE4F0"
CSL_PANEL     = "#F0E2D2"


def dataset_key(name: str) -> str:
    """Normalise a dataset name to the palette keys ('phoenix' / 'csl')."""
    n = (name or "").lower()
    return "phoenix" if "phoenix" in n or n in ("p14t", "phoenix2014t") else "csl"
