#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# human_concordance_history.py: per-campaign aggregation of the WMT concordance
# results (human_concordance.py), shared by human_concordance_lowbleu.py (Fig. wmt).
#
# aggregate() collapses the per-test-set rows to one row per CAMPAIGN, averaging over
# the language pairs that campaign covers (n_pairs records how many, from 1 to 4). The
# bar quantity is the Kendall tau-like concordance on the MATCHED subset, the
# preferences BOTH metrics resolve, the only comparison that does not advantage one
# metric's granularity over the other's (see wmt_human_rankings.paired_concordance).
#
# The three label regimes supply a different KIND of gold, so a step across a regime
# boundary is a change of measuring instrument, not a time series:
#   RR    2011-2016  annotators ranked up to 5 outputs; ordinal, no scale
#   daRR  2017-2019  0-100 DA, converted by WMT at a >= 25 point margin
#   MQM   2020-2024  typed error spans -> severities, reduced to preferences BY US
# -----------------------------------------------------------------------------

import math
from collections import OrderedDict
from typing import List, Optional, Sequence, Tuple

import numpy as np

REGIME_BAND = {
    "RR":   ("RR 2011–2016\nranked 5-way (ordinal)", "#EAEAF2"),
    "daRR": ("daRR 2017–2019\nDA, ≥25pt margin", "#DCE4EC"),
    "MQM":  ("MQM 2020–2024\ntyped spans (derived)", "#E6E0EF"),
}
REGIME_SEQ = ("RR", "daRR", "MQM")


def campaign_of(key: str) -> str:
    """`newstest2013.en-ru` -> `newstest2013`; `ted.en-de` -> `ted`."""
    return key.partition(".")[0]


# The dataset keys use short campaign tokens (`wmt22`), but the releases have real
# names and they are not all "newstest": WMT renamed the news task to `generalMT` in
# 2022, and `ted` is a separate prepared-speech campaign that shares 2021 with wmt21.
# Displaying the actual dataset name rather than a bare year keeps those distinct and
# makes each bar traceable to the file it came from.
CAMPAIGN_NAMES = {
    "wmt20": "newstest2020", "wmt21": "newstest2021", "ted": "TED (speech)",
    "wmt22": "generalMT2022", "wmt23": "generalMT2023", "wmt24": "generalMT2024",
}


def campaign_label(campaign: str, year: int) -> str:
    """Display name for a campaign, e.g. `wmt22` -> `generalMT2022`."""
    return CAMPAIGN_NAMES.get(campaign, campaign)


def _pooled(means: Sequence[float], sds: Sequence[float],
            ns: Sequence[int]) -> Tuple[Optional[float], Optional[float]]:
    """Instance-weighted mean and pooled SD from per-dataset (mean, sd, n).

    The pooled variance adds the spread BETWEEN language-pair means to the within-pair
    spread. Averaging the SDs instead would understate it whenever the pairs sit at
    different QA levels, which they do (en-es ~0.92 vs ja-zh ~0.81 in 2024).
    """
    tot = sum(ns)
    if not tot:
        return None, None
    mu = sum(m * n for m, n in zip(means, ns)) / tot
    var = sum(n * (s * s + (m - mu) ** 2) for m, s, n in zip(means, sds, ns)) / tot
    return mu, math.sqrt(max(var, 0.0))


def _bar(r: dict, metric: str, level: str) -> Optional[float]:
    """The quantity plotted as a bar, for either level.

    segment: Kendall tau-like concordance on the MATCHED subset (the pairs both metrics
             resolve) -- the only segment-level statistic the pre-2020 gold supports.
    system:  Kendall tau-b between each system's mean metric and its human win-rate.
             Both sides are scalars there, so this is an ordinary tau, and it runs much
             higher than the segment number because averaging over ~250 segments removes
             most of the per-segment noise. The two levels are NOT comparable in height.
    """
    if level == "system":
        return ((r.get("system") or {}).get(metric) or {}).get("kendall")
    return r["matched"]["a" if metric == "bleu" else "b"]


def aggregate(rows: List[dict], level: str = "segment") -> List[dict]:
    """Collapse per-test-set rows to one row per campaign, averaging over pairs."""
    groups: "OrderedDict[str, List[dict]]" = OrderedDict()
    for r in rows:
        groups.setdefault(campaign_of(r["key"]), []).append(r)

    out: List[dict] = []
    for campaign, rs in groups.items():
        bleu = [_bar(r, "bleu", level) for r in rs]
        qa = [_bar(r, "qa", level) for r in rs]
        bleu = [v for v in bleu if v is not None]
        qa = [v for v in qa if v is not None]
        pc = [r["matched"]["coverage"] for r in rs
              if r["matched"]["coverage"] is not None]
        accs = [a for a in (r.get("qa_accuracy") or {} for r in rs)
                if a.get("mean") is not None]
        acc_mu, acc_sd = _pooled([a["mean"] for a in accs],
                                 [a.get("sd") or 0.0 for a in accs],
                                 [a.get("n") or 0 for a in accs])
        year = min(r["year"] for r in rs)
        out.append({
            "campaign": campaign,
            "label": campaign_label(campaign, year),
            "year": year,
            "regime": rs[0]["regime"],
            "n_pairs": len(rs),
            "pairs": sorted(r["pair"] for r in rs),
            "bleu": float(np.mean(bleu)) if bleu else None,
            "bleu_sd": float(np.std(bleu, ddof=1)) if len(bleu) > 1 else None,
            "qa": float(np.mean(qa)) if qa else None,
            "qa_sd": float(np.std(qa, ddof=1)) if len(qa) > 1 else None,
            "pair_coverage": 100.0 * float(np.mean(pc)) if pc else None,
            "qa_acc": 100.0 * acc_mu if acc_mu is not None else None,
            "qa_acc_sd": 100.0 * acc_sd if acc_sd is not None else None,
            "n_prefs": sum(r["n_prefs_usable"] for r in rs),
        })
    return out
