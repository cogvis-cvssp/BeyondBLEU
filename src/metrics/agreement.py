from __future__ import annotations

# -----------------------------------------------------------------------------
# agreement.py: how much do BLEU-4 and the QA metric AGREE with each other?
#
# This is the label-free half of the metric-behaviour study. It needs no human
# judgments at all -- only a reference and several system outputs -- which is why it
# reaches back to 2011, a decade before MQM exists.
#
# The reasoning: BLEU-4 is only defensible as a translation metric to the extent that
# surface overlap PROXIES content transfer. Where the two metrics agree, that proxy is
# holding; where they diverge, BLEU is responding to something QA does not consider
# content. So agreement is not a validation of either metric -- it measures how much of
# BLEU's verdict is attributable to content at all. The prediction is that agreement
# is HIGH where errors are gross content failures (both metrics see them) and COLLAPSES
# where errors are surface-only (only BLEU moves), which the MQM error decomposition
# (decomposition.py) then tests directly on the 2020-2024 subset.
#
# Three levels, because they answer different questions:
#   SEGMENT   over all (system, segment) instances -- do the metrics rank individual
#             translations alike? Thousands of points, so this is the robust one.
#   SYSTEM    over per-system means -- do they rank SYSTEMS alike? This is the decision
#             a shared task actually makes. Small n (7-35 systems), so noisy per set.
#   PAIRWISE  per segment, over every ordered pair of systems: how often do the two
#             metrics agree on which of two translations is better? Ties are reported
#             separately rather than counted as agreement, since BLEU-4 ties heavily on
#             short segments and counting those as agreement inflates the statistic.
# -----------------------------------------------------------------------------

import collections
import itertools
import statistics
from typing import Dict, Iterable, List, Optional, Sequence

from metrics import correlations  # type: ignore[import-not-found]


def _safe_mean(xs: Sequence[float]) -> Optional[float]:
    return round(statistics.mean(xs), 4) if xs else None


# --- the three answer outcomes -----------------------------------------------
# Questions are generated from the REFERENCE, so the gold answer is always a content
# option -- never `not stated`. When the same question is put to a CANDIDATE, three
# things can happen, and collapsing the last two into a single "miss" throws away the
# distinction the whole study is about:
#
#   PRESERVED  the LLM picks gold               -> the fact survived translation
#   ABSENT     the LLM picks `not stated`       -> the fact is GONE. An honest miss, and
#              a direct per-instance OMISSION signal.
#   WRONG      the LLM picks a different        -> the candidate asserts something else.
#              content option                      A SUBSTITUTION / MISTRANSLATION signal
#                                                  (or, less often, LLM error).
#
# The three shares sum to 1. They are the metric-side analogue of the MQM `omission` and
# `mistranslation` leaves, which makes them directly correlatable against typed human
# labels in the decomposition experiment -- a much sharper test than total QA against
# total MQM. The floor control is what licenses reading `not stated` as absence rather
# than LLM timidity: on mismatched hypotheses the LLM picks it 97% of the time,
# so it does track content availability rather than reflecting a blanket reluctance.
#
# NOT_STATED_INDEX must match the answering prompt's sentinel slot (6-option MCQ).
NOT_STATED_INDEX = 5


def outcome_shares(rows: Iterable[Dict]) -> Dict:
    """Micro-averaged PRESERVED / ABSENT / WRONG shares over questions.

    Micro (question-weighted), not macro over instances, so segments carrying more
    admitted questions count proportionally -- consistent with how `qa` is aggregated
    per instance before averaging.
    """
    rows = list(rows)
    n_q = sum(r["n_questions"] for r in rows)
    if not n_q:
        return {"n_questions": 0, "preserved": None, "absent": None, "wrong": None}
    n_ok = sum(r["n_correct"] for r in rows)
    n_ns = sum(r.get("n_not_stated", 0) for r in rows)
    n_wrong = n_q - n_ok - n_ns
    return {
        "n_questions": n_q,
        "preserved": round(n_ok / n_q, 4),
        "absent": round(n_ns / n_q, 4),
        "wrong": round(n_wrong / n_q, 4),
        # Of the failures only, how many were honest absences rather than substitutions?
        # High = the candidate DROPPED content; low = it CHANGED content.
        "absent_share_of_failures": round(n_ns / (n_q - n_ok), 4) if n_q > n_ok else None,
    }


def pairwise_agreement(rows: Iterable[Dict], min_delta_bleu: float = 0.0,
                       min_delta_qa: float = 0.0) -> Dict:
    """Per-segment pairwise ranking agreement between BLEU-4 and QA.

    For each segment and each unordered pair of systems present on it, compare the sign
    of (BLEU_a - BLEU_b) against the sign of (QA_a - QA_b).

    Thresholds: a comparison counts as decided only if BOTH metrics separate the pair by
    more than their respective minimum delta. This matters because QA on <=10 questions
    is coarsely quantised and BLEU-4 ties on short segments; without a threshold the
    statistic is dominated by near-ties whose ordering is arbitrary.

    Returns counts plus:
      agreement       decided-and-concordant / decided
      discordant_rate decided-and-opposite / decided
      tie_rate        share of all comparisons where either metric could not decide
    """
    by_seg: Dict[int, List[Dict]] = collections.defaultdict(list)
    for r in rows:
        by_seg[r["seg_id"]].append(r)

    concordant = discordant = decided = total = 0
    for _, group in by_seg.items():
        for a, b in itertools.combinations(group, 2):
            total += 1
            db = a["bleu4"] - b["bleu4"]
            dq = a["qa"] - b["qa"]
            if abs(db) <= min_delta_bleu or abs(dq) <= min_delta_qa:
                continue
            decided += 1
            if (db > 0) == (dq > 0):
                concordant += 1
            else:
                discordant += 1
    return {
        "n_comparisons": total,
        "n_decided": decided,
        "n_concordant": concordant,
        "n_discordant": discordant,
        "agreement": round(concordant / decided, 4) if decided else None,
        "discordant_rate": round(discordant / decided, 4) if decided else None,
        "tie_rate": round((total - decided) / total, 4) if total else None,
    }


def system_means(rows: Iterable[Dict]) -> List[Dict]:
    """Per-system mean BLEU-4 and QA, plus segment count. Sorted by QA descending."""
    by_sys: Dict[str, List[Dict]] = collections.defaultdict(list)
    for r in rows:
        by_sys[r["system"]].append(r)
    out = [{"system": s,
            "n_segments": len(rs),
            "bleu4": round(statistics.mean(x["bleu4"] for x in rs), 4),
            "qa": round(statistics.mean(x["qa"] for x in rs), 4),
            "n_questions": sum(x["n_questions"] for x in rs)}
           for s, rs in by_sys.items()]
    out.sort(key=lambda d: -d["qa"])
    return out


def metric_agreement(rows: List[Dict], min_delta_bleu: float = 1.0,
                     min_delta_qa: float = 0.05,
                     artefacts: Optional[Dict[str, List[str]]] = None) -> Dict:
    """Full BLEU-vs-QA agreement report for one test set.

    `rows` are system_scoring.run_system_scoring output (one per system x segment).
    Correlations are between the two METRICS, not against any human label -- there is
    no gold standard involved anywhere in this function.

    artefacts: system -> submission-hygiene flags. When given, the whole report is
    additionally computed over the artefact-free subset and returned under "clean", so
    every table can show both columns. Flagged systems are never dropped from the main
    figures -- see wmt_system_outputs.detect_artefacts for why.
    """
    rows = [r for r in rows if r.get("qa") is not None]
    if not rows:
        return {"n_instances": 0}
    sysrows = system_means(rows)

    seg_corr = correlations([r["bleu4"] for r in rows], [r["qa"] for r in rows])
    sys_corr = (correlations([d["bleu4"] for d in sysrows], [d["qa"] for d in sysrows])
                if len(sysrows) >= 3 else {"n": len(sysrows), "pearson": None,
                                           "spearman": None, "kendall": None})
    return {
        "n_instances": len(rows),
        "n_systems": len(sysrows),
        "n_segments": len({r["seg_id"] for r in rows}),
        "mean_bleu4": _safe_mean([r["bleu4"] for r in rows]),
        "mean_qa": _safe_mean([r["qa"] for r in rows]),
        "mean_questions_per_seg": _safe_mean(
            [r["n_questions"] for r in rows]),
        "not_stated_rate": round(
            sum(r["n_not_stated"] for r in rows)
            / max(sum(r["n_questions"] for r in rows), 1), 4),
        # PRESERVED / ABSENT / WRONG -- see outcome_shares. `absent` is the omission
        # signal, `wrong` the substitution signal; they are reported separately because
        # the two failure modes carry different information about the translation.
        "outcomes": outcome_shares(rows),
        # spread across systems = how much room each metric has to rank at all.
        # A metric whose systems all score alike cannot discriminate, which is the
        # saturation effect the QA ceiling argument turns on.
        "bleu4_system_sd": round(statistics.pstdev([d["bleu4"] for d in sysrows]), 4)
                           if len(sysrows) > 1 else 0.0,
        "qa_system_sd": round(statistics.pstdev([d["qa"] for d in sysrows]), 4)
                        if len(sysrows) > 1 else 0.0,
        "segment": seg_corr,
        "system": sys_corr,
        "pairwise": pairwise_agreement(rows, min_delta_bleu, min_delta_qa),
        "system_table": sysrows,
        "artefacts": {s: f for s, f in (artefacts or {}).items() if f},
        "clean": _clean_subset(rows, artefacts, min_delta_bleu, min_delta_qa),
    }


def _clean_subset(rows: List[Dict], artefacts: Optional[Dict[str, List[str]]],
                  min_delta_bleu: float, min_delta_qa: float) -> Optional[Dict]:
    """The same report over artefact-free systems only, or None if nothing is flagged
    (in which case "clean" would be identical to the main figures)."""
    if not artefacts:
        return None
    flagged = {s for s, f in artefacts.items() if f}
    if not flagged:
        return None
    keep = [r for r in rows if r["system"] not in flagged]
    if len({r["system"] for r in keep}) < 3:
        return {"n_systems": len({r["system"] for r in keep}),
                "note": "too few clean systems to correlate"}
    sysrows = system_means(keep)
    return {
        "n_instances": len(keep),
        "n_systems": len(sysrows),
        "n_dropped_systems": len(flagged),
        "dropped": sorted(flagged),
        "mean_bleu4": _safe_mean([r["bleu4"] for r in keep]),
        "mean_qa": _safe_mean([r["qa"] for r in keep]),
        "outcomes": outcome_shares(keep),
        "segment": correlations([r["bleu4"] for r in keep], [r["qa"] for r in keep]),
        "system": correlations([d["bleu4"] for d in sysrows], [d["qa"] for d in sysrows]),
        "pairwise": pairwise_agreement(keep, min_delta_bleu, min_delta_qa),
    }
