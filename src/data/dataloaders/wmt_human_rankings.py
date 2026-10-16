from __future__ import annotations

# -----------------------------------------------------------------------------
# wmt_human_rankings.py: the pre-MQM human preference sets (RR 2011-2016,
# daRR 2017-2019), plus the MQM-era preferences we DERIVE for comparability.
#
# Built by src/data/fetch/fetch_wmt_human_rankings.py. See that module's header for
# what each protocol actually collected and what is dropped.
#
# THE ONE STATISTIC THIS DATA SUPPORTS. RR and daRR record only "on segment s, system
# a beat system b". There is no per-segment scalar anywhere in 2011-2019, so Pearson
# and Spearman are undefined and the only coefficient available is WMT's Kendall
# tau-like concordance:
#
#     tau = (concordant - discordant) / (concordant + discordant)
#
# TWO TIE CONVENTIONS, and the choice is not cosmetic:
#   TIES_DISCORDANT  the official WMT17-19 rule (their combine-scores-seg-RR.py does
#                    `if score1 > score2: conc += 1 else: disc += 1`, so a metric that
#                    ties is PENALISED exactly as if it had ranked backwards).
#   TIES_EXCLUDED    drop tied pairs from both counts (the pre-2017 RR convention, and
#                    what the repo's existing `pair%` column uses).
# These are NOT interchangeable between our two metrics. QA on 10 questions takes ~11
# distinct values, so it ties often; sentence BLEU-4 is near-continuous and ties rarely.
# Under TIES_DISCORDANT that granularity gap alone moves tau, independently of whether
# either metric ranks correctly. Both are therefore always computed and reported
# together, with the tie rate beside them.
# -----------------------------------------------------------------------------

import collections
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

REGIME_RR = "RR"
REGIME_DARR = "daRR"
REGIME_MQM = "MQM"

# Ordered oldest-first; drives the background banding in the history figure.
REGIME_ORDER = (REGIME_RR, REGIME_DARR, REGIME_MQM)
REGIME_LABELS = {
    REGIME_RR: "RR  (ranked 5-way, ordinal)",
    REGIME_DARR: "daRR  (DA ≥ 25pt margin)",
    REGIME_MQM: "MQM  (typed spans, derived)",
}
REGIME_YEARS = {REGIME_RR: (2011, 2016), REGIME_DARR: (2017, 2019),
                REGIME_MQM: (2020, 2024)}

TIES_DISCORDANT = "ties_discordant"
TIES_EXCLUDED = "ties_excluded"
# Head-to-head on the pairs BOTH metrics resolve -- see paired_concordance().
TIES_MATCHED = "ties_matched"

# VALIDATION. This implementation reproduces WMT's own published statistic. Scoring
# our BLEU-4 against the WMT18 en-de daRR set on the IDENTICAL preference subset used
# here (n=1670, after intersecting our 250-segment sample and our scored systems):
#     WMT official sentBLEU  tau = +0.6527   (results/out/RR-newstest2018-ende-seg-
#                                             nohy-agree.csv, ties-as-discordant)
#     ours       BLEU-4      tau = +0.6503
# a 0.0024 gap, attributable to sacrebleu's sentence-BLEU smoothing differing from
# Moses sentBLEU. Over ALL segments the official figure is +0.6197 (n=19711); the rest
# of that difference is the 250-segment sample, not the estimator.
VALIDATION = {
    "testset": "newstest2018.en-de", "n_preferences": 1670,
    "wmt_official_sentbleu": 0.6527, "ours_bleu4": 0.6503,
    "wmt_official_all_segments": 0.6197, "n_all_segments": 19711,
    "source": "wmt18-metrics-task-package/results/out/"
              "RR-newstest2018-ende-seg-nohy-agree.csv",
}


@dataclass
class Preference:
    """One human judgment: on `seg`, `better` was ranked above `worse`."""
    year: int
    pair: str
    seg: int
    better: str
    worse: str
    regime: str


def load_preferences(path: Path) -> List[Preference]:
    """Read the normalised preferences.jsonl written by the fetcher."""
    out: List[Preference] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(Preference(d["year"], d["pair"], d["seg"],
                                  d["better"], d["worse"], d["regime"]))
    return out


def index_by_testset(prefs: Iterable[Preference]) -> Dict[Tuple[int, str], List[Preference]]:
    """(year, pair) -> preferences, the key the archive test sets are named by."""
    idx: Dict[Tuple[int, str], List[Preference]] = defaultdict(list)
    for p in prefs:
        idx[(p.year, p.pair)].append(p)
    return idx


def derive_mqm_preferences(rows: Sequence[dict], year: int, pair: str,
                           margin: float = 1.0,
                           severity_key: str = "total") -> List[Preference]:
    """Turn MQM severities into the same preference primitive, for comparability.

    For every segment, every unordered system pair whose MQM severity differs by at
    least `margin` yields one preference (lower severity = better).

    THIS IS OUR CONSTRUCTION, NOT A COLLECTED JUDGMENT, and the history figure bands
    it separately for that reason. `margin` is the analogue of daRR's >= 25-point
    rule: WMT only emitted a preference when two DA scores were far enough apart to
    be trusted, and doing the same here keeps the MQM bars from being dominated by
    pairs that differ by a single discounted punctuation minor. The default 1.0 is
    one whole minor error under WEIGHTS_FLAT.

    Note this makes the MQM-era tau NOT strictly comparable in absolute value to the
    daRR-era tau: a >= 25/100 adequacy gap is a much coarser filter than >= 1 MQM
    point, so daRR keeps only clearly-separable pairs and its tau is inflated
    relative to a margin-1 MQM set. Compare WITHIN a regime band, not across.
    """
    by_seg: Dict[int, List[dict]] = defaultdict(list)
    for r in rows:
        by_seg[r["seg_id"]].append(r)
    out: List[Preference] = []
    for seg, rs in by_seg.items():
        for a, b in combinations(rs, 2):
            sa, sb = a[severity_key], b[severity_key]
            if abs(sa - sb) < margin:
                continue
            # severity is an error magnitude: SMALLER is better
            better, worse = (a, b) if sa < sb else (b, a)
            out.append(Preference(year, pair, seg, better["system"],
                                  worse["system"], REGIME_MQM))
    return out


def concordance(prefs: Sequence[Preference],
                scores: Dict[Tuple[str, int], float]) -> dict:
    """Kendall tau-like concordance of one metric against a human preference set.

    `scores` maps (system, seg) -> metric value where HIGHER = better quality (pass
    BLEU-4 and the QA rate directly, not their error forms).

    Returns both tie conventions plus the counts, so neither can be quoted without
    the other being available. Preferences naming a (system, seg) the metric does not
    score are counted in `n_unscored` and excluded -- silently dropping them would
    make a metric with patchy coverage look better than one with full coverage.
    """
    conc = disc = tie = unscored = 0
    for p in prefs:
        a = scores.get((p.better, p.seg))
        b = scores.get((p.worse, p.seg))
        if a is None or b is None:
            unscored += 1
            continue
        if a > b:
            conc += 1
        elif a < b:
            disc += 1
        else:
            tie += 1

    decided = conc + disc
    total = decided + tie
    return {
        "n_preferences": len(prefs),
        "n_unscored": unscored,
        "n_concordant": conc,
        "n_discordant": disc,
        "n_tied": tie,
        "tie_rate": round(tie / total, 4) if total else None,
        # official WMT17-19: a metric tie counts against the metric
        TIES_DISCORDANT: (round((conc - (disc + tie)) / total, 4) if total else None),
        # pre-2017 RR convention: tied pairs leave the sample
        TIES_EXCLUDED: (round((conc - disc) / decided, 4) if decided else None),
        "n_scored": total,
        "n_decided": decided,
    }


def system_scores_from_preferences(prefs: Sequence[Preference]) -> Dict[str, float]:
    """Per-system human score from a preference set: (wins - losses) / (wins + losses).

    This is the statistic WMT itself used to rank systems from relative rankings before
    it moved to TrueSkill -- a system's share of the comparisons it won, rescaled to
    [-1, +1]. It is the natural system-level reduction of a preference set and needs no
    scalar gold, so it works identically in all three label regimes.

    Caveat inherited from the design: the comparisons are not balanced. Annotators did
    not see every system pair equally often, so a system judged mostly against strong
    opponents is penalised relative to one judged against weak ones. With 7-35 systems
    per test set this is noise, not bias, but it is why the system-level numbers carry
    wide error bars.
    """
    wins: Dict[str, int] = collections.Counter()
    losses: Dict[str, int] = collections.Counter()
    for p in prefs:
        wins[p.better] += 1
        losses[p.worse] += 1
    out: Dict[str, float] = {}
    for s in set(wins) | set(losses):
        n = wins[s] + losses[s]
        if n:
            out[s] = (wins[s] - losses[s]) / n
    return out


def system_level(prefs: Sequence[Preference],
                 scores: Dict[Tuple[str, int], float],
                 min_systems: int = 4) -> dict:
    """Metric-vs-human agreement over SYSTEMS rather than segments.

    Unlike the segment level, both sides are scalars here -- the human side is the
    win-rate above, the metric side is each system's mean score -- so Pearson, Spearman
    AND Kendall are all defined, which they are not for segment-level RR/daRR. Higher =
    the metric orders systems the way the annotators did.

    n is the number of systems, typically 7-35, so these are small-sample estimates:
    the SE on Kendall tau is roughly 0.4 at n=8 and 0.15 at n=30. Treat them as
    indicative and never rank test sets by them.
    """
    human = system_scores_from_preferences(prefs)
    per_sys: Dict[str, List[float]] = collections.defaultdict(list)
    for (name, _seg), v in scores.items():
        per_sys[name].append(v)
    common = sorted(set(human) & set(per_sys))
    if len(common) < min_systems:
        return {"n_systems": len(common), "pearson": None, "spearman": None,
                "kendall": None, "insufficient": True}
    h = [human[s] for s in common]
    m = [statistics.mean(per_sys[s]) for s in common]
    if len(set(h)) < 2 or len(set(m)) < 2:
        return {"n_systems": len(common), "pearson": None, "spearman": None,
                "kendall": None, "degenerate": True}
    from scipy import stats as _st                      # local: keeps import cost off
    return {                                            # the segment-level path
        "n_systems": len(common),
        "pearson": round(float(_st.pearsonr(m, h)[0]), 4),
        "spearman": round(float(_st.spearmanr(m, h)[0]), 4),
        "kendall": round(float(_st.kendalltau(m, h, variant="b")[0]), 4),
        "human_scores": {s: round(human[s], 4) for s in common},
        "metric_means": {s: round(statistics.mean(per_sys[s]), 4) for s in common},
    }


def paired_concordance(prefs: Sequence[Preference],
                       scores_a: Dict[Tuple[str, int], float],
                       scores_b: Dict[Tuple[str, int], float]) -> dict:
    """Head-to-head tau for two metrics on the pairs BOTH of them resolve.

    Neither single-metric convention is a fair comparison when the two metrics differ
    in granularity:
      * TIES_DISCORDANT punishes the coarser metric for declining to rank, which is
        not the same failure as ranking backwards.
      * TIES_EXCLUDED lets each metric pick its own subsample. That flatters the
        coarser one: QA only separates two systems when the content gap is large, and
        those are precisely the easy pairs, so its tau is computed on a self-selected
        easier set than BLEU's.
    Restricting BOTH to the pairs where NEITHER ties removes that asymmetry. It is a
    conditional statistic -- it says nothing about the pairs QA cannot separate, and
    `coverage` reports how much of the preference set survives -- but within that set
    the two numbers are measuring the same thing on the same items.
    """
    ca = da = cb = db = n = 0
    for p in prefs:
        a1, a2 = scores_a.get((p.better, p.seg)), scores_a.get((p.worse, p.seg))
        b1, b2 = scores_b.get((p.better, p.seg)), scores_b.get((p.worse, p.seg))
        if a1 is None or a2 is None or b1 is None or b2 is None:
            continue
        if a1 == a2 or b1 == b2:          # either metric abstains -> drop the pair
            continue
        n += 1
        ca, da = (ca + 1, da) if a1 > a2 else (ca, da + 1)
        cb, db = (cb + 1, db) if b1 > b2 else (cb, db + 1)
    return {
        "n_matched": n,
        "coverage": round(n / len(prefs), 4) if prefs else None,
        "a": round((ca - da) / n, 4) if n else None,
        "b": round((cb - db) / n, 4) if n else None,
    }
