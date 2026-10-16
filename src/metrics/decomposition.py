from __future__ import annotations

# -----------------------------------------------------------------------------
# decomposition.py: what does each metric actually correlate with?
#
# The mechanism half of the metric-behaviour study (2020-2024, MQM-labelled). The
# history experiment (metric_agreement_history.py) measures how much BLEU-4 and QA
# agree; this measures WHY they diverge, against typed expert human labels.
#
# The central claim is a DISSOCIATION, not a horse race:
#     QA tracks CONTENT error (mistranslation, omission) and is ~blind to surface form;
#     BLEU-4 tracks SURFACE error (punctuation, grammar, style) more than content.
# Correlating either metric against TOTAL MQM tests neither claim, because total MQM is
# dominated by fluency and style mass -- which is why the total-MQM comparison is the
# weakest result available here and is reported but never headlined.
#
# THE SHARP TEST (the 2x2). The QA metric's failures split into two kinds that carry
# different information (see agreement.outcome_shares):
#     ABSENT  the LLM answered `not stated`     -> the fact was DROPPED
#     WRONG   the LLM picked another content    -> the fact was CHANGED
# and MQM independently labels exactly those two error types:
#     omission        the translation dropped source content
#     mistranslation  the translation rendered source content incorrectly
# So there is a predicted DIAGONAL: absent-rate should track `omission` and wrong-rate
# should track `mistranslation`, each more strongly than it tracks the other. That is a
# far more specific and falsifiable prediction than "QA correlates with MQM", and it
# holds the metric to a mechanism rather than to an aggregate.
#
# SIGN CONVENTION. MQM sub-scores are <= 0 (0 = flawless, more negative = worse). They
# are converted to SEVERITY = |score| here so that a POSITIVE correlation always means
# "the metric agrees with the humans", for every column, in both directions. Metric
# columns are likewise oriented as error rates: bleu_err = 100 - BLEU-4, qa_err = 1 - QA.
# -----------------------------------------------------------------------------

import collections
import statistics
from typing import Dict, Iterable, List, Optional, Sequence

from metrics import correlations  # type: ignore[import-not-found]

# MQM columns correlated against, in report order. 'content' and 'surface' are the
# coarse buckets; the rest are leaves (see mqm_judgments.LEAVES).
MQM_COLUMNS = ("total", "content", "surface", "mistranslation", "omission",
               "terminology")

# Metric columns, oriented as ERROR magnitudes so all correlations read positive-good.
METRIC_COLUMNS = ("bleu_err", "qa_err", "absent", "wrong")


def build_joined(rows: Iterable[Dict], mqm_by_key: Dict, ) -> List[Dict]:
    """Join per-(system, segment) metric rows to their MQM decomposition.

    rows        system_scoring output: {system, seg_id, bleu4, qa, n_questions,
                n_correct, n_not_stated}
    mqm_by_key  (system, seg_id) -> MQMInstance

    Emits one record per joined instance carrying both metric error rates and MQM
    severities. Instances without an MQM label are dropped (the history experiment samples segments
    the MQM campaign may not have rated for every system).
    """
    out: List[Dict] = []
    for r in rows:
        inst = mqm_by_key.get((r["system"], r["seg_id"]))
        if inst is None or r.get("qa") is None or not r["n_questions"]:
            continue
        nq = r["n_questions"]
        absent = r.get("n_not_stated", 0) / nq
        wrong = (nq - r["n_correct"] - r.get("n_not_stated", 0)) / nq
        leaves = inst.leaves or {}
        buckets = inst.buckets or {}
        out.append({
            "system": r["system"],
            "seg_id": r["seg_id"],
            "system_class": inst.system_class,
            # metric side, as error magnitudes
            "bleu4": r["bleu4"],
            "qa": r["qa"],
            "bleu_err": round(100.0 - r["bleu4"], 4),
            "qa_err": round(1.0 - r["qa"], 4),
            "absent": round(absent, 4),
            "wrong": round(wrong, 4),
            # human side, as severities (>= 0, larger = worse)
            "total": abs(inst.mqm_total),
            "content": abs(buckets.get("content", 0.0)),
            "surface": abs(buckets.get("surface", 0.0)),
            "terminology": abs(buckets.get("terminology", 0.0)),
            "mistranslation": abs(leaves.get("mistranslation", 0.0)),
            "omission": abs(leaves.get("omission", 0.0)),
        })
    return out


def _corr_grid(joined: Sequence[Dict], metric_cols=METRIC_COLUMNS,
               mqm_cols=MQM_COLUMNS) -> Dict[str, Dict[str, Dict]]:
    """metric -> mqm column -> correlations(). Positive = metric agrees with humans."""
    grid: Dict[str, Dict[str, Dict]] = {}
    for m in metric_cols:
        grid[m] = {}
        xs = [r[m] for r in joined]
        for c in mqm_cols:
            grid[m][c] = correlations(xs, [r[c] for r in joined])
    return grid


def _system_level(joined: Sequence[Dict], metric_cols=METRIC_COLUMNS,
                  mqm_cols=MQM_COLUMNS) -> Dict:
    """Same grid over per-system means. SMALL-n (7-19 systems): standard errors are
    roughly +-0.25 on Kendall tau, so per-dataset values here are indicative only and
    must not be headlined. Reported for completeness and for pooling."""
    by_sys: Dict[str, List[Dict]] = collections.defaultdict(list)
    for r in joined:
        by_sys[r["system"]].append(r)
    means = []
    for s, rs in by_sys.items():
        m = {"system": s, "n": len(rs), "system_class": rs[0]["system_class"]}
        for c in list(metric_cols) + list(mqm_cols):
            m[c] = statistics.mean(r[c] for r in rs)
        means.append(m)
    if len(means) < 3:
        return {"n_systems": len(means), "note": "too few systems to correlate"}
    return {"n_systems": len(means),
            "grid": _corr_grid(means, metric_cols, mqm_cols),
            "system_table": sorted(means, key=lambda d: d["total"])}


def diagonal_test(joined: Sequence[Dict], level: str = "segment") -> Dict:
    """The 2x2: does `absent` track OMISSION and `wrong` track MISTRANSLATION?

    Reports the four Spearman correlations plus, for each metric-side rate, whether its
    matched human error type beats the mismatched one. `diagonal_holds` is True only if
    BOTH rows prefer their matched column -- the strong form of the prediction.
    """
    if level == "system":
        by_sys: Dict[str, List[Dict]] = collections.defaultdict(list)
        for r in joined:
            by_sys[r["system"]].append(r)
        pts = [{k: statistics.mean(r[k] for r in rs)
                for k in ("absent", "wrong", "omission", "mistranslation")}
               for rs in by_sys.values()]
    else:
        pts = list(joined)
    if len(pts) < 3:
        return {"n": len(pts), "note": "too few points"}

    def rho(a: str, b: str) -> Optional[float]:
        return correlations([p[a] for p in pts], [p[b] for p in pts]).get("spearman")

    aa, am = rho("absent", "omission"), rho("absent", "mistranslation")
    wm, wa = rho("wrong", "mistranslation"), rho("wrong", "omission")
    row_a = None if (aa is None or am is None) else aa > am
    row_w = None if (wm is None or wa is None) else wm > wa
    return {
        "n": len(pts), "level": level,
        "absent_vs_omission": aa, "absent_vs_mistranslation": am,
        "wrong_vs_mistranslation": wm, "wrong_vs_omission": wa,
        "absent_prefers_omission": row_a,
        "wrong_prefers_mistranslation": row_w,
        "diagonal_holds": bool(row_a and row_w) if (row_a is not None and row_w is not None) else None,
    }


def group_means(joined: Sequence[Dict]) -> Dict[str, Dict]:
    """Mean MQM severity, BLEU-4 and QA per system class.

    This is the MT-vs-human-reference contrast: expert MQM rates the human references
    BEST (lowest severity) while BLEU frequently ranks them WORST, because an
    independent human rendering diverges lexically from whichever rendering was
    designated the reference. QA should stay flat. Kept as a separate view because it is
    the clearest single statement of the reference-divergence pathology.
    """
    by_class: Dict[str, List[Dict]] = collections.defaultdict(list)
    for r in joined:
        by_class[r["system_class"]].append(r)
    out: Dict[str, Dict] = {}
    for k, rs in sorted(by_class.items()):
        out[k] = {
            "n_instances": len(rs),
            "n_systems": len({r["system"] for r in rs}),
            "mqm_total": round(statistics.mean(r["total"] for r in rs), 4),
            "mqm_content": round(statistics.mean(r["content"] for r in rs), 4),
            "mqm_surface": round(statistics.mean(r["surface"] for r in rs), 4),
            "bleu4": round(statistics.mean(r["bleu4"] for r in rs), 4),
            "qa": round(statistics.mean(r["qa"] for r in rs), 4),
            "absent": round(statistics.mean(r["absent"] for r in rs), 4),
            "wrong": round(statistics.mean(r["wrong"] for r in rs), 4),
        }
    return out


def decomposition_alignment(rows: Iterable[Dict], mqm_by_key: Dict,
                            mt_only: bool = True) -> Dict:
    """Full decomposition report for one MQM dataset.

    mt_only: restrict the correlation grids to genuine MT systems. Human references are
    excluded from the grids by default because their error profile is different by
    construction and they are only 1-4 systems, but they are ALWAYS retained in
    `group_means`, which is the view that exists to show them.
    """
    joined = build_joined(rows, mqm_by_key)
    if not joined:
        return {"n_instances": 0}
    grid_rows = [r for r in joined if r["system_class"] == "mt"] if mt_only else joined
    return {
        "n_instances": len(joined),
        "n_instances_grid": len(grid_rows),
        "n_systems": len({r["system"] for r in grid_rows}),
        "n_segments": len({r["seg_id"] for r in grid_rows}),
        "segment": _corr_grid(grid_rows),
        "system": _system_level(grid_rows),
        "diagonal_segment": diagonal_test(grid_rows, "segment"),
        "diagonal_system": diagonal_test(grid_rows, "system"),
        "group_means": group_means(joined),
        # Persisted so the analysis can be redone WITHOUT re-running the LLM:
        # pooling across datasets, restricting to instances that actually carry the
        # error type in question, and sparsity diagnostics all need per-instance data.
        # Summary statistics alone cannot answer whether a weak correlation is a real
        # null or simply an under-powered one.
        "joined": joined,
    }
