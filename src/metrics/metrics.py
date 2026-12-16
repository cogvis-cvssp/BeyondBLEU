"""Central metrics module: BLEU-4 (sentence + corpus), QA accuracies, paraphrase-
invariance aggregation (within/cross spread, gap, SNR/NSR, discriminability), and
rank/linear correlations (Pearson / Spearman / Kendall tau-b) for human-alignment
(e.g. MQM) analyses. Everything metric-related for the benchmark lives here."""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

try:
    from sacrebleu.metrics import BLEU
except ImportError as exc:  # pragma: no cover
    raise ImportError("sacrebleu is required for BLEU metrics") from exc

try:
    from scipy import stats as _sp
except Exception:  # noqa: BLE001  # pragma: no cover
    _sp = None


# sentence-level BLEU needs effective_order for short segments; corpus BLEU does not.
_SENT_BLEU = BLEU(effective_order=True)
_CORPUS_BLEU = BLEU()


def sentence_bleu(hyp: str, ref: str) -> float:
    return _SENT_BLEU.sentence_score(hyp, [ref]).score


# Language-appropriate BLEU tokenizer: default '13a' mangles CJK, so use the
# built-in 'zh' segmenter for Chinese and character tokenization for ja/ko.
BLEU_TOKENIZE = {"en": "13a", "de": "13a", "fr": "13a", "es": "13a", "fi": "13a",
                 "ru": "13a", "sv": "13a", "zh": "zh", "ja": "char", "ko": "char"}


def make_sentence_bleu(tokenize: str = "13a"):
    """Return a sentence-BLEU-4 fn using a specific sacrebleu tokenizer (for fair
    scoring across languages, e.g. 'zh'/'char' for CJK)."""
    scorer = BLEU(effective_order=True, tokenize=tokenize)
    return lambda hyp, ref: scorer.sentence_score(hyp, [ref]).score


def sentence_bleu_for_lang(lang: str):
    return make_sentence_bleu(BLEU_TOKENIZE.get(lang, "13a"))


def corpus_bleu(hyps: List[str], refs: List[str]) -> float:
    if not hyps:
        return 0.0
    return _CORPUS_BLEU.corpus_score(hyps, [refs]).score


# CSL-Daily scoring: space every CJK char so the 13a tokenizer treats each as a token,
# and fold full-width punctuation to ASCII (Appendix "Reference preprocessing").
_CJK_RE = re.compile(r"([一-鿿　-〿＀-￯])")
_FW_TO_ASCII = str.maketrans({"？": "?", "，": ",", "！": "!", "：": ":", "；": ";",
                              "（": "(", "）": ")", "、": ",", "　": " "})


def char_join_cjk(text: str) -> str:
    if not text:
        return text
    return re.sub(r"\s+", " ", _CJK_RE.sub(r" \1 ", text.translate(_FW_TO_ASCII))).strip()


def slt_bleu_inputs(dataset: str, preds: List[str], refs: List[str]) -> Tuple[List[str], List[str]]:
    """Hypotheses and references as the SLT tables score them, following the original
    sltbaselines eval convention so the numbers reproduce the published baselines:
      phoenix -> append ' .' to both sides (train_slt.py:782);
      csl     -> CJK char-join both sides."""
    if dataset == "csl":
        return [char_join_cjk(p) for p in preds], [char_join_cjk(r) for r in refs]
    return [p + " ." for p in preds], [r + " ." for r in refs]


def corpus_bleu_with_ci(hyps: List[str], refs: List[str], n_bootstrap: int = 1000) -> Dict:
    """Corpus BLEU-1 and BLEU-4 with sacrebleu's 95% bootstrap CI on BLEU-4.

    The BLEU-1 and BLEU-4 CI columns of Tab. combined_results. Same scorer as
    corpus_bleu (default '13a', no lowercasing; callers pre-process as for corpus_bleu).
    The CI is sacrebleu's paired bootstrap (n_bootstrap resamples, its own fixed
    seed): the mean of the resamples +/- the 95% half-width.
    """
    if not hyps:
        return {}
    b1 = BLEU(max_ngram_order=1).corpus_score(hyps, [refs]).score
    s4 = BLEU().corpus_score(hyps, [refs], n_bootstrap=n_bootstrap)
    return {"bleu_1": b1, "bleu_4": s4.score,
            "bleu_4_ci_low": s4._mean - s4._ci, "bleu_4_ci_high": s4._mean + s4._ci}


def corpus_bleu_for_lang(lang: str):
    """Corpus-BLEU-4 fn using the language's tokenizer: the aggregation SLT papers
    report, so blind-baseline scores are comparable with published model numbers."""
    scorer = BLEU(tokenize=BLEU_TOKENIZE.get(lang, "13a"))
    return lambda hyps, refs: scorer.corpus_score(hyps, [refs]).score if hyps else 0.0


def retention_table(bleu_df, baseline_col: str = "baseline"):
    """Percentage of each model's baseline BLEU-4 retained under every condition.

    bleu_df: a (model x condition) BLEU-4 DataFrame (e.g. from the ablation-scores
    loader). Returns the same shape with each cell = value / baseline * 100, so a
    model's baseline column is 100 and every condition is normalised to its own
    unmodified score (directly comparable across models and datasets).

    The stored BLEU-4 scores were computed with sacrebleu (default '13a' tokenizer,
    corpus BLEU-4, no lowercasing), the same basis as :func:`corpus_bleu` here, so
    retention over the cached scores is consistent with this module's BLEU."""
    if baseline_col not in bleu_df.columns:
        return bleu_df.copy()
    return bleu_df.div(bleu_df[baseline_col], axis=0).mul(100)


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: List[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


# ---------------------------------------------------------------------------
# Correlations (human alignment: MQM/DA etc.)
# ---------------------------------------------------------------------------

def correlations(xs: List[float], ys: List[float]) -> Dict:
    """Pearson / Spearman / Kendall tau-b between two aligned vectors (>=3 points,
    both non-constant). Kendall tau-b handles heavy ties (e.g. MQM) correctly.
    Returns Nones when undefined or scipy is unavailable."""
    if _sp is None or len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return {"n": len(xs), "pearson": None, "spearman": None, "kendall": None}
    pr = _sp.pearsonr(xs, ys)
    sr = _sp.spearmanr(xs, ys)
    kt = _sp.kendalltau(xs, ys, variant="b")
    return {"n": len(xs),
            "pearson": round(float(pr.statistic), 4), "pearson_p": round(float(pr.pvalue), 6),
            "spearman": round(float(sr.statistic), 4), "spearman_p": round(float(sr.pvalue), 6),
            "kendall": round(float(kt.statistic), 4), "kendall_p": round(float(kt.pvalue), 6)}


# ---------------------------------------------------------------------------
# Graded paraphrase-quality aggregation (OPUS-Parcus)
# ---------------------------------------------------------------------------

# Human quality bins over annot_score in [1,4]: Q1=bad ... Q4=good.
QUALITY_BINS = [("Q1", 1.0, 1.5), ("Q2", 2.0, 2.5), ("Q3", 3.0, 3.5), ("Q4", 4.0, 4.0)]


def pooled_qa_ci(n_correct: List[int], n_q: List[int], n_boot: int = 2000,
                 seed: int = 42, alpha: float = 0.05) -> Optional[Dict]:
    """Percentile bootstrap CI (in %) of the pooled QA score, resampling instances.

    The score is sum(n_correct) / sum(n_q) over the question-bearing references (the
    number every QA table reports); each resample draws the references with
    replacement and recomputes that ratio, so a reference's questions move together.
    """
    import numpy as np
    if len(n_q) < 2:
        return None
    c = np.asarray(n_correct, dtype=float)
    q = np.asarray(n_q, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(q), size=(n_boot, len(q)))
    scores = c[idx].sum(axis=1) / q[idx].sum(axis=1) * 100.0
    lo, hi = np.percentile(scores, [alpha / 2 * 100, (1 - alpha / 2) * 100])
    return {"score": float(c.sum() / q.sum() * 100.0), "lo": float(lo), "hi": float(hi),
            "half_width": float((hi - lo) / 2)}


def roc_auc(pos: List[float], neg: List[float]) -> Optional[float]:
    """P(pos > neg) via Mann-Whitney U (probabilistic AUC). None if scipy missing/empty."""
    if _sp is None or not pos or not neg:
        return None
    u = _sp.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u) / (len(pos) * len(neg))


def quality_bin_means(rows: List[Dict], key: str, scale: float = 1.0,
                      bins=QUALITY_BINS) -> Dict:
    """Mean of rows[key] within each human-quality bin, plus the Q4-Q1 separation.
    `rows` have a 'score' (human annot_score) and the metric under `key`. `scale`
    multiplies the metric for display (e.g. 100 for QA-in-% or BLEU-on-0-100)."""
    out = {}
    for name, lo, hi in bins:
        vals = [r[key] for r in rows if r[key] is not None and lo <= r["score"] <= hi]
        out[name] = round(_mean(vals) * scale, 4) if vals else None
        out[f"{name}_n"] = len(vals)
    q1, q4 = out.get("Q1"), out.get("Q4")
    out["Q4_minus_Q1"] = round(q4 - q1, 4) if (q1 is not None and q4 is not None) else None
    return out


# ---------------------------------------------------------------------------
# Paraphrase-invariance aggregation
# ---------------------------------------------------------------------------

def pick_reference(variants: List[str], how: str, rng) -> int:
    """Choose the reference index among a group's equivalent renderings.
    'first' | 'longest' | 'random' | (default) 'medoid' = highest mean BLEU to the others."""
    if how == "first":
        return 0
    if how == "longest":
        return max(range(len(variants)), key=lambda i: len(variants[i]))
    if how == "random":
        return rng.randrange(len(variants))
    return max(range(len(variants)),
               key=lambda i: (_mean([sentence_bleu(variants[i], variants[j])
                                     for j in range(len(variants)) if j != i])
                              if len(variants) > 1 else 0.0))


def _summarise(per_group: List[Dict], key_std: str, key_mean: str) -> Dict:
    """Average the per-group dispersion/level across groups (group = unit of analysis)."""
    stds = [im[key_std] for im in per_group if im[key_std] is not None]
    means = [im[key_mean] for im in per_group if im[key_mean] is not None]
    cvs = [im[key_std] / im[key_mean] for im in per_group
           if im.get(key_std) is not None and im.get(key_mean)]
    return {
        "n_groups": len(stds),
        "mean_within_std": round(_mean(stds), 4) if stds else None,
        "mean_level": round(_mean(means), 4) if means else None,
        "mean_cv": round(_mean(cvs), 4) if cvs else None,
    }


def invariance_analysis(pairs: List[Dict]) -> Tuple[Dict, List[Dict]]:
    """Aggregate paraphrase-invariance statistics from per-rendering-pair rows.

    pairs: rows {group_id, kind ('within'|'cross'), bleu01 (BLEU-4 in [0,1]), qa}.
    WITHIN = other renderings of the SAME source (equivalent; a stable metric has LOW
    spread). CROSS = renderings of DIFFERENT sources (the floor / discrimination control).

    Returns (res, per_group). res[m] (m in {'bleu','qa'}) has: n_groups, mean_within_std,
    mean_level, mean_cv, cross_mean, gap (= mean_level - cross_mean), noise_signal
    (= within-SD / gap; None if gap<=0), discriminability (= gap / pooled SD).
    res['wilcoxon'] is the paired one-sided test that QA's per-group within-SD < BLEU's."""
    within: Dict = defaultdict(lambda: {"bleu": [], "qa": []})
    cross: Dict = {"bleu": [], "qa": []}
    for r in pairs:
        gid = r["group_id"]
        if r["kind"] == "within":
            within[gid]["bleu"].append(r["bleu01"])
            if r["qa"] is not None:
                within[gid]["qa"].append(r["qa"])
        else:
            cross["bleu"].append(r["bleu01"])
            if r["qa"] is not None:
                cross["qa"].append(r["qa"])

    per_group: List[Dict] = []
    for gid, dd in within.items():
        rec = {"group_id": gid}
        for m in ("bleu", "qa"):
            xs = dd[m]
            rec[f"{m}_mean"] = _mean(xs) if xs else None
            rec[f"{m}_std"] = _std(xs) if xs else None
            rec[f"{m}_n"] = len(xs)
        per_group.append(rec)

    def agg(m: str) -> Dict:
        s = _summarise(per_group, f"{m}_std", f"{m}_mean")
        cross_mean = _mean(cross[m]) if cross[m] else 0.0
        within_all = [im[f"{m}_mean"] for im in per_group if im[f"{m}_mean"] is not None]
        wm = _mean(within_all) if within_all else 0.0
        pooled = (statistics.pstdev(within_all + cross[m])
                  if len(within_all + cross[m]) > 1 else 0.0)
        d = (wm - cross_mean) / pooled if pooled else 0.0
        gap = wm - cross_mean
        nsr = (s["mean_within_std"] / gap
               if (s["mean_within_std"] is not None and gap > 0) else None)
        return {**s, "cross_mean": round(cross_mean, 4), "gap": round(gap, 4),
                "noise_signal": round(nsr, 4) if nsr is not None else None,
                "discriminability": round(d, 4)}

    res = {"bleu": agg("bleu"), "qa": agg("qa")}

    both = [(im["bleu_std"], im["qa_std"]) for im in per_group
            if im["bleu_std"] is not None and im["qa_std"] is not None and im["qa_n"] >= 2]
    if both and _sp is not None:
        b = [x[0] for x in both]
        q = [x[1] for x in both]
        frac = sum(1 for bi, qi in both if qi < bi) / len(both)
        try:
            w = _sp.wilcoxon(q, b, alternative="less")
            res["wilcoxon"] = {"n": len(both), "frac_qa_lower": round(frac, 4), "p": float(w.pvalue)}
        except ValueError:
            res["wilcoxon"] = {"n": len(both), "frac_qa_lower": round(frac, 4), "p": float("nan")}
    return res, per_group


def invariance_table_row(pairs: List[Dict], metric: str) -> Dict:
    """Table columns for one metric ('bleu' or 'qa'), scaled for display (BLEU-4 on
    0-100, QA in %). CV / SNR / NSR / d are scale-free. Matches Tab. validation."""
    res, _ = invariance_analysis(pairs)
    r = res[metric]
    sig = r["mean_within_std"]
    gap = r["gap"]
    snr = (gap / sig) if (sig not in (None, 0)) else None
    return {
        "mu": (r["mean_level"] or 0.0) * 100,
        "sigma": (sig or 0.0) * 100,
        "cv": r["mean_cv"],
        "floor": (r["cross_mean"] or 0.0) * 100,
        "gap": (gap or 0.0) * 100,
        "snr": snr,
        "nsr": r["noise_signal"],
        "d": r["discriminability"],
        "wilcoxon": res.get("wilcoxon"),
        "n_groups": r["n_groups"],
    }
