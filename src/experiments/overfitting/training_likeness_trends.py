#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# training_likeness_trends.py: BLEU-4 and QA accuracy as functions of a test
# sentence's TRAINING-LIKENESS (Sec. sensitivity; Figs. sensitivity and retained).
#
# Training-likeness follows Alkain et al. (2026, Sec. 3.1):
#
#     training-likeness(s) = max_{t in T} fuzz.ratio(s, t)
#
# the maximum character-level string similarity of a test reference to any training
# sentence, 0-100 with 100 an exact match. It is the published convention, so our
# numbers are directly comparable to theirs, and it degrades smoothly where sentence-BLEU
# collapses toward zero as soon as no 4-gram survives (most of CSL-Daily).
#
# THE CLAIM IS THE GAP BETWEEN THE TWO CURVES, NOT EITHER SLOPE. Sentences close to
# training may simply be easier, and a model that genuinely understood would score
# better on them too, so a rising BLEU-4 curve alone shows nothing. What the metrics
# cannot both explain is a DIFFERENCE in slope: identical predictions and references,
# one metric reading surface form and the other content. Where BLEU-4 climbs steeply and
# QA does not, the surplus is credit for reproducing training phrasing.
#
# Three views, all written as CSVs:
#   binned       per likeness bin means (bins shared across datasets; support counted in
#                DISTINCT SEGMENTS, under-supported bins reported but given no mean).
#   sensitivity  local d(metric)/d(likeness) by sliding-window regression, as % of the
#                model's own score per likeness point (Fig. sensitivity).
#   cumulative   corpus BLEU-4 and mean QA over nested prefixes of the test set admitted
#                least training-like first; R_m(f) in Fig. retained is formed from it.
# src/visualization/overfitting_onecol.py draws the two figures from these CSVs.
#
# LLM-FREE: consumes cached per-segment QA accuracies and decoded predictions.
#
# OUTPUTS (results/main/overfitting/)
#   training_likeness_<dataset>.csv         per-segment training-likeness + nearest target
#   training_likeness_bins.csv              per (dataset, model, metric, bin) means
#   training_likeness_summary.csv           per (dataset, model, metric) rise + rho
#   training_likeness_sensitivity.csv       sliding-window slopes (Fig. sensitivity)
#   training_likeness_exact_group.csv       the likeness-100 group, excluded from the slopes
#   training_likeness_cumulative.csv        nested-prefix scores (Fig. retained)
#
# USAGE
#   python src/experiments/overfitting/training_likeness_trends.py
#   python src/experiments/overfitting/training_likeness_trends.py --datasets csl --pool train dev
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

import numpy as np  # noqa: E402

import slt_corpus as sc  # noqa: E402  # type: ignore[import-not-found]
from ablation_scores import AblationQAScoresLoader  # noqa: E402  # type: ignore[import-not-found]
from metrics import sentence_bleu_for_lang  # noqa: E402  # type: ignore[import-not-found]
from model_registry import models_for  # noqa: E402  # type: ignore[import-not-found]
from train_overlap import training_likeness  # noqa: E402  # type: ignore[import-not-found]

OUT_DIR = bootstrap.REPO / "results" / "main" / "overfitting"
DS_LABEL = {"phoenix": "Phoenix-2014T", "csl": "CSL-Daily"}
METRICS = ("BLEU", "QA")
# Shared bin edges over training-likeness. Chosen so both corpora occupy the middle
# bands (Phoenix test mean 72.8, CSL 46.7) and the near-replicant regime gets its own
# top band, which is where the paper's "around 5% score close to 100" sits.
DEFAULT_EDGES = (0.0, 40.0, 55.0, 70.0, 85.0)


def bin_labels(edges: Sequence[float]) -> List[str]:
    return [f"[{lo:.0f},{hi:.0f})" for lo, hi in zip(edges, edges[1:])] + \
           [f">={edges[-1]:.0f}"]


def bin_of(value: float, edges: Sequence[float]) -> str:
    for lo, hi in zip(edges, list(edges[1:]) + [None]):
        if hi is None or value < hi:
            return f"[{lo:.0f},{hi:.0f})" if hi is not None else f">={lo:.0f}"
    return f">={edges[-1]:.0f}"


def load_predictions(dataset: str, model: str) -> List[Dict[str, str]]:
    path = (bootstrap.SLT_PREDICTIONS_DIR / model / "ablation_predictions"
            / dataset / "baseline.json")
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("predictions", [])


def likeness_of_test(dataset: str, pool_splits: Sequence[str]) -> Dict[str, Dict]:
    """{sample_id: {likeness, nearest_text}} for the test split against the pool.

    Both sides pass through normalise_for_fuzz. It is a verified NO-OP on corpus text
    (Phoenix 72.782 and CSL 46.651 either way), which carries no stray spacing; only
    decoder outputs do.
    """
    from train_overlap import normalise_for_fuzz  # type: ignore[import-not-found]

    lang = sc.lang_of(dataset)
    norm = lambda t: normalise_for_fuzz(t, lang)
    pool_segs = [s for sp in pool_splits for s in sc.load_split(dataset, sp)]
    # Dedup: repeated recordings of one sentence cannot change a maximum, and CSL
    # repeats each training sentence across ~2.8 signers.
    pool_texts = list(dict.fromkeys(norm(s.text) for s in pool_segs if s.text))
    test = sc.load_split(dataset, "test")
    print(f"  pool={'+'.join(pool_splits)}: {len(pool_texts)} distinct targets "
          f"({len(pool_segs)} segments); test: {len(test)}", flush=True)
    lk = training_likeness([norm(s.text) for s in test], pool_texts)
    return {s.sid: {"likeness": round(l.score, 4), "nearest_text": l.text,
                    "reference": s.text}
            for s, l in zip(test, lk)}


def collect(dataset: str, pool_splits: Sequence[str], edges: Sequence[float],
            min_bin_n: int, teacher: Optional[str]):
    """Per-segment rows, binned means, and a per-(model, metric) summary."""
    from scipy.stats import spearmanr

    lang = sc.lang_of(dataset)
    sent_bleu = sentence_bleu_for_lang(lang)
    labels = models_for(dataset)
    lk = likeness_of_test(dataset, pool_splits)
    qa_all = AblationQAScoresLoader(bootstrap.REPO / "results" / "main").per_sample(
        dataset, condition="baseline", teacher=teacher)

    seg_rows = [{"dataset": dataset, "pool": "+".join(pool_splits), "sid": sid,
                 "training_likeness": v["likeness"], "bin": bin_of(v["likeness"], edges),
                 "reference": v["reference"], "nearest_train_text": v["nearest_text"]}
                for sid, v in lk.items()]
    vals = np.array([r["training_likeness"] for r in seg_rows], dtype=float)
    print(f"    training-likeness: mean={vals.mean():.1f} median={np.median(vals):.1f} "
          f">=95: {100 * (vals >= 95).mean():.1f}%  ==100: {100 * (vals >= 99.999).mean():.1f}%",
          flush=True)

    labs = bin_labels(edges)
    bin_rows: List[Dict] = []
    summary: List[Dict] = []
    # Per-model bin means feed the figure's min-max band; support is shared across models
    # (every model is scored on the same segments), so one count per bin suffices.
    model_curves: Dict[str, Dict[str, List[Optional[float]]]] = {}
    bin_support: Dict[str, List[int]] = {}
    pooled: Dict[str, List] = {m: [] for m in METRICS}
    pooled_x: Dict[str, List] = {m: [] for m in METRICS}
    pooled_ids: Dict[str, List] = {m: [] for m in METRICS}

    def emit(model_label: str, x: Sequence[float], y: Sequence[float],
             ids: Sequence[str], metric: str) -> None:
        buckets: Dict[str, List[float]] = {lab: [] for lab in labs}
        seen: Dict[str, set] = {lab: set() for lab in labs}
        for xv, yv, sid in zip(x, y, ids):
            lab = bin_of(xv, edges)
            buckets[lab].append(yv)
            seen[lab].add(sid)
        means: List[Optional[float]] = []
        within_sd: List[float] = []
        for lab in labs:
            vs, n_seg = buckets[lab], len(seen[lab])
            ok = bool(vs) and n_seg >= min_bin_n
            mean = float(np.mean(vs)) if ok else None
            means.append(mean)
            if ok:
                within_sd.append(float(np.std(vs)))
            bin_rows.append({"dataset": dataset, "model": model_label, "metric": metric,
                             "bin": lab, "n": len(vs), "n_segments": n_seg,
                             "sparse": n_seg < min_bin_n,
                             "mean": None if mean is None else round(mean, 4),
                             "sd": None if not ok else round(float(np.std(vs)), 4)})
        occupied = [m for m in means if m is not None]
        rho = spearmanr(x, y).statistic if len(x) >= 3 else float("nan")
        # Standardised effect size: how far the bin means travel, in units of the
        # WITHIN-bin scatter. Unlike `rise` it is not distorted by a small baseline, and
        # unlike `delta` it is not distorted by the metric's headroom, so it is the one
        # summary that is comparable between two metrics on different scales. It is also
        # what explains the rho-vs-delta disagreement: QA can move further in raw points
        # while scattering so much more per segment that its ranking is weaker.
        spread = (occupied[-1] - occupied[0]) if len(occupied) >= 2 else None
        pooled_sd = float(np.mean(within_sd)) if within_sd else None
        summary.append({
            "dataset": dataset, "pool": "+".join(pool_splits), "model": model_label,
            "metric": metric, "n": len(x),
            "low_bin_mean": round(occupied[0], 4) if occupied else None,
            "top_bin_mean": round(occupied[-1], 4) if occupied else None,
            "rise": (round(occupied[-1] / occupied[0], 3)
                     if len(occupied) >= 2 and occupied[0] else None),
            "delta": None if spread is None else round(spread, 3),
            "within_bin_sd": None if pooled_sd is None else round(pooled_sd, 3),
            "effect_size": (round(spread / pooled_sd, 3)
                            if spread is not None and pooled_sd else None),
            "spearman_rho": round(float(rho), 4)})
        model_curves.setdefault(metric, {})[model_label] = means
        bin_support[metric] = [len(seen[lab]) for lab in labs]

    for model in sorted(labels):
        preds = [r for r in load_predictions(dataset, model) if r["sample_id"] in lk]
        if not preds:
            continue
        qa = qa_all.get(model, {})
        # Both metrics on EXACTLY the same segments: those carrying a QA question.
        rows = [(r["sample_id"], sent_bleu(r["prediction"], r["reference"]),
                 qa[r["sample_id"]] * 100.0)
                for r in preds if r["sample_id"] in qa]
        if not rows:
            continue
        ids = [s for s, _, _ in rows]
        x = [lk[s]["likeness"] for s in ids]
        series = {"BLEU": [b for _, b, _ in rows], "QA": [q for _, _, q in rows]}
        for metric in METRICS:
            emit(labels.get(model, model), x, series[metric], ids, metric)
            pooled[metric] += series[metric]
            pooled_x[metric] += x
            pooled_ids[metric] += ids
    for metric in METRICS:
        if pooled[metric]:
            emit("POOLED", pooled_x[metric], pooled[metric], pooled_ids[metric], metric)
    # The figure averages the per-MODEL curves, so POOLED (which is a segment-level
    # pooling, not a model-level one) is excluded from the band.
    series = {metric: {"bins": labs,
                       "per_model": {m: v for m, v in curves.items() if m != "POOLED"},
                       "n_segments": bin_support.get(metric, [0] * len(labs))}
              for metric, curves in model_curves.items()}
    return seg_rows, bin_rows, summary, series


def cumulative(dataset: str, pool_splits: Sequence[str], grid: Sequence[float],
               teacher: Optional[str]):
    """The cumulative view of Alkain et al. (2026, Sec. 3.3): sort the test set from
    LEAST to MOST training-like, then score progressively larger nested prefixes.

    Two things differ from the binned view, and both matter:

      * NESTED PREFIXES, not disjoint bins. Every point contains all the less
        training-like segments, so the curve ends exactly at the published full-test-set
        score and each earlier point reads directly as the counterfactual "what would
        this system score if the benchmark stopped admitting sentences this training-like".
        That is the quantity a reader of an SLT paper actually cares about. The cost is
        that adjacent points share most of their data, so the curve is autocorrelated:
        it cannot be used to locate a LOCAL effect, which is what the binned view is for.
      * CORPUS BLEU-4, not the mean of sentence BLEU-4. Corpus BLEU aggregates n-gram
        counts across the subset and is what papers report; averaging sentence scores is
        a different (and more smoothing-dependent) quantity. QA has no such distinction
        (it is a per-segment accuracy either way), so its cumulative curve is the
        running mean.

    Returns (rows, series); series holds the per-model curves for the console summary.
    """
    from metrics import corpus_bleu_for_lang  # type: ignore[import-not-found]

    lang = sc.lang_of(dataset)
    corpus_bleu = corpus_bleu_for_lang(lang)
    lk = likeness_of_test(dataset, pool_splits)
    labels = models_for(dataset)
    qa_all = AblationQAScoresLoader(bootstrap.REPO / "results" / "main").per_sample(
        dataset, condition="baseline", teacher=teacher)

    rows: List[Dict] = []
    per_model: Dict[str, Dict[str, List[Optional[float]]]] = {"BLEU": {}, "QA": {}}
    thresholds: List[float] = []
    for model in sorted(labels):
        preds = [r for r in load_predictions(dataset, model) if r["sample_id"] in lk]
        qa = qa_all.get(model, {})
        preds = [r for r in preds if r["sample_id"] in qa]
        if not preds:
            continue
        # Ascending training-likeness: least training-like first.
        preds.sort(key=lambda r: lk[r["sample_id"]]["likeness"])
        hyps = [r["prediction"] for r in preds]
        refs = [r["reference"] for r in preds]
        accs = [qa[r["sample_id"]] * 100.0 for r in preds]
        like = [lk[r["sample_id"]]["likeness"] for r in preds]
        n = len(preds)

        b_curve: List[Optional[float]] = []
        q_curve: List[Optional[float]] = []
        ths: List[float] = []
        for frac in grid:
            k = max(1, int(round(frac * n)))
            b_curve.append(round(corpus_bleu(hyps[:k], refs[:k]), 4))
            q_curve.append(round(float(np.mean(accs[:k])), 4))
            ths.append(round(like[k - 1], 2))
            rows.append({"dataset": dataset, "pool": "+".join(pool_splits),
                         "model": labels.get(model, model), "frac_included": round(frac, 4),
                         "n_included": k, "likeness_threshold": ths[-1],
                         "corpus_bleu4": b_curve[-1], "qa_mean": q_curve[-1]})
        per_model["BLEU"][labels.get(model, model)] = b_curve
        per_model["QA"][labels.get(model, model)] = q_curve
        thresholds = ths  # identical across models (same segment set and ordering)

    series = {m: {"x": [round(f * 100, 2) for f in grid], "per_model": c,
                  "thresholds": thresholds}
              for m, c in per_model.items() if c}
    return rows, series


def sensitivity(dataset: str, pool_splits: Sequence[str], width: float, step: float,
                min_window_n: int, teacher: Optional[str], exclude_exact: bool = True,
                control_length: bool = True, max_leverage: float = 0.5,
                min_span_frac: float = 0.6, exact_at: float = 99.999):
    """LOCAL SENSITIVITY: d(metric)/d(training-likeness), by sliding-window regression.

    WHY NOT THE DERIVATIVE OF THE CUMULATIVE CURVE. Differentiating the cumulative curve
    is the natural first thought, but it is a biased estimator of sensitivity. The
    cumulative QA curve is a running mean, and for a running mean
    d/dk [S(k)/k] = (x_k - C(k)) / k, so its derivative is damped by 1/k: the same local
    effect appears large early and small late purely because of how many segments have
    already been averaged in. Corpus BLEU is not even a mean, so its cumulative
    derivative mixes that damping with shifting n-gram-count normalisation. The quantity
    the cumulative derivative is *trying* to approximate is the MARGINAL score (the
    score on the slice being admitted), which is exactly what a local window measures
    directly. So we measure it directly.

    Per model we slide a window of `width` likeness points, fit a slope of the metric on
    likeness among the segments inside, and report it as a PERCENTAGE OF THAT MODEL'S MEAN
    PER-INSTANCE SCORE, per likeness point. That normalisation is what makes the two
    metrics comparable at all: BLEU-4 sits near 24 and QA near 60, so raw slopes are not
    on the same footing. (Note the normaliser is the mean of SENTENCE BLEU-4, which is not
    the corpus BLEU-4 a paper reports -- 23.5 vs 21.1 for GFSLT-VLP on Phoenix.)
    THREE GUARDS, each fixing a way the naive estimator misleads:

    exclude_exact  References with likeness 100 are EXACT copies of a training sentence.
                   That is a point mass, not a location on a continuum, so no slope is
                   estimable there -- and on Phoenix those references are half the length
                   of their neighbours (5.8 tokens vs ~10), which made the naive window
                   spanning [94,100] report a spurious -35%/pt purely from the length
                   difference across a boundary mass. They are excluded from the curve and
                   summarised separately as LEVELS, which is the only honest thing a point
                   mass supports.
    control_length Reference length is the obvious confound: short references make
                   sentence BLEU-4 brittle (one wrong token removes most available
                   4-grams) and length correlates with likeness. With this on, the
                   reported slope is the PARTIAL coefficient on likeness in a regression
                   that also carries reference length, i.e. sensitivity to likeness at
                   fixed length. Both the simple and adjusted slopes go to the CSV.
    leverage guard A window whose likeness values are dominated by one value cannot
                   support a slope either; windows where the modal likeness holds more
                   than `max_leverage` of the mass, or which hold fewer than
                   min_window_n segments, are dropped rather than interpolated.
    """
    lang = sc.lang_of(dataset)
    sent_bleu = sentence_bleu_for_lang(lang)
    lk = likeness_of_test(dataset, pool_splits)
    labels = models_for(dataset)
    qa_all = AblationQAScoresLoader(bootstrap.REPO / "results" / "main").per_sample(
        dataset, condition="baseline", teacher=teacher)

    from train_overlap import tokenize  # type: ignore[import-not-found]

    rows: List[Dict] = []
    per_model: Dict[str, Dict[str, List[Optional[float]]]] = {"BLEU": {}, "QA": {}}
    centres: List[float] = []
    exact_rows: List[Dict] = []
    for model in sorted(labels):
        preds = [r for r in load_predictions(dataset, model) if r["sample_id"] in lk]
        qa = qa_all.get(model, {})
        preds = [r for r in preds if r["sample_id"] in qa]
        if not preds:
            continue
        L_all = np.array([lk[r["sample_id"]]["likeness"] for r in preds], dtype=float)
        series_all = {
            "BLEU": np.array([sent_bleu(r["prediction"], r["reference"])
                              for r in preds], dtype=float),
            "QA": np.array([qa[r["sample_id"]] * 100.0 for r in preds], dtype=float)}
        length_all = np.array([len(tokenize(r["reference"], lang)) for r in preds],
                              dtype=float)
        # Normaliser uses ALL instances (it is the model's overall level), even when the
        # exact-duplicate mass is excluded from the slope estimation itself.
        full = {m: float(v.mean()) for m, v in series_all.items()}

        exact = L_all >= exact_at
        if exclude_exact and exact.any():
            for metric in METRICS:
                exact_rows.append({
                    "dataset": dataset, "model": labels.get(model, model),
                    "metric": metric, "group": f"likeness>={exact_at:g}",
                    "n": int(exact.sum()),
                    "mean": round(float(series_all[metric][exact].mean()), 3),
                    "mean_elsewhere": round(float(series_all[metric][~exact].mean()), 3),
                    "mean_ref_len": round(float(length_all[exact].mean()), 2),
                    "mean_ref_len_elsewhere": round(float(length_all[~exact].mean()), 2)})
        keep = ~exact if exclude_exact else np.ones_like(exact)
        L = L_all[keep]
        series = {m: v[keep] for m, v in series_all.items()}
        length = length_all[keep]
        if L.size < min_window_n:
            continue
        lo, hi = float(L.min()), float(L.max())
        # Centres span the FULL observed range, inclusive, with edge windows clipped to
        # the data. Starting at lo + width/2 (and stopping at hi - width/2) would leave
        # half a window uncovered at each end -- and the uncovered top end is exactly the
        # exact-replicant mass at likeness 100, i.e. 5% of the Phoenix test set and the
        # single group the memorisation claim rests on. min_window_n still guards support,
        # so a thin edge window is dropped rather than reported.
        grid = list(np.arange(lo, hi + 1e-9, step))
        # Only add the exact upper edge if it is not effectively the last grid point;
        # otherwise two centres cover the identical segment set and the curve ends in a
        # duplicated point.
        if grid and (hi - grid[-1]) > step / 2:
            grid.append(hi)
        centres = [round(c, 2) for c in grid]
        for metric, y in series.items():
            curve: List[Optional[float]] = []
            for c in grid:
                m = (L >= c - width / 2) & (L <= c + width / 2)
                n = int(m.sum())
                # Leverage guard: a window whose likeness values are dominated by a single
                # value has no usable x-variation, so its "slope" is an artefact of
                # whatever distinguishes that one value from the handful around it.
                lev = 0.0
                if n:
                    _, counts = np.unique(L[m], return_counts=True)
                    lev = float(counts.max()) / n
                # Span guard: windows at the edges of the range are ONE-SIDED: their data
                # occupy only part of the nominal width, so a slope quoted "per likeness
                # point over 12 points" is extrapolated from a stub. Phoenix's terminal
                # windows spanned 6.2 of 12 points and flipped the curve's sign there.
                span = float(np.ptp(L[m])) if n else 0.0
                if (n < min_window_n or span < min_span_frac * width
                        or lev > max_leverage):
                    curve.append(None)
                    continue
                simple = float(np.polyfit(L[m], y[m], 1)[0])
                # Partial coefficient on likeness with reference length carried alongside.
                adj: Optional[float] = None
                Xd = np.column_stack([L[m], length[m], np.ones(n)])
                if np.linalg.matrix_rank(Xd) == Xd.shape[1]:
                    adj = float(np.linalg.lstsq(Xd, y[m], rcond=None)[0][0])
                used = adj if (control_length and adj is not None) else simple
                curve.append(round(used, 5))
                rows.append({"dataset": dataset, "pool": "+".join(pool_splits),
                             "model": labels.get(model, model), "metric": metric,
                             "likeness_centre": round(c, 2), "n": n,
                             "max_leverage": round(lev, 3),
                             "x_span": round(span, 2),
                             "slope": round(simple, 5),
                             "slope_length_adjusted": None if adj is None else round(adj, 5),
                             "slope_used": round(used, 5),
                             "slope_pct_of_full": (round(100 * used / full[metric], 5)
                                                  if full[metric] else None)})
            per_model[metric][labels.get(model, model)] = [
                (None if v is None else (100 * v / full[metric] if full[metric] else None))
                for v in curve]
    series_out = {m: {"x": centres, "per_model": c} for m, c in per_model.items() if c}
    return rows, series_out, exact_rows


def _write_csv(path: Path, rows: Sequence[Dict]) -> None:
    if not rows:
        return
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(
        description="BLEU-4 and QA against training-likeness (max fuzz.ratio to train).")
    p.add_argument("--datasets", nargs="+", default=["phoenix", "csl"],
                   choices=["phoenix", "csl"])
    p.add_argument("--pool", nargs="+", default=["train"],
                   choices=["train", "dev", "test"],
                   help="Splits counted as already seen. 'train dev' is the honest pool "
                        "for CSL-Daily (its dev and test share sentences).")
    p.add_argument("--bins", nargs="+", type=float, default=list(DEFAULT_EDGES),
                   help="Lower edges of the training-likeness bins (last is open-topped).")
    p.add_argument("--min-bin-n", type=int, default=25,
                   help="Bins with fewer DISTINCT segments report no mean. The default is "
                        "deliberately not tiny: `rise` is the ratio of the top to the "
                        "bottom OCCUPIED bin, so a thinly-populated extreme bin would "
                        "anchor the headline number. At 10, Phoenix's base became a "
                        "14-segment bin (rise 18.0x) and CSL's top a 12-segment one; at "
                        "25 both rest on >=33 segments.")
    p.add_argument("--cumulative-step", type=float, default=0.02,
                   help="Prefix grid step as a fraction of the test set (default 2%%).")
    p.add_argument("--window", type=float, default=12.0,
                   help="Sliding-window width in training-likeness points (default 12).")
    p.add_argument("--window-step", type=float, default=2.0)
    p.add_argument("--min-window-n", type=int, default=40,
                   help="Windows with fewer segments are left empty, not interpolated.")
    p.add_argument("--keep-exact", action="store_true",
                   help="Keep likeness-100 references in the sliding windows. Off by "
                        "default: they are a point mass (no slope estimable) and are much "
                        "shorter than their neighbours, which produced a spurious "
                        "-35%%/pt at the top of the Phoenix curve.")
    p.add_argument("--no-length-control", action="store_true",
                   help="Report the raw slope instead of the partial coefficient on "
                        "likeness with reference length carried as a covariate.")
    p.add_argument("--min-span-frac", type=float, default=0.6,
                   help="Drop a window whose segments span less than this fraction of the "
                        "nominal width (guards against one-sided stub windows at the edges).")
    p.add_argument("--max-leverage", type=float, default=0.5,
                   help="Drop a window if its modal likeness value holds more than this "
                        "share of the window's segments (no usable x-variation).")
    p.add_argument("--cumulative-start", type=float, default=0.1,
                   help="Smallest prefix to score; below this the subset is too small for "
                        "a stable corpus BLEU (default 10%%).")
    p.add_argument("--teacher", default="qwen2.5-32b", help="LLM subdirectory of the QA scores.")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    edges = sorted(args.bins)
    tag = "" if args.pool == ["train"] else "_" + "".join(s[0] for s in args.pool)

    all_bins: List[Dict] = []
    all_summary: List[Dict] = []
    for dataset in args.datasets:
        print(f"[{dataset}] training-likeness trends ...", flush=True)
        seg, bins, summary, _ = collect(dataset, args.pool, edges, args.min_bin_n,
                                            args.teacher)
        _write_csv(args.out_dir / f"training_likeness_{dataset}{tag}.csv", seg)
        all_bins += bins
        all_summary += summary

        labs = bin_labels(edges)
        print("    " + f"{'model':11s} {'metric':6s} " +
              " ".join(f"{lab:>11s}" for lab in labs) + f" {'rise':>6s} {'rho':>7s}")
        idx: Dict[str, Dict[str, Dict[str, Dict]]] = defaultdict(lambda: defaultdict(dict))
        for r in bins:
            idx[r["model"]][r["metric"]][r["bin"]] = r
        for model in idx:
            for metric in METRICS:
                cells = []
                for lab in labs:
                    rec = idx[model][metric].get(lab, {})
                    m = rec.get("mean")
                    n_seg = rec.get("n_segments", 0)
                    cells.append(f"{m:11.1f}" if m is not None
                                 else f"{'(n=%d)' % n_seg:>11s}")
                s = next((z for z in summary if z["model"] == model
                          and z["metric"] == metric), {})
                r_ = s.get("rise")
                print(f"    {model:11s} {metric:6s} " + " ".join(cells)
                      + (f" {r_:5.2f}x" if r_ else f" {'-':>6s}")
                      + f" {s.get('spearman_rho', float('nan')):7.3f}")

    _write_csv(args.out_dir / f"training_likeness_bins{tag}.csv", all_bins)
    _write_csv(args.out_dir / f"training_likeness_summary{tag}.csv", all_summary)

    # local sensitivity (Fig. sensitivity)
    sens_rows: List[Dict] = []
    exact_all: List[Dict] = []
    for dataset in args.datasets:
        print(f"[{dataset}] local sensitivity (window={args.window} pts, "
              f"length-{'adjusted' if not args.no_length_control else 'unadjusted'}) ...",
              flush=True)
        r, s, ex = sensitivity(dataset, args.pool, args.window, args.window_step,
                               args.min_window_n, args.teacher,
                               exclude_exact=not args.keep_exact,
                               control_length=not args.no_length_control,
                               max_leverage=args.max_leverage,
                               min_span_frac=args.min_span_frac)
        sens_rows += r
        exact_all += ex
        for e in ex:
            if e["metric"] == "BLEU":
                print(f"    exact duplicates excluded from the curve: n={e['n']} "
                      f"({e['model']}) mean BLEU {e['mean']:.1f} vs {e['mean_elsewhere']:.1f} "
                      f"elsewhere; ref len {e['mean_ref_len']:.1f} vs "
                      f"{e['mean_ref_len_elsewhere']:.1f}")
                break
        if s:
            for metric in METRICS:
                if metric in s:
                    M = np.array([[np.nan if v is None else v for v in c]
                                  for c in s[metric]["per_model"].values()],
                                 dtype=float)
                    mean = np.nanmean(M, axis=0)
                    if np.isfinite(mean).any():
                        print(f"    {metric:5s} sensitivity: "
                              f"median {np.nanmedian(mean):5.2f}  "
                              f"peak {np.nanmax(mean):5.2f} %/pt")
    _write_csv(args.out_dir / f"training_likeness_sensitivity{tag}.csv", sens_rows)
    _write_csv(args.out_dir / f"training_likeness_exact_group{tag}.csv", exact_all)

    # nested prefixes (Fig. retained)
    grid = list(np.arange(args.cumulative_start, 1.0 + 1e-9, args.cumulative_step))
    if grid and abs(grid[-1] - 1.0) > 1e-9:
        grid.append(1.0)
    cum_rows: List[Dict] = []
    for dataset in args.datasets:
        print(f"[{dataset}] cumulative prefixes ({len(grid)} points) ...", flush=True)
        r, s = cumulative(dataset, args.pool, grid, args.teacher)
        cum_rows += r
        if s:
            for metric in METRICS:
                if metric in s:
                    curves = np.array([[v for v in c]
                                       for c in s[metric]["per_model"].values()],
                                      dtype=float)
                    mean = curves.mean(axis=0)
                    drop = 100 * (1 - mean[0] / mean[-1]) if mean[-1] else float("nan")
                    print(f"    {metric:5s} least-{args.cumulative_start:.0%} "
                          f"= {mean[0]:6.2f}  full set = {mean[-1]:6.2f}  "
                          f"-> {drop:.0f}% of the reported score lost")
    _write_csv(args.out_dir / f"training_likeness_cumulative{tag}.csv", cum_rows)
    print(f"\nWrote {args.out_dir}/")


if __name__ == "__main__":
    main()
