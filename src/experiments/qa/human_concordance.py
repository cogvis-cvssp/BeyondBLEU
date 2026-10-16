#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# human_concordance.py: BLEU-4 vs QA against HUMAN judgments, WMT 2011-2024 (Fig. wmt).
#
# WHY. metric_agreement_history spans 2011-2024 but has no human variable
# before 2020: its pre-MQM statistics are BLEU-vs-QA agreement, which cannot say which
# metric tracks people better. This experiment supplies the human anchor for the whole
# span by reducing every era's gold to the one primitive they share -- a pairwise
# preference on a segment -- and scoring both metrics with WMT's Kendall tau-like
# concordance.
#
# THREE LABEL REGIMES, three different kinds of gold (see wmt_human_rankings.py):
#   RR    2011-2016  annotators ranked up to 5 outputs; ordinal, no scale
#   daRR  2017-2019  0-100 DA scores, converted by WMT at a >= 25 point margin
#   MQM   2020-2024  typed error spans -> severities, which WE reduce to preferences
# The MQM bars are therefore a construction of ours, not collected preferences, and the
# figure bands them separately. Compare within a band before comparing across.
#
# BOTH TIE CONVENTIONS ARE REPORTED, always. Under the official WMT17-19 rule a metric
# tie is scored as a loss, which penalises the COARSER metric independently of accuracy:
# QA on 10 questions has ~11 possible values and ties often, sentence BLEU-4 almost
# never does. Reporting only the official number would attribute a granularity artefact
# to metric quality; reporting only the ties-excluded number would hide that QA declines
# to rank far more often. The tie rate sits beside both.
#
# INPUTS (all cached; nothing is recomputed and no model is loaded)
#   preferences.jsonl                             the fetched RR + daRR gold
#   metric_agreement_history/<model>/results.json  per-(system,segment) BLEU-4 + QA,
#                                                  2011-2019 half
#   mqm_error_decomposition/<model>/results.json   per-instance BLEU-4 + QA + MQM
#                                                  severity, 2020-2024 half
#
# COVERAGE LIMIT, stated up front: we scored a 250-segment SAMPLE per test set, while
# the human judgments cover the whole test set, so only the intersection is usable
# (typically 5-15% of the available preferences). Every row reports its own n and the
# table flags sets below MIN_PREFS as underpowered rather than dropping them silently.
#
# OUTPUT
#   results/main/human_concordance/<model>/results.json
#   results/main/human_concordance/<model>/tables.txt
#
# USAGE
#   python src/experiments/qa/human_concordance.py --model qwen2.5-32b
# -----------------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bootstrap  # noqa: E402

import numpy as np  # noqa: E402

from wmt_human_rankings import (  # noqa: E402  # type: ignore[import-not-found]
    REGIME_DARR, REGIME_MQM, REGIME_RR, REGIME_YEARS, TIES_DISCORDANT,
    TIES_EXCLUDED, TIES_MATCHED, VALIDATION, concordance,
    derive_mqm_preferences, index_by_testset, load_preferences,
    paired_concordance, system_level,
)

REPO = Path(__file__).resolve().parents[3]
PREFS = bootstrap.DATA_ROOT / "external" / "wmt" / "wmt-human-rankings" / "preferences.jsonl"
OUT_ROOT = REPO / "results" / "main" / "human_concordance"
HIST_ROOT = REPO / "results" / "main" / "metric_agreement_history"
DEC_ROOT = REPO / "results" / "main" / "mqm_error_decomposition"

# Below this many usable preferences a tau is not interpretable; flagged, never dropped.
MIN_PREFS = 200
# System class kept everywhere: MT only (no human references, no metric-tuned MBR).
MT_CLASS = "mt"
# MQM severity gap required to emit a derived preference (one whole minor error).
MQM_MARGIN = 1.0


def regime_of(year: int) -> str:
    for regime, (lo, hi) in REGIME_YEARS.items():
        if lo <= year <= hi:
            return regime
    return "?"


def archive_rows(hist: dict) -> List[dict]:
    """Per-test-set BLEU-4 + QA for the pre-MQM half, from the history experiment."""
    return [e for e in hist["datasets"] if e["era"] == "archive"]


def qa_accuracy(qa_values: Sequence[float]) -> dict:
    """Mean and dispersion of the QA score itself, over (system, segment) instances.

    Reported alongside the concordance because the two answer different questions and
    are easy to conflate: concordance is whether QA ORDERS systems like people do, this
    is the LEVEL the metric sits at. A bank that every system answers correctly has a
    high mean here and no ordering power at all, which is the saturation failure mode.
    `sd` is across instances -- the metric's own dispersion -- not a standard error.
    """
    v = np.asarray(list(qa_values), float)
    if v.size == 0:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": round(float(v.mean()), 4),
            "sd": round(float(v.std(ddof=1)) if v.size > 1 else 0.0, 4),
            "n": int(v.size)}


def main() -> int:
    p = argparse.ArgumentParser(
        description="BLEU-4 vs QA concordance with WMT human judgments, 2011-2024.")
    p.add_argument("--model", default="qwen2.5-32b")
    p.add_argument("--prefs", type=Path, default=PREFS)
    p.add_argument("--mqm-margin", type=float, default=MQM_MARGIN,
                   help="MQM severity gap needed to derive a preference (default 1.0 "
                        "= one minor error). 0 uses every non-equal pair.")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()

    hist_path = HIST_ROOT / args.model / "results.json"
    dec_path = DEC_ROOT / args.model / "results.json"
    for f, what in ((args.prefs, "human preferences (run fetch_wmt_human_rankings.py)"),
                    (hist_path, "metric_agreement_history results.json"),
                    (dec_path, "mqm_error_decomposition results.json")):
        bootstrap.require(f, what)

    print(f"loading preferences from {args.prefs}")
    prefs = load_preferences(args.prefs)
    idx = index_by_testset(prefs)
    print(f"  {len(prefs)} human preferences over {len(idx)} (year, pair) test sets")

    hist = json.loads(hist_path.read_text())
    dec = json.loads(dec_path.read_text())

    results: List[dict] = []

    # ---------------- pre-MQM half: RR (2011-2016) + daRR (2017-2019) ----------
    for e in archive_rows(hist):
        year, pair = e["year"], e["pair"]
        # MT SYSTEMS ONLY, everywhere in this experiment. The archive era happens to
        # contain nothing else (the loader takes submitted systems and the RR/daRR
        # parser drops `_ref`), but filter explicitly rather than relying on that:
        # human references are rated in the MQM era and would otherwise leak in, and
        # they carry the reference-divergence pathology that would distort both metrics.
        ours = {n for n, k in e["system_class"].items() if k == MT_CLASS}
        rows_mt = [r for r in e["rows"] if r["system"] in ours]
        bleu = {(r["system"], r["seg_id"]): r["bleu4"] for r in rows_mt}
        qa = {(r["system"], r["seg_id"]): r["qa"] for r in rows_mt}
        segs = {r["seg_id"] for r in rows_mt}

        avail = idx.get((year, pair), [])
        # Restrict to OUR sampled segments and to systems we actually scored. Both
        # filters are reported so the shrinkage is visible.
        on_seg = [q for q in avail if q.seg in segs]
        usable = [q for q in on_seg if q.better in ours and q.worse in ours]

        rec = {
            "key": e["key"], "year": year, "pair": pair,
            "regime": regime_of(year), "era": e["era"],
            "n_systems": e["n_systems"], "n_segments": e["n_segments"],
            "n_prefs_available": len(avail),
            "n_prefs_on_sampled_segments": len(on_seg),
            "n_prefs_usable": len(usable),
            "underpowered": len(usable) < MIN_PREFS,
            "bleu": concordance(usable, bleu),
            "qa": concordance(usable, qa),
            "matched": paired_concordance(usable, bleu, qa),
            "qa_accuracy": qa_accuracy([r["qa"] for r in rows_mt]),
            "system": {"bleu": system_level(usable, bleu),
                       "qa": system_level(usable, qa)},
        }
        results.append(rec)

    # ---------------- MQM half: preferences derived from severities ------------
    for e in dec["datasets"]:
        mt = [r for r in e["joined"] if r["system_class"] == "mt"]
        if not mt:
            continue
        derived = derive_mqm_preferences(mt, e["year"], e["pair"],
                                        margin=args.mqm_margin)
        bleu = {(r["system"], r["seg_id"]): r["bleu4"] for r in mt}
        qa = {(r["system"], r["seg_id"]): r["qa"] for r in mt}
        results.append({
            "key": e["key"], "year": e["year"], "pair": e["pair"],
            "regime": REGIME_MQM, "era": "mqm", "domain": e["domain"],
            "n_systems": e["n_systems"], "n_segments": e["n_segments"],
            "n_prefs_available": len(derived),
            "n_prefs_on_sampled_segments": len(derived),
            "n_prefs_usable": len(derived),
            "underpowered": len(derived) < MIN_PREFS,
            "mqm_margin": args.mqm_margin,
            "bleu": concordance(derived, bleu),
            "qa": concordance(derived, qa),
            "matched": paired_concordance(derived, bleu, qa),
            "qa_accuracy": qa_accuracy([r["qa"] for r in mt]),
            "system": {"bleu": system_level(derived, bleu),
                       "qa": system_level(derived, qa)},
        })

    results.sort(key=lambda r: (r["year"], r["pair"]))

    out_dir = args.out_dir or (OUT_ROOT / args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "meta": {
            "model": args.model,
            "statistic": "Kendall tau-like concordance, (conc - disc) / (conc + disc)",
            "tie_conventions": {
                TIES_DISCORDANT: "official WMT17-19: a metric tie counts as discordant",
                TIES_EXCLUDED: "pre-2017 RR convention: tied pairs excluded",
                TIES_MATCHED: "head-to-head on pairs BOTH metrics resolve (fair "
                              "comparison; conditional on QA discriminating)",
            },
            "validation": VALIDATION,
            "mqm_margin": args.mqm_margin,
            "systems": "MT only (human references and metric-tuned MBR excluded)",
            "levels": {
                "segment": "Kendall tau-like concordance over per-segment human "
                           "preferences; only tau is defined (no scalar gold pre-2020)",
                "system": "per-system human win-rate (wins-losses)/(wins+losses) vs "
                          "per-system mean metric -- both scalars, so Pearson, "
                          "Spearman and Kendall are all defined; n = 7-35 systems",
            },
            "min_prefs_for_readable_tau": MIN_PREFS,
            "prefs_source": bootstrap.portable(args.prefs),
            "caveats": [
                "2011-2019 gold is COLLECTED preferences; 2020-2024 preferences are "
                "DERIVED by us from MQM severities. Different kinds of object.",
                "daRR used a >=25/100 DA margin, a coarser filter than the MQM margin, "
                "so daRR tau is inflated relative to the MQM bars. Compare within regime.",
                "We scored a 250-segment sample per test set; only preferences landing on "
                "those segments are usable, typically 5-15% of those available.",
                "QA is coarse (~n_questions+1 distinct values) so it ties far more often "
                "than sentence BLEU-4; the two tie conventions bracket that effect.",
            ],
        },
        "datasets": results,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=1) + "\n")

    write_tables(payload, out_dir / "tables.txt")
    print(f"\nWrote {out_dir / 'results.json'}")
    print(f"      {out_dir / 'tables.txt'}")
    return 0


def _fmt(v: Optional[float], w: int = 7) -> str:
    return "      -".rjust(w) if v is None else f"{v:+.3f}".rjust(w)


def write_tables(payload: dict, path: Path) -> None:
    rows = payload["datasets"]
    L: List[str] = []
    W = 126
    L.append("=" * W)
    L.append("BLEU-4 vs QA CONCORDANCE WITH HUMAN JUDGMENTS: WMT 2011-2024")
    L.append("=" * W)
    L.append("Kendall tau-like: tau = (concordant - discordant) / (concordant + discordant),")
    L.append("computed over HUMAN pairwise preferences. Positive = the metric ranks the way")
    L.append("the annotators did. Two tie conventions, because they disagree:")
    L.append("  tau_off  official WMT17-19 -- a metric TIE is scored as a loss.")
    L.append("  tau_net  tied pairs excluded (pre-2017 RR convention, and the repo's pair%).")
    L.append("  tau_mat  BOTH metrics restricted to the pairs BOTH resolve (the fair")
    L.append("           head-to-head), with cov% = how much of the set survives.")
    L.append("QA takes only ~n_questions+1 distinct values so it ties often; BLEU-4 is")
    L.append("near-continuous. tau_off therefore penalises QA for COARSENESS, not for being")
    L.append("wrong, while tau_net lets each metric pick its own subsample, which favours")
    L.append("QA because the pairs it does separate are the easy, large-gap ones. tau_mat is")
    L.append("the like-for-like comparison; it is silent about the pairs QA cannot split.")
    L.append("")
    v = payload["meta"].get("validation") or {}
    if v:
        L.append(f"VALIDATED against WMT's own published statistic on {v['testset']} "
                 f"(n={v['n_preferences']}):")
        L.append(f"  WMT official sentBLEU tau = {v['wmt_official_sentbleu']:+.4f}   "
                 f"ours BLEU-4 tau = {v['ours_bleu4']:+.4f}   "
                 f"(gap = sacrebleu vs Moses smoothing)")
        L.append("")
    L.append("REGIMES: RR 2011-2016 (ranked 5-way, ordinal) | daRR 2017-2019 (DA >=25pt")
    L.append("margin) | MQM 2020-2024 (typed spans, preferences DERIVED by us at a >=1.0")
    L.append("severity margin -- not collected judgments).")
    L.append("")
    L.append("prefs = human preferences usable after intersecting with our 250-segment")
    L.append("sample and our scored systems.  (!) marks n < "
             f"{payload['meta']['min_prefs_for_readable_tau']} (too few to interpret).")
    L.append("")
    hdr = (f"{'test set':<20}{'yr':>5}{'reg':>6}{'prefs':>7} |"
           f"{'BLEUoff':>8}{'BLEUnet':>8}{'tie%':>7} |"
           f"{'QA off':>8}{'QA net':>8}{'tie%':>7} |"
           f"{'BLEUmat':>8}{'QA mat':>8}{'cov%':>7} | win")
    L.append(hdr)
    L.append("-" * W)

    prev_regime = None
    wins = {"QA": 0, "BLEU": 0}
    for r in rows:
        if prev_regime is not None and r["regime"] != prev_regime:
            L.append("-" * W + f"   <- regime break: {prev_regime} | {r['regime']}")
        prev_regime = r["regime"]
        b, q, m = r["bleu"], r["qa"], r.get("matched", {})
        flag = " (!)" if r["underpowered"] else ""
        win = ""
        ba, qb = m.get("a"), m.get("b")
        if ba is not None and qb is not None and not r["underpowered"]:
            win = "QA" if qb > ba else "BLEU"
            wins[win] += 1
        cov = m.get("coverage")
        L.append(
            f"{r['key']:<20}{r['year']:>5}{r['regime']:>6}"
            f"{r['n_prefs_usable']:>7} |"
            f"{_fmt(b[TIES_DISCORDANT],8)}{_fmt(b[TIES_EXCLUDED],8)}"
            f"{(100*b['tie_rate'] if b['tie_rate'] is not None else 0):>6.1f}% |"
            f"{_fmt(q[TIES_DISCORDANT],8)}{_fmt(q[TIES_EXCLUDED],8)}"
            f"{(100*q['tie_rate'] if q['tie_rate'] is not None else 0):>6.1f}% |"
            f"{_fmt(ba,8)}{_fmt(qb,8)}"
            f"{(100*cov if cov is not None else 0):>6.1f}% |  {win}{flag}")
    L.append("-" * W)

    tot = wins["QA"] + wins["BLEU"]
    L.append(f"  by tau_mat (matched head-to-head) over adequately-powered sets: "
             f"QA higher in {wins['QA']}/{tot}, BLEU higher in {wins['BLEU']}/{tot}")

    # per-regime means, the only aggregation that respects the gold differences
    L.append("")
    L.append("  PER-REGIME MEANS (adequately-powered sets only; the gold differs in kind")
    L.append("  between regimes, so these do NOT form a trend line):")
    L.append(f"    {'regime':<8}{'n sets':>8}{'BLEUoff':>9}{'BLEUnet':>9}{'BLEUmat':>9}"
             f"{'QA off':>9}{'QA net':>9}{'QA mat':>9}{'BLEUtie%':>10}{'QAtie%':>9}")
    for regime in (REGIME_RR, REGIME_DARR, REGIME_MQM):
        sel = [r for r in rows if r["regime"] == regime and not r["underpowered"]]
        if not sel:
            continue

        def mean(get, _sel=sel):
            vals = [get(r) for r in _sel if get(r) is not None]
            return sum(vals) / len(vals) if vals else None

        L.append(
            f"    {regime:<8}{len(sel):>8}"
            f"{_fmt(mean(lambda r: r['bleu'][TIES_DISCORDANT]),9)}"
            f"{_fmt(mean(lambda r: r['bleu'][TIES_EXCLUDED]),9)}"
            f"{_fmt(mean(lambda r: r['matched'].get('a')),9)}"
            f"{_fmt(mean(lambda r: r['qa'][TIES_DISCORDANT]),9)}"
            f"{_fmt(mean(lambda r: r['qa'][TIES_EXCLUDED]),9)}"
            f"{_fmt(mean(lambda r: r['matched'].get('b')),9)}"
            f"{100*mean(lambda r: r['bleu']['tie_rate']):>9.1f}%"
            f"{100*mean(lambda r: r['qa']['tie_rate']):>8.1f}%")

    # ---- system level: both sides are scalars, so all three coefficients exist ----
    L.append("")
    L.append("=" * W)
    L.append("SYSTEM LEVEL: per-system human win-rate vs per-system mean metric")
    L.append("=" * W)
    L.append("Human side = (wins - losses) / (wins + losses) over that system's")
    L.append("comparisons, the statistic WMT used to rank systems from RR before")
    L.append("TrueSkill. Both sides are scalars here, so unlike the segment level")
    L.append("Pearson and Spearman are defined too. n = systems (small!): the SE on tau")
    L.append("is roughly 0.4 at n=8 and 0.15 at n=30, so read these as indicative and")
    L.append("do NOT rank test sets by them.")
    L.append("")
    L.append(f"{'test set':<20}{'yr':>5}{'reg':>6}{'nsys':>6} |"
             f"{'BLEU r':>9}{'BLEU rho':>10}{'BLEU tau':>10} |"
             f"{'QA r':>9}{'QA rho':>10}{'QA tau':>10} | win (tau)")
    L.append("-" * W)
    swins = {"QA": 0, "BLEU": 0}
    prev = None
    for r in rows:
        sy = r.get("system") or {}
        b, q = sy.get("bleu") or {}, sy.get("qa") or {}
        if b.get("kendall") is None and q.get("kendall") is None:
            continue
        if prev is not None and r["regime"] != prev:
            L.append("-" * W + f"   <- regime break: {prev} | {r['regime']}")
        prev = r["regime"]
        win = ""
        if b.get("kendall") is not None and q.get("kendall") is not None:
            win = "QA" if q["kendall"] > b["kendall"] else "BLEU"
            swins[win] += 1
        L.append(f"{r['key']:<20}{r['year']:>5}{r['regime']:>6}"
                 f"{b.get('n_systems', q.get('n_systems', 0)):>6} |"
                 f"{_fmt(b.get('pearson'),9)}{_fmt(b.get('spearman'),10)}"
                 f"{_fmt(b.get('kendall'),10)} |"
                 f"{_fmt(q.get('pearson'),9)}{_fmt(q.get('spearman'),10)}"
                 f"{_fmt(q.get('kendall'),10)} |  {win}")
    L.append("-" * W)
    st = swins["QA"] + swins["BLEU"]
    L.append(f"  by system-level tau: QA higher in {swins['QA']}/{st}, "
             f"BLEU higher in {swins['BLEU']}/{st}")
    L.append("")
    L.append(f"    {'regime':<8}{'n sets':>8}{'BLEU r':>9}{'BLEU rho':>10}{'BLEU tau':>10}"
             f"{'QA r':>9}{'QA rho':>10}{'QA tau':>10}")
    for regime in (REGIME_RR, REGIME_DARR, REGIME_MQM):
        sel = [r for r in rows
               if r["regime"] == regime
               and ((r.get("system") or {}).get("bleu") or {}).get("kendall") is not None]
        if not sel:
            continue

        def smean(metric, coeff, _sel=sel):
            vals = [(r["system"][metric] or {}).get(coeff) for r in _sel]
            vals = [v for v in vals if v is not None]
            return sum(vals) / len(vals) if vals else None

        L.append(f"    {regime:<8}{len(sel):>8}"
                 f"{_fmt(smean('bleu','pearson'),9)}{_fmt(smean('bleu','spearman'),10)}"
                 f"{_fmt(smean('bleu','kendall'),10)}"
                 f"{_fmt(smean('qa','pearson'),9)}{_fmt(smean('qa','spearman'),10)}"
                 f"{_fmt(smean('qa','kendall'),10)}")
    L.append("=" * W)
    L.append("")

    under = [r["key"] for r in rows if r["underpowered"]]
    if under:
        L.append("")
        L.append(f"  UNDERPOWERED (n < {payload['meta']['min_prefs_for_readable_tau']}), "
                 f"shown in the table but not counted above: {', '.join(under)}")
    missing = [r["key"] for r in rows if r["n_prefs_available"] == 0]
    if missing:
        L.append(f"  NO HUMAN GOLD AVAILABLE: {', '.join(missing)}")
        L.append("    (WMT17 split its segment-level gold: RR-seglevel.csv covers only the")
        L.append("     pairs that lacked repeat DA judgments, and the DA-seglevel.csv covering")
        L.append("     the rest averages ~1.1 rated systems per segment, so no within-segment")
        L.append("     pair can be formed. This is a property of the release, not a bug.)")
    L.append("=" * W)
    path.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
