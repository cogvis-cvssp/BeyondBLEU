#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# extraction_table.py: stage 1 as a paper table: one row per dataset.
#
# Three rates, each with its own denominator, which is why they are three columns and
# never an F-score:
#
#   GROUNDING RATE   spans that really are in the reference, over ALL extracted spans.
#                    High is good. Answers "does the extractor invent spans?"
#   EXCESS RATE      spans that are present but carry no content (a bare article or
#                    copula, a fragment that cannot be probed), over GROUNDED spans.
#                    Low is good. Ungrounded spans are excluded from the denominator
#                    because contentfulness was not asked of them, so no span is ever
#                    counted as a failure twice.
#   MISSED RATE      reference content the extraction did not cover: FN/(TP+FN) over
#                    reference content words, i.e. 1 - coverage. Low is good. TP is
#                    COMPUTED (a span demonstrably carries the word), so the annotator
#                    rules only on the uncarried words while the denominator stays large.
#
# Every cell carries a Wilson 95% interval, and n is per column because the denominators
# differ: spans for the first two, content words for the third.
#
# Pools multiple annotators on the same pack by treating each judgement separately, which
# is right for a headline rate and hides disagreement; pass --annotator to report one.
#
#   python src/qa_evaluation/human_eval/extraction_table.py                       # every pack
#   python src/qa_evaluation/human_eval/extraction_table.py --pack evaluation/human_eval/packs/opusparcus_en_100
#   python src/qa_evaluation/human_eval/extraction_table.py --annotator <name> --out table.tex
# -----------------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ANNOTATIONS_DIR, PACKS_DIR, load_pack, stage_items, wilson  # noqa: E402

DATASET_LABEL = {("phoenix", "de"): "Phoenix-2014T (de)",
                 ("csl", "zh"): "CSL-Daily (zh)",
                 ("opusparcus", "en"): "OPUS-Parcus (en)",
                 ("opusparcus", "de"): "OPUS-Parcus (de)",
                 ("opusparcus", "fi"): "OPUS-Parcus (fi)",
                 ("opusparcus", "fr"): "OPUS-Parcus (fr)",
                 ("opusparcus", "ru"): "OPUS-Parcus (ru)",
                 ("opusparcus", "sv"): "OPUS-Parcus (sv)"}


# Column/row order for every table: the two sign-language corpora first, since they are
# what the metric is built for, then the text corpora. Anything unlisted sorts after,
# alphabetically, so a new dataset appears rather than silently taking a place.
DATASET_ORDER = ["Phoenix-2014T (de)", "CSL-Daily (zh)", "OPUS-Parcus (en)"]


def order_key(label: str):
    return (DATASET_ORDER.index(label) if label in DATASET_ORDER else len(DATASET_ORDER),
            label)


def row_for(pack_path: Path, annotators: Optional[List[str]],
            max_spans: Optional[int] = None) -> Optional[Dict]:
    """One table row from one pack's stage-1 annotations, or None if it has none."""
    pack, name = load_pack(pack_path)
    meta = pack.get("meta", {})
    items = {it["item_id"]: it for it in stage_items(pack, "unit_extraction")}
    if not items:
        return None

    n_refs = n_spans = n_grounded = n_excess = tp = fn = n_asked = 0
    who: List[str] = []
    for path in sorted((ANNOTATIONS_DIR / name).glob("unit_extraction__*.json")):
        annotator = path.stem.split("__", 1)[1]
        if annotators and annotator not in annotators:
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        got = 0
        # Annotation order, so a span cap takes the FIRST n spans judged rather than an
        # arbitrary subset. Responses carry the timestamp they were written at.
        answered = sorted(blob.get("responses", {}).items(),
                          key=lambda kv: kv[1].get("_ts") or "")
        for item_id, r in answered:
            # The three marks are what this table is made of. A response without a
            # 'noncontent' key (the question was not asked) is skipped rather than
            # silently counted as a span that carries content.
            if item_id not in items or "noncontent" not in r:
                continue
            spans = r.get("n_spans", 0)
            ung = set(r.get("ungrounded") or [])
            non = set(r.get("noncontent") or [])
            if max_spans is not None and n_spans >= max_spans:
                break                         # cap reached: this reference contributes nothing
            got += 1
            n_refs += 1
            if max_spans is not None and n_spans + spans > max_spans:
                # Count only as many of this reference's spans as the cap allows, taking
                # them in the order the extractor emitted them. The span-based rates then
                # rest on exactly `max_spans` judgements; the word-based rate keeps this
                # reference's full coverage judgement, which is independent of how many of
                # its spans are counted.
                keep = max(0, max_spans - n_spans)
                ids = [u["unit_id"] for u in items[item_id].get("units", [])][:keep]
                spans = len(ids)
                ung &= set(ids)
                non &= set(ids)
            n_spans += spans
            n_grounded += spans - len(ung)
            n_excess += len(non)
            n_left = len(r.get("left_out") or [])
            n_asked += len(r.get("judged") or [])
            tp += r.get("n_words", 0) - n_left
            fn += len(r.get("missed") or [])
        if got:
            who.append(f"{annotator} ({got})")
    if not n_refs:
        return None

    # WMT is one row per MQM release, not per language: the campaign and direction are
    # what identify the corpus, and meta.slt_model carries the release key for it.
    label = DATASET_LABEL.get((meta.get("dataset"), meta.get("lang")))
    if label is None and meta.get("dataset") == "wmt":
        key = str(meta.get("slt_model") or "")
        label = f"WMT {key[3:5]} ({key.split('.')[-1]})" if key.startswith("wmt") else f"WMT ({key})"
    return {"label": label or f"{meta.get('dataset')} ({meta.get('lang')})",
            "pack": name, "pack_id": meta.get("pack_id"), "annotators": who,
            "n_refs": n_refs, "n_spans": n_spans, "n_words": tp + fn, "n_asked": n_asked,
            "grounded": n_grounded, "excess": n_excess, "fn": fn,
            "grounding_rate": 100 * n_grounded / n_spans if n_spans else None,
            "excess_rate": 100 * n_excess / n_grounded if n_grounded else None,
            "missed_rate": 100 * fn / (tp + fn) if (tp + fn) else None}


def merge_rows(rows: List[Dict]) -> List[Dict]:
    """Pool packs of the same (dataset, lang) into one row.

    Reaching a span target takes more references than one pack holds, and a pack cannot
    grow: pack_id hashes the items, and the annotation store refuses a mismatch. So the
    annotation continues in a second pack drawn disjointly (--exclude-pack) and the
    counts are summed HERE. Summing counts is the right operation because every rate in
    this table is a ratio of counts over one denominator; pooling the ratios instead
    would weight a 20-reference pack the same as a 300-reference one."""
    out: Dict[str, Dict] = {}
    for r in rows:
        m = out.get(r["label"])
        if m is None:
            out[r["label"]] = {**r, "packs": [r["pack"]]}
            continue
        for k in ("n_refs", "n_spans", "n_words", "n_asked", "grounded", "excess", "fn"):
            m[k] += r[k]
        m["packs"].append(r["pack"])
        m["annotators"] += r["annotators"]
    for m in out.values():
        m["grounding_rate"] = 100 * m["grounded"] / m["n_spans"] if m["n_spans"] else None
        m["excess_rate"] = 100 * m["excess"] / m["grounded"] if m["grounded"] else None
        m["missed_rate"] = 100 * m["fn"] / m["n_words"] if m["n_words"] else None
    return list(out.values())


def pool_all(rows: List[Dict], label: str) -> Dict:
    """One row pooling every dataset: the headline number.

    Counts are summed, not rates averaged: the four corpora contribute very different
    numbers of spans per reference (WMT references run to 22 words, OPUS-Parcus to 6), so
    averaging the per-dataset rates would silently weight a short-sentence corpus as
    heavily as a long-sentence one. Summing counts makes the headline exactly "of every
    span we judged, this share was grounded"."""
    out = {"label": label, "packs": [], "annotators": [], "pack": label, "pack_id": "",
           "n_refs": 0, "n_spans": 0, "n_words": 0, "n_asked": 0,
           "grounded": 0, "excess": 0, "fn": 0}
    for r in rows:
        for k in ("n_refs", "n_spans", "n_words", "n_asked", "grounded", "excess", "fn"):
            out[k] += r[k]
        out["packs"] += r.get("packs") or [r["pack"]]
        out["annotators"] += r["annotators"]
    out["grounding_rate"] = 100 * out["grounded"] / out["n_spans"] if out["n_spans"] else None
    out["excess_rate"] = 100 * out["excess"] / out["grounded"] if out["grounded"] else None
    out["missed_rate"] = 100 * out["fn"] / out["n_words"] if out["n_words"] else None
    return out


def _cell(k: int, n: int) -> str:
    """rate [lo, hi] as LaTeX, where k is the count the column is ABOUT: grounded spans
    for the grounding rate, excess spans and missed words for the two failure rates. The
    Wilson interval is then the interval of the number actually quoted."""
    if not n:
        return "--"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}~{{\\scriptsize [{lo:.1f}, {hi:.1f}]}}"


def _caption(rows: List[Dict], pooled: Optional[Dict], max_spans: Optional[int]) -> str:
    """The caption, stated against the numbers actually in the table.

    Written here rather than kept as a constant because two of its clauses depend on the
    data: whether a span cap is in force (which changes what the pooled row means), and
    whether any ungrounded span was seen at all (a claim worth making explicitly when the
    grounding column is a column of 100s, and one that must not be made when it is not)."""
    n_w = pooled["n_words"] if pooled else sum(r["n_words"] for r in rows)
    n_r = pooled["n_refs"] if pooled else sum(r["n_refs"] for r in rows)
    n_s = pooled["n_spans"] if pooled else sum(r["n_spans"] for r in rows)
    cap = (f" Each dataset is capped at its first {max_spans} judged spans, in annotation "
           f"order, so every corpus carries equal weight in the pooled row."
           if max_spans else "")
    clean = (f" No ungrounded span was observed in {n_s}."
             if pooled and pooled["grounded"] == pooled["n_spans"] else "")
    langs = {r["label"].rsplit("(", 1)[-1].rstrip(")") for r in rows}
    tok = (" \\emph{Missed} is a rate over content words and is not directly comparable "
           "across rows, since Chinese is tokenised by character and the other corpora by "
           "whitespace; \\emph{Grounding} and \\emph{Excess} are over spans and compare "
           "directly." if "zh" in langs and len(langs) > 1 else "")
    return (r"\caption{Human evaluation of content-unit extraction by one judge over "
            rf"{n_s} spans, {n_r} references and {n_w} reference content words.{cap} "
            r"\emph{Grounding} is the share of extracted spans that occur in the "
            r"reference; \emph{Excess} the share of \emph{grounded} spans carrying no "
            r"content a translation could lose; \emph{Missed} the share of reference "
            r"content words that no span covers. Each rate has its own denominator --- "
            r"spans for the first two, content words for the third --- so they are "
            r"reported separately and never combined into a single score. Subscripts are "
            r"Wilson 95\% intervals: for a rate that should be high the lower bound is "
            r"the conservative reading, for one that should be low the upper bound is."
            rf"{clean}{tok}" + "}")


def render_latex(rows: List[Dict], pooled: Optional[Dict] = None,
                 max_spans: Optional[int] = None) -> str:
    """Pooled headline first, then the same three rates decomposed per dataset in a
    smaller font as secondary information."""
    L = [r"\begin{table}[!h]", r"\centering",
         r"\setlength{\tabcolsep}{4pt}",
         _caption(rows, pooled, max_spans),
         r"\label{tab:unit_extraction_human}",
         r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"\textbf{Dataset} & $n_{\mathrm{ref}}$ & $n_{\mathrm{span}}$ & "
         r"\textbf{Grounding} $\uparrow$ & \textbf{Excess} $\downarrow$ & "
         r"\textbf{Missed} $\downarrow$ \\", r"\midrule"]
    if pooled:
        L.append(f"  \\textbf{{{pooled['label']}}} & {pooled['n_refs']} & "
                 f"{pooled['n_spans']} & "
                 f"{_cell(pooled['grounded'], pooled['n_spans'])} & "
                 f"{_cell(pooled['excess'], pooled['grounded'])} & "
                 f"{_cell(pooled['fn'], pooled['n_words'])} \\\\")
        L.append(r"\midrule")
    small = lambda t: "{\\scriptsize " + t + "}"
    for r in rows:
        L.append("  " + " & ".join([
            small(r["label"]), small(str(r["n_refs"])), small(str(r["n_spans"])),
            small(_cell(r["grounded"], r["n_spans"])),
            small(_cell(r["excess"], r["grounded"])),
            small(_cell(r["fn"], r["n_words"]))]) + " \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def render_text(rows: List[Dict]) -> str:
    L = [f"  {'Dataset':<20} {'n_ref':>5} {'n_span':>6} {'n_word':>6}   "
         f"{'Grounding UP':<26}{'Excess DOWN':<26}{'Missed DOWN':<26}",
         "  " + "-" * 116]
    for r in rows:
        L.append(f"  {r['label']:<20} {r['n_refs']:>5} {r['n_spans']:>6} {r['n_words']:>6}   "
                 f"{_plain(r['grounded'], r['n_spans']):<26}"
                 f"{_plain(r['excess'], r['grounded']):<26}"
                 f"{_plain(r['fn'], r['n_words']):<26}")
    L.append("")
    for r in rows:
        L.append(f"  {r['label']}: {r['n_refs']} references over "
                 f"{len(r.get('packs') or [r['pack']])} pack(s) "
                 f"[{', '.join(r.get('packs') or [r['pack']])}], "
                 f"annotators {', '.join(r['annotators'])}, "
                 f"{r['n_asked']} uncarried words ruled on")
    return "\n".join(L)


def render_progress(rows: List[Dict], target: int) -> str:
    """Spans judged against a target, and what is left, per dataset."""
    L = ["", f"  PROGRESS towards {target} spans"]
    for r in rows:
        done, per_ref = r["n_spans"], r["n_spans"] / max(1, r["n_refs"])
        left = max(0, target - done)
        bar = "#" * int(24 * min(1.0, done / target))
        L.append(f"    {r['label']:<20} {done:>5}/{target}  {bar:<24} "
                 + ("complete" if not left else
                    f"{left} to go, about {left / per_ref:.0f} more references "
                    f"at {per_ref:.2f} spans/ref"))
    return "\n".join(L)


def _plain(k: int, n: int) -> str:
    if not n:
        return "--"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:5.1f}% [{lo:4.1f},{hi:4.1f}] {k}/{n}"


def main() -> None:
    p = argparse.ArgumentParser(description="Stage-1 extraction rates as a LaTeX table.")
    p.add_argument("--pack", type=Path, nargs="+", default=None,
                   help="Packs to include, one row each (default: every annotated pack).")
    p.add_argument("--max-spans", type=int, default=None,
                   help="Cap each dataset at its first N judged spans, so every dataset "
                        "carries equal weight in the pooled row. Spans are taken in "
                        "annotation order; the word-based missed rate keeps the full "
                        "coverage judgement of every reference touched.")
    p.add_argument("--annotator", nargs="+", default=None,
                   help="Restrict to these annotators (default: pool everyone).")
    p.add_argument("--pooled-label", default="All datasets",
                   help="Label for the pooled headline row.")
    p.add_argument("--target", type=int, default=None,
                   help="Print progress towards this many judged spans, per dataset.")
    p.add_argument("--out", type=Path, default=None,
                   help="Where to write the .tex (default: alongside the first pack's "
                        "annotations, as extraction_table.tex).")
    args = p.parse_args()

    paths = args.pack or sorted(PACKS_DIR.glob("*/pack.json"))
    rows = [r for r in (row_for(Path(q), args.annotator, args.max_spans) for q in paths) if r]
    if not rows:
        raise SystemExit("No stage-1 annotations in the current rubric found. Run "
                         "run_eval.py --stage unit_extraction first.")
    rows = merge_rows(rows)
    rows.sort(key=lambda r: order_key(r["label"]))
    pooled = pool_all(rows, args.pooled_label) if len(rows) > 1 else None

    text = render_text(([pooled] if pooled else []) + rows)
    latex = render_latex(rows, pooled, args.max_spans)
    if args.target:
        text += "\n" + render_progress(rows, args.target)
    print(text + "\n\n" + latex)
    out = args.out or (ANNOTATIONS_DIR / rows[0]["pack"] / "extraction_table.tex")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(latex + "\n", encoding="utf-8")
    out.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(f"\n-> {out}\n-> {out.with_suffix('.txt')}\n-> {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
