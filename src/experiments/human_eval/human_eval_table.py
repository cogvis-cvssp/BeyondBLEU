#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# human_eval_table.py: the human evaluation (Tab. human_eval) as ONE transposed
# table: datasets across the columns, checks down the rows.
#
# Transposed because the checks are the thing being compared and there are many more
# of them than datasets: a wide table of four columns reads, a tall one does not. It
# also lets the three stages sit in one table with a denominator row each, which
# matters because they differ: spans, content words, questions and items per dataset
# are different bases.
#
#   python src/experiments/human_eval/human_eval_table.py --max-spans 100 --max-items 50
# -----------------------------------------------------------------------------

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bootstrap  # noqa: F401,E402  (puts src/qa_evaluation/human_eval on sys.path)
from common import ANNOTATIONS_DIR, PACKS_DIR, TABLES_DIR, wilson  # noqa: E402
from extraction_table import merge_rows, order_key, row_for  # noqa: E402
from qa_table import collect  # noqa: E402

# (group, label, numerator key, denominator key, direction); "n" rows have no direction.
GROUPS: List[Tuple[str, List[Tuple[str, str, str, Optional[str]]]]] = [
    ("Content-unit extraction", [
        ("spans judged", "n_spans", "", None),
        ("Grounding", "grounded", "n_spans", "up"),
        ("Excess", "excess", "grounded", "down"),
        ("reference content words", "n_words", "", None),
        ("Missed", "fn", "n_words", "down"),
    ]),
    ("Question generation", [
        ("questions judged", "n", "", None),
        ("Usable", "usable", "n", "up"),
        ("Answerable", "answerable", "n", "up"),
        ("Grounded binding", "binding", "n", "up"),
        ("Well formed", "wellformed", "n", "up"),
        ("Anchored on its own unit", "tests", "n", "up"),
    ]),
    ("Answer options", [
        ("items judged", "n", "", None),
        ("Guessable closed book", "cb_hit", "cb_n", "down"),
        ("Item validity", "valid", "n", "up"),
        ("Key correct", "key", "n", "up"),
        ("Sound distractors", "dist_ok", "dist", "up"),
        ("Clean item", "clean", "n", "up"),
    ]),
]
# Column headers are abbreviated in LaTeX only: the full names overflow a two-column
# table* by ~36pt, and the text rendering has no such constraint.
SHORT = {"CSL-Daily (zh)": "CSL (zh)", "OPUS-Parcus (en)": "OPUS-P (en)",
         "Phoenix-2014T (de)": "Phoenix (de)", "WMT 23 (zh-en)": "WMT23 (zh-en)"}

SOURCE = {"Content-unit extraction": "extract", "Question generation": "question_generation",
          "Answer options": "answer_options"}


def gather(max_spans: Optional[int], max_items: Optional[int],
           annotators: Optional[List[str]]) -> Tuple[List[str], Dict[str, Dict[str, Dict]]]:
    """{source: {dataset: counters}} plus the dataset order, pooled column included."""
    ext = merge_rows([r for r in (row_for(f, annotators, max_spans)
                                  for f in sorted(PACKS_DIR.glob("*/pack.json"))) if r])
    data: Dict[str, Dict[str, Dict]] = {"extract": {r["label"]: r for r in ext}}
    for stage in ("question_generation", "answer_options"):
        data[stage] = dict(collect(stage, max_items, annotators))
    names = sorted({d for src in data.values() for d in src}, key=order_key)
    # Pool by summing counts, never by averaging rates: the corpora contribute different
    # numbers of spans per reference, so averaging would weight a short-sentence corpus
    # as heavily as a long one.
    for src, per in data.items():
        tot: Dict[str, int] = {}
        for d in names:
            for k, v in (per.get(d) or {}).items():
                if isinstance(v, int):
                    tot[k] = tot.get(k, 0) + v
        per["All"] = tot
    return ["All"] + names, data


def _cell(c: Dict, num: str, den: str, latex: bool) -> str:
    if not den:                                   # a denominator row: a bare count
        v = c.get(num) or 0
        return f"\\textbf{{{v}}}" if latex and False else str(v)
    k, n = c.get(num) or 0, c.get(den) or 0
    if not n:
        return "--"
    lo, hi = wilson(k, n)
    if latex:
        return f"${100 * k / n:.1f}_{{[{lo:.1f},\\,{hi:.1f}]}}$"
    return f"{100 * k / n:5.1f} [{lo:4.1f},{hi:5.1f}]"


def render(names: List[str], data, latex: bool, max_spans, max_items, label: str) -> str:
    arrow = {"up": r"$\uparrow$", "down": r"$\downarrow$"} if latex else {"up": "^", "down": "v"}
    if not latex:
        L = [f"  {'Check':<28}" + "".join(f"{d[:20]:>22}" for d in names),
             "  " + "-" * (28 + 22 * len(names))]
        for group, rows in GROUPS:
            L.append(f"  {group}")
            for lab, num, den, dr in rows:
                cells = "".join(f"{_cell(data[SOURCE[group]].get(d) or {}, num, den, False):>22}"
                                for d in names)
                tag = f" {arrow[dr]}" if dr else ""
                L.append(f"    {lab + tag:<26}{cells}")
        return "\n".join(L)

    cap = ("Each dataset is capped at its first "
           + " and ".join(x for x in ([f"{max_spans} judged spans"] if max_spans else [])
                          + ([f"{max_items} judged questions and items"] if max_items else []))
           + ", in annotation order, so every corpus carries equal weight in the pooled "
             "column. ") if (max_spans or max_items) else ""
    L = [r"\begin{table*}[!t]", r"\centering", r"\scriptsize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\caption{Human evaluation of the question-generation pipeline by one judge. "
         + cap +
         r"Subscripts are Wilson 95\% intervals: for a rate that should be high "
         r"($\uparrow$) the lower bound is the conservative reading, for one that should "
         r"be low ($\downarrow$) the upper bound is. Each block states its own "
         r"denominator, since spans, content words, questions and items are four "
         r"different bases. \emph{Usable} deliberately excludes whether a question is "
         r"anchored on its own unit, which is a property of the extracted span rather "
         r"than of the question; that code is reported separately.}",
         rf"\label{{{label}}}",
         r"\begin{tabular}{l|c|" + "c" * (len(names) - 1) + "}", r"\toprule",
         r"Check & " + " & ".join((rf"\textbf{{{d}}}" if d == "All" else SHORT.get(d, d))
                                   for d in names)
         + r" \\"]
    for group, rows in GROUPS:
        L += [r"\midrule",
              rf"\multicolumn{{{len(names) + 1}}}{{l}}{{\textbf{{{group}}}}} \\",
              rf"\cmidrule(l){{1-{len(names) + 1}}}"]
        for lab, num, den, dr in rows:
            tag = f" {arrow[dr]}" if dr else ""
            cells = []
            for d in names:
                v = _cell(data[SOURCE[group]].get(d) or {}, num, den, True)
                cells.append(rf"\textbf{{{v}}}" if d == "All" else v)
            L.append(f"  {lab}{tag} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L)


def segmentation_summary(annotators: Optional[List[str]]) -> str:
    """The per-reference span-size judgement of stage 1 (about right / over- / under-
    segmented), pooled over every pack that carries it. Not a table row: it is judged
    once per reference rather than per span, and not on every dataset."""
    per: Dict[str, Counter] = {}
    for f in sorted(ANNOTATIONS_DIR.glob("*/unit_extraction__*.json")):
        if annotators and f.stem.split("__", 1)[1] not in annotators:
            continue
        resp = json.loads(f.read_text(encoding="utf-8")).get("responses", {})
        c = Counter(r["segmentation"] for r in resp.values() if r.get("segmentation"))
        if c:
            per.setdefault(f.parent.name, Counter()).update(c)
    tot = sum(per.values(), Counter())
    n = sum(tot.values())
    if not n:
        return ""
    lo, hi = wilson(tot["a"], n)
    return (f"Span size (per reference, {n} references in {', '.join(sorted(per))}): "
            f"about right {tot['a']}/{n} = {100 * tot['a'] / n:.1f}% [{lo:.1f}, {hi:.1f}], "
            f"over-segmented {tot['o']}, under-segmented {tot['u']}, both {tot['b']}")


def main() -> None:
    p = argparse.ArgumentParser(description="The human evaluation as one transposed table.")
    p.add_argument("--max-spans", type=int, default=None)
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--annotator", nargs="+", default=None)
    p.add_argument("--label", default="tab:human_eval")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    names, data = gather(args.max_spans, args.max_items, args.annotator)
    txt = render(names, data, False, args.max_spans, args.max_items, args.label)
    seg = segmentation_summary(args.annotator)
    txt += f"\n\n{seg}" if seg else ""
    tex = render(names, data, True, args.max_spans, args.max_items, args.label)
    print(txt)
    out = args.out_dir or TABLES_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "human_eval.txt").write_text(txt + "\n", encoding="utf-8")
    (out / "human_eval.tex").write_text(tex + "\n", encoding="utf-8")
    print(f"\n-> {out / 'human_eval.tex'}")


if __name__ == "__main__":
    main()
