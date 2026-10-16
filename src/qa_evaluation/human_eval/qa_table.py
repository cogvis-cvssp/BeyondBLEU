#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# qa_table.py: stages 2 and 3 as paper tables: one row per dataset, pooled row first.
#
# Reads the annotation files directly rather than report.json, because reaching a
# per-dataset target takes more references than one pack holds and a pack cannot grow
# (pack_id hashes the items, and the store refuses a mismatch). Judgements for one
# dataset therefore live across several packs and have to be summed here, summing
# COUNTS, not averaging rates, so a 25-item pack does not weigh the same as a 50-item one.
#
#   python src/qa_evaluation/human_eval/qa_table.py                       # both stages
#   python src/qa_evaluation/human_eval/qa_table.py --max-items 50        # equal weight per dataset
# -----------------------------------------------------------------------------

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ANNOTATIONS_DIR, PACKS_DIR, TABLES_DIR, load_pack, stage_items, wilson  # noqa: E402
from extraction_table import DATASET_LABEL, order_key  # noqa: E402


def _label(meta: Dict) -> str:
    lab = DATASET_LABEL.get((meta.get("dataset"), meta.get("lang")))
    if lab is None and meta.get("dataset") == "wmt":
        key = str(meta.get("slt_model") or "")
        lab = f"WMT {key[3:5]} ({key.split('.')[-1]})" if key.startswith("wmt") else f"WMT ({key})"
    return lab or f"{meta.get('dataset')} ({meta.get('lang')})"


def collect(stage: str, max_items: Optional[int], annotators: Optional[List[str]]) -> Dict[str, Counter]:
    """Per-dataset counters for one stage, pooled over every pack of that dataset."""
    out: Dict[str, Counter] = defaultdict(Counter)
    for f in sorted(PACKS_DIR.glob("*/pack.json")):
        pack, name = load_pack(f)
        items = {i["item_id"]: i for i in stage_items(pack, stage)}
        if not items:
            continue
        ds = _label(pack.get("meta", {}))
        for path in sorted((ANNOTATIONS_DIR / name).glob(f"{stage}__*.json")):
            who = path.stem.split("__", 1)[1]
            if annotators and who not in annotators:
                continue
            answered = sorted(json.loads(path.read_text(encoding="utf-8"))
                              .get("responses", {}).items(),
                              key=lambda kv: kv[1].get("_ts") or "")
            c = out[ds]
            for iid, r in answered:
                it = items.get(iid)
                if it is None:
                    continue
                if max_items and c["n"] >= max_items:
                    break
                if stage == "question_generation":
                    if not r.get("tests_unit"):
                        continue
                    c["n"] += 1
                    c["tests"] += r["tests_unit"] == "h"
                    c["answerable"] += r["answerable"] == "y"
                    c["binding"] += r.get("grounded_binding") == "y"
                    c["wellformed"] += r["wellformed"] == "y"
                    # tests_unit excluded on purpose; see human_eval_question_generation
                    c["usable"] += (r["answerable"] == "y" and r["wellformed"] == "y"
                                    and r.get("grounded_binding") == "y")
                    c["tests_m"] += r["tests_unit"] == "m"
                    c["tests_l"] += r["tests_unit"] == "l"
                else:
                    if not r.get("key_accuracy"):
                        continue
                    c["n"] += 1
                    c["key"] += r["key_accuracy"] == "h"
                    c["valid"] += r.get("blind_choice") == it["gold_index"]
                    codes = list((r.get("distractors") or {}).values())
                    c["dist"] += len(codes)
                    c["dist_ok"] += sum(1 for x in codes if x == "o")
                    c["ambig"] += any(x in ("a", "s") for x in codes)
                    c["clean"] += r["key_accuracy"] == "h" and bool(codes) and all(x == "o" for x in codes)
                    if r.get("closed_book_choice") is not None and not r.get("closed_book_contaminated"):
                        c["cb_n"] += 1
                        c["cb_hit"] += r["closed_book_choice"] == it["gold_index"]
    return out


SPECS = {
    "question_generation": ("Question generation",
        [("Usable", "usable", "n", "up"), ("Tests unit", "tests", "n", "up"),
         ("Answerable", "answerable", "n", "up"), ("Binding", "binding", "n", "up"),
         ("Well formed", "wellformed", "n", "up")]),
    "answer_options": ("Answer options",
        [("Guessable", "cb_hit", "cb_n", "down"), ("Validity", "valid", "n", "up"),
         ("Key correct", "key", "n", "up"), ("Sound distr.", "dist_ok", "dist", "up"),
         ("Clean item", "clean", "n", "up")]),
}


def _pool(per: Dict[str, Counter]) -> Counter:
    tot = Counter()
    for c in per.values():
        tot.update(c)
    return tot


def render(stage: str, per: Dict[str, Counter], max_items: Optional[int]) -> str:
    title, cols = SPECS[stage]
    pooled = _pool(per)
    rows = [("All datasets", pooled)] + sorted(per.items(), key=lambda kv: order_key(kv[0]))
    L = [f"  {title}" + (f"  (first {max_items} items per dataset)" if max_items else ""),
         f"  {'Dataset':<20}{'n':>5}   " + "".join(f"{c[0]:>22}" for c in cols),
         "  " + "-" * (28 + 22 * len(cols))]
    for lab, c in rows:
        cells = ""
        for _name, kf, nf, _d in cols:
            k, n = c[kf], c[nf]
            if not n:
                cells += f"{'--':>22}"
                continue
            lo, hi = wilson(k, n)
            cells += f"{100 * k / n:>8.1f}% [{lo:4.1f},{hi:5.1f}]"
        L.append(f"  {lab:<20}{c['n']:>5}   {cells}")
    return "\n".join(L)


def render_latex(stage: str, per: Dict[str, Counter], max_items: Optional[int],
                 label: str) -> str:
    title, cols = SPECS[stage]
    pooled = _pool(per)
    arrows = {"up": r"$\uparrow$", "down": r"$\downarrow$"}
    cap = (f" Each dataset is capped at its first {max_items} judged items, in annotation "
           f"order, so every corpus carries equal weight in the pooled row." if max_items else "")
    L = [r"\begin{table*}[!t]", r"\centering", r"\small",
         rf"\caption{{Human evaluation of {title.lower()} by one judge.{cap} Subscripts are "
         r"Wilson 95\% intervals. $\uparrow$ marks a rate that should be high, $\downarrow$ "
         r"one that should be low; each rate is over its own denominator, given in the "
         r"column description.}",
         rf"\label{{{label}}}",
         r"\begin{tabular}{lr" + "c" * len(cols) + "}", r"\toprule",
         r"Dataset & $n$ & " + " & ".join(f"{c[0]} {arrows[c[3]]}" for c in cols) + r" \\",
         r"\midrule"]

    def cells(c: Counter, bold: bool) -> str:
        out = []
        for _name, kf, nf, _d in cols:
            k, n = c[kf], c[nf]
            if not n:
                out.append("--")
                continue
            lo, hi = wilson(k, n)
            body = f"${100 * k / n:.1f}_{{[{lo:.1f},\\,{hi:.1f}]}}$"
            out.append(f"\\textbf{{{body}}}" if bold else body)
        return " & ".join(out)

    L.append(rf"  \textbf{{Average All Datasets}} & \textbf{{{pooled['n']}}} & "
             + cells(pooled, True) + r" \\")
    L.append(r"\midrule")
    for lab, c in sorted(per.items(), key=lambda kv: order_key(kv[0])):
        L.append(f"  {lab} & {c['n']} & " + cells(c, False) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser(description="Stages 2 and 3 as per-dataset paper tables.")
    p.add_argument("--stage", nargs="+", default=list(SPECS), choices=list(SPECS))
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--annotator", nargs="+", default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    out_dir = args.out_dir or TABLES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for stage in args.stage:
        per = collect(stage, args.max_items, args.annotator)
        if not per:
            print(f"({stage}: no annotations)")
            continue
        txt = render(stage, per, args.max_items)
        tex = render_latex(stage, per, args.max_items, f"tab:human_{stage}")
        print(txt + "\n")
        (out_dir / f"{stage}.txt").write_text(txt + "\n", encoding="utf-8")
        (out_dir / f"{stage}.tex").write_text(tex + "\n", encoding="utf-8")
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
