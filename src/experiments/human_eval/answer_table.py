#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# answer_table.py: stage 5 as a paper table (Tab. human_answer), human-model agreement
# on the answering step, split by what the passage is.
#
# The two conditions are never pooled into one agreement figure. On a REFERENCE passage
# the model is correct by construction (every admitted item passed the round-trip gate,
# which required the answerer to pick the key from the reference), so that column is a
# control on the judge and a pooled number would be half-composed of a condition in which
# the model cannot be wrong.
#
#   python src/experiments/human_eval/answer_table.py
# -----------------------------------------------------------------------------

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bootstrap  # noqa: F401,E402  (puts src/qa_evaluation/human_eval on sys.path)
from common import ANNOTATIONS_DIR, PACKS_DIR, TABLES_DIR, cohen_kappa, load_pack, stage_items, wilson  # noqa: E402
from extraction_table import DATASET_LABEL, order_key  # noqa: E402

KINDS = ("reference", "hypothesis")


def gather(annotators: Optional[List[str]]) -> Dict[str, Dict[str, Dict]]:
    out: Dict[str, Dict[str, Dict]] = {}
    for f in sorted(PACKS_DIR.glob("*/pack.json")):
        pack, name = load_pack(f)
        items = {i["item_id"]: i for i in stage_items(pack, "answer_quality")}
        if not items:
            continue
        lab = DATASET_LABEL.get((pack["meta"].get("dataset"), pack["meta"].get("lang")),
                                f"{pack['meta'].get('dataset')}")
        for path in sorted((ANNOTATIONS_DIR / name).glob("answer_quality__*.json")):
            who = path.stem.split("__", 1)[1]
            if annotators and who not in annotators:
                continue
            resp = json.loads(path.read_text(encoding="utf-8")).get("responses", {})
            per = out.setdefault(lab, {k: {"n": 0, "agree": 0, "hk": 0, "tk": 0,
                                           "hns": 0, "tns": 0, "first": 0, "pairs": []}
                                       for k in KINDS})
            for iid, r in resp.items():
                it = items.get(iid)
                if not it or r.get("choice") is None or it.get("teacher_choice") is None:
                    continue
                d = per[it.get("passage_kind", "hypothesis")]
                h, t, g = r["choice"], it["teacher_choice"], it["gold_index"]
                ns = len(it["options"]) - 1
                d["n"] += 1
                d["agree"] += h == t
                # As FIRST judged, before any revision made after the model's answer was
                # seen: the independent figure, which is the one an agreement claim rests on.
                d["first"] += r.get("choice_first", h) == t
                d["hk"] += h == g
                d["tk"] += t == g
                d["hns"] += h == ns
                d["tns"] += t == ns
                d["pairs"].append((h, t))
    return out


def _pool(per_ds: Dict[str, Dict[str, Dict]]) -> Dict[str, Dict]:
    tot = {k: {"n": 0, "agree": 0, "hk": 0, "tk": 0, "hns": 0, "tns": 0, "first": 0,
               "pairs": []} for k in KINDS}
    for per in per_ds.values():
        for k in KINDS:
            for m, v in per[k].items():
                tot[k][m] = tot[k][m] + v
    return tot


def _cells(d: Dict, latex: bool, bold: bool) -> str:
    if not d["n"]:
        return " & ".join(["--"] * 3)
    lo, hi = wilson(d["agree"], d["n"])
    kap = cohen_kappa(d["pairs"])
    rate = f"${100 * d['agree'] / d['n']:.1f}_{{[{lo:.1f},\\,{hi:.1f}]}}$" if latex \
        else f"{100 * d['agree'] / d['n']:5.1f} [{lo:4.1f},{hi:5.1f}]"
    k = "--" if kap is None else f"{kap:.2f}"
    if latex and bold:
        rate, k = f"\\textbf{{{rate}}}", f"\\textbf{{{k}}}"
    return f"{d['n']} & {rate} & {k}" if latex else f"{d['n']:>4} {rate} k={k:<5}"


def render_latex(per_ds, pooled, label: str) -> str:
    L = [r"\begin{table}[!t]", r"\centering", r"\small",
         r"\setlength{\tabcolsep}{4pt}",
         r"\caption{Human--model agreement on the answering step: the judge performs the "
         r"answerer's own task, given a passage, the question and its six options, with the "
         r"key and the model's choice withheld. \emph{Reference passage} is a control: the "
         r"model is correct there by construction, since every admitted item had to be "
         r"answerable from its reference to pass quality control, so the column measures "
         r"whether a person recovers the same answer from text that demonstrably contains "
         r"it. \emph{System translation} is the task the metric performs, on real decoder "
         r"output for references the judge had not seen. Subscripts are Wilson 95\% "
         r"intervals; $\kappa$ is Cohen's $\kappa$ over the six options.}",
         rf"\label{{{label}}}",
         r"\begin{tabular}{l|ccc|ccc}", r"\toprule",
         r" & \multicolumn{3}{c|}{Reference passage} & \multicolumn{3}{c}{System translation} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Dataset & $n$ & Agreement & $\kappa$ & $n$ & Agreement & $\kappa$ \\", r"\midrule",
         r"  \textbf{Average both datasets} & "
         + _cells(pooled["reference"], True, True) + " & "
         + _cells(pooled["hypothesis"], True, True) + r" \\", r"\midrule"]
    for lab in sorted(per_ds, key=order_key):
        L.append(f"  {lab} & " + _cells(per_ds[lab]["reference"], True, False) + " & "
                 + _cells(per_ds[lab]["hypothesis"], True, False) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 5 as a paper table.")
    p.add_argument("--annotator", nargs="+", default=None)
    p.add_argument("--label", default="tab:human_answer")
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    per_ds = gather(args.annotator)
    if not per_ds:
        raise SystemExit("no stage-5 annotations found")
    # The table's whole design is the two-condition contrast, so a dataset annotated in
    # only one condition (the earlier OPUS-Parcus pilot, hypothesis-only) does not belong
    # in it and would silently inflate the pooled row.
    dropped = {k: v for k, v in per_ds.items() if not all(v[c]["n"] for c in KINDS)}
    per_ds = {k: v for k, v in per_ds.items() if k not in dropped}
    if not per_ds:
        raise SystemExit("no dataset has both passage conditions annotated")
    for k, v in dropped.items():
        print(f"  (excluded {k}: only the "
              f"{[c for c in KINDS if v[c]['n']][0]} condition annotated, "
              f"n={sum(v[c]['n'] for c in KINDS)})")
    pooled = _pool(per_ds)
    # The counts the appendix prose quotes (judge vs key, 'not stated' choices) sit
    # beside the table in answer_quality.txt, since the annotations are not released.
    lines = []
    for lab, per in [("All datasets", pooled)] + sorted(per_ds.items(), key=lambda kv: order_key(kv[0])):
        for k in KINDS:
            d = per[k]
            lines.append(f"  {lab:<20}{k:<11}" + _cells(d, False, False)
                         + f" | vs key: judge {d['hk']}/{d['n']}, model {d['tk']}/{d['n']}"
                         + f" | 'not stated': judge {d['hns']}, model {d['tns']}"
                         + (f" | agreement as first judged {d['first']}/{d['n']}"
                            if d["first"] != d["agree"] else ""))
    print("\n".join(lines))
    out = args.out_dir or TABLES_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "answer_quality.tex").write_text(render_latex(per_ds, pooled, args.label) + "\n",
                                            encoding="utf-8")
    (out / "answer_quality.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n-> {out / 'answer_quality.tex'}\n-> {out / 'answer_quality.txt'}")


if __name__ == "__main__":
    main()
