#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# run_eval.py: the annotator's entry point.
#
# Walks the four stages of the human verification in order, resuming at the first
# unanswered item of each. Every response is written to disk the moment it is
# given, so quitting (:q), a dropped connection or a closed laptop costs at most
# the item in progress.
#
#   python src/experiments/human_eval/run_eval.py --annotator <name>
#   python src/experiments/human_eval/run_eval.py --annotator <name> --stage answer_quality
#   python src/experiments/human_eval/run_eval.py --annotator <name> --list
#   python src/experiments/human_eval/run_eval.py --annotator <name> --stage answer_quality --redo <item_id>
#
# Annotators should not read the pack file itself: it carries the gold answers and
# the LLM's choices that the answer-options and answer-quality stages withhold.
# -----------------------------------------------------------------------------

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bootstrap  # noqa: F401,E402  (puts src/qa_evaluation/human_eval on sys.path)

import human_eval_answer_options as s3      # noqa: E402
import human_eval_answer_quality as s5      # noqa: E402
import human_eval_unit_extraction as s1     # noqa: E402
import human_eval_question_generation as s2  # noqa: E402
from common import (  # noqa: E402
    Store, bold, cyan, dim, green, load_pack, run_annotation, stage_items, store_path, yellow,
)

# Pipeline order: unit extraction, question generation, answer options, answering.
STAGES = [s1, s2, s3, s5]
BY_NAME = {m.STAGE: m for m in STAGES}


def main() -> None:
    p = argparse.ArgumentParser(description="Human verification of the QA generation pipeline.")
    p.add_argument("--annotator", default=os.environ.get("USER", "anon"),
                   help="Annotator id; keys the annotation file (default: $USER).")
    p.add_argument("--stage", choices=list(BY_NAME) + ["all"], default="all")
    p.add_argument("--pack", type=Path, default=None, help="pack.json (default: the newest pack).")
    p.add_argument("--redo", nargs="+", default=None, help="Item ids to re-annotate.")
    p.add_argument("--list", action="store_true", help="Show progress and exit.")
    p.add_argument("--show-agreement", action="store_true",
                   help="Stage 5 only: show running alignment with the model in the "
                        "header. LEAKS the model's answer one item at a time, so "
                        "responses are stamped; the full summary prints when the stage "
                        "completes either way.")
    p.add_argument("--show-options", action="store_true",
                   help="Stage 2 only: reveal each question's answer options and key. "
                        "Anchors the judgement, so responses are stamped and the report "
                        "reports them apart. Needs prepare_samples --fill-options first.")
    args = p.parse_args()

    s2.SHOW_OPTIONS = args.show_options
    s5.SHOW_AGREEMENT = args.show_agreement
    pack, pack_name = load_pack(args.pack)
    meta = pack.get("meta", {})
    pack_id = meta.get("pack_id", "?")
    stages = [BY_NAME[args.stage]] if args.stage != "all" else STAGES

    print(f"\n{bold('QA pipeline: human verification')}")
    print(dim(f"pack {pack_name} ({pack_id}, {meta.get('mode')}, {meta.get('dataset')}/"
              f"{meta.get('lang')})   annotator {args.annotator}"))

    if args.list:
        for m in STAGES:
            items = stage_items(pack, m.STAGE)
            path = store_path(pack_name, m.STAGE, args.annotator)
            done = len(Store(path, m.STAGE, args.annotator, pack_id).responses) if path.exists() else 0
            state = green("done") if items and done >= len(items) else (
                yellow("partial") if done else dim("not started"))
            print(f"  {m.STAGE:<22} {done:>4}/{len(items):<4}  {state}")
        return

    for m in stages:
        items = stage_items(pack, m.STAGE)
        if not items:
            print(yellow(f"\n{m.TITLE}: no items in this pack, skipped."))
            continue
        store = Store(store_path(pack_name, m.STAGE, args.annotator), m.STAGE, args.annotator, pack_id)
        run_annotation(m.TITLE, m.STAGE, items, m.annotate, store, only=args.redo,
                       guidelines=getattr(m, "GUIDELINES", ""),
                       progress_fn=getattr(m, "progress", None))
        # Only when the stage is COMPLETE: a summary shown mid-way would leak the model's
        # answers into the items still to be judged.
        if hasattr(m, "summarize") and all(it["item_id"] in store for it in items):
            _out, summary_lines = m.summarize(items, store.responses)
            print(dim("\n" + "\n".join(summary_lines)))

    print(cyan(f"\nAnnotations: {store_path(pack_name, '<stage>', args.annotator).parent}"))
    print(dim("Aggregate with:  python src/experiments/human_eval/human_eval_table.py"))


if __name__ == "__main__":
    main()
