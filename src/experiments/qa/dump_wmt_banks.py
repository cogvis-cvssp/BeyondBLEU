#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# dump_wmt_banks.py: write out the QC-admitted question bank for each WMT test set,
# WITHOUT re-running the answering stage.
#
# WHY NOT `metric_agreement_history --dump-bank`. That flag works, but it is attached to
# the full experiment: it re-scores every (system, segment), which is 10-35x more LLM
# calls than the bank needs and contends for the GPU with anything else running. The
# bank depends ONLY on the references (build_question_bank takes `segments`, never
# `systems`), so generation + QC can be replayed on its own. Everything is served from
# the existing cache.jsonl, so this makes no new LLM calls when the cache is complete.
#
# VERIFIED IDENTICAL to the full path: on newstest2011.en-de this reproduces 1864
# admitted questions over the same 250 segments, matching `n_questions_admitted` in
# metric_agreement_history/<model>/results.json exactly.
#
# The sampled segments must match the run whose cache is being reused, so
# --segments-per-set / --seed / --n-questions default to whatever that run's
# results.json meta records rather than to the CLI defaults, which differ
# (segments_per_set is 200 by default but the shipped run used 250).
#
# OUTPUT: <out-dir>/questions_<key>.jsonl   one JSON record per admitted question
#
# USAGE
#   python src/experiments/qa/dump_wmt_banks.py --model qwen2.5-32b
#   python src/experiments/qa/dump_wmt_banks.py --keys wmt24.ja-zh newstest2019.en-de
# -----------------------------------------------------------------------------

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bootstrap  # noqa: E402

from registry import load_aux_prompts, load_prompt_set, unit_prompt_texts
from teacher_primitives import (  # noqa: E402  # type: ignore[import-not-found]
    LLMCache, VLLM_BASE_URL,
)
from qa_generation import build_question_bank  # noqa: E402  # type: ignore[import-not-found]
from invariance import InvarianceConfig  # noqa: E402  # type: ignore[import-not-found]
from wmt_system_outputs import (  # noqa: E402  # type: ignore[import-not-found]
    ERA_ARCHIVE, ERA_MQM, WMTSystemOutputLoader,
)

REPO = Path(__file__).resolve().parents[3]
HIST_ROOT = REPO / "results" / "main" / "metric_agreement_history"
ARCHIVE_DIR = bootstrap.DATA_ROOT / "external" / "wmt" / "wmt-system-outputs"
DEFAULT_PAIRS = ["en-de", "zh-en", "en-zh", "en-ru", "en-es", "he-en", "ja-zh",
                 "de-en", "cs-en", "ru-en"]


def sample_segments(testset, n: int, seed: int) -> List[int]:
    """Same nested, seeded sample the history experiment draws (see its _sample)."""
    import random
    segs = sorted(testset.reference)
    if not n or n >= len(segs):
        return segs
    order = segs[:]
    random.Random(seed).shuffle(order)
    return sorted(order[:n])


def main() -> int:
    p = argparse.ArgumentParser(
        description="Dump QC-admitted WMT question banks from cache (no answering).")
    p.add_argument("--model", default="qwen2.5-32b")
    p.add_argument("--keys", nargs="*", default=None, help="Test-set keys (default all).")
    p.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS)
    p.add_argument("--hist-dir", type=Path, default=None,
                   help="Run whose cache + settings to reuse "
                        "(default results/main/metric_agreement_history/<model>).")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Where to write questions_<key>.jsonl (default <hist-dir>/banks).")
    p.add_argument("--backend-url", default=None)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--n-questions", type=int, default=None,
                   help="Override the cached run's n_questions cap. Only meaningful "
                        "together with --second-extract: without more facets the extra "
                        "budget cannot be filled (only 15.9%% of segments reach the "
                        "current cap of 10).")
    args = p.parse_args()

    hist_dir = args.hist_dir or (HIST_ROOT / args.model)
    results = bootstrap.require(hist_dir / "results.json",
                               "metric_agreement_history results.json")
    cache_path = bootstrap.require(hist_dir / "cache.jsonl",
                                  "metric_agreement_history cache.jsonl")
    meta = json.loads(results.read_text())["meta"]
    out_dir = args.out_dir or (hist_dir / "banks")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Mirror the cached run's settings exactly -- a different sample or question count
    # would miss the cache and start issuing real LLM calls.
    n_seg = int(meta.get("segments_per_set", 250))
    seed = int(meta.get("seed", 42))
    n_questions = (args.n_questions if args.n_questions is not None
                   else int(meta.get("n_questions", 10)))
    cfg = InvarianceConfig(n_questions=n_questions,
                           seed=seed, concurrency=args.concurrency)
    gen_model = meta.get("gen_model", args.model)
    print(f"reusing settings from {results}:\n"
          f"  segments_per_set={n_seg} seed={seed} n_questions={cfg.n_questions}")
    if args.n_questions is not None:
        print(f"  !! n_questions OVERRIDDEN to {n_questions} "
              f"(cached run used {meta.get('n_questions')})")

    url = args.backend_url or VLLM_BASE_URL
    cache = LLMCache(cache_path, url, backend="vllm")
    aux = load_aux_prompts()

    loader = WMTSystemOutputLoader(ARCHIVE_DIR, mqm_root=bootstrap.WMT_MQM_DIR)
    testsets = loader.load_testsets(pairs=args.pairs,
                                    eras=(ERA_ARCHIVE, ERA_MQM))
    if args.keys:
        want = set(args.keys)
        testsets = [t for t in testsets if t.key in want]
    print(f"  {len(testsets)} test sets")

    written: List[dict] = []
    for i, t in enumerate(testsets, start=1):
        dest = out_dir / f"questions_{t.key}.jsonl"
        if dest.exists():
            print(f"[{i}/{len(testsets)}] {t.key}: exists, skipping")
            written.append({"key": t.key, "target": t.target, "path": str(dest)})
            continue
        segs = sample_segments(t, n_seg, seed)
        segments = [{"seg_id": str(s), "reference": t.reference[s], "set": t.key,
                     "pair": t.key, "line": j, "source": ""}
                    for j, s in enumerate(segs) if t.reference.get(s, "").strip()]
        prompts = load_prompt_set(t.target)
        t0 = time.time()
        bank, n_gen = build_question_bank(
            cache, gen_model, segments, cfg.n_questions, cfg.concurrency,
            desc=f"{t.key} gen+QC",
            answer_prompt=prompts.answerer,
            n_options=cfg.n_options,
            not_stated=prompts.not_stated,
            world_knowledge_probe=cfg.world_knowledge_probe,
            ambiguity_gate=cfg.ambiguity_gate,
            ambiguity_prompt=aux["ambiguity"],
            unit_prompts=unit_prompt_texts(prompts))
        dest.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n"
                                for q in bank), encoding="utf-8")
        print(f"[{i}/{len(testsets)}] {t.key} ({t.target}): admitted {len(bank)}/{n_gen} "
              f"over {len(segments)} refs in {time.time()-t0:.0f}s -> {dest.name}")
        written.append({"key": t.key, "target": t.target, "path": str(dest),
                        "n_admitted": len(bank), "n_generated": n_gen})

    (out_dir / "MANIFEST.json").write_text(json.dumps(
        {"model": args.model, "settings": {
            "segments_per_set": n_seg, "seed": seed,
            "n_questions": cfg.n_questions}, "banks": written}, indent=1) + "\n")
    print(f"\nWrote {len(written)} banks -> {out_dir}")
    print("Next: qa_content_coverage.py --bank <key>:<target>:<path> ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
