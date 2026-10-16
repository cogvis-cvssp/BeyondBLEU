#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# mqm_error_decomposition.py: what does each metric correlate with?
#
# The mechanism half of the WMT study (2020-2024, where MQM gives typed expert labels).
# The history run (metric_agreement_history.py) measures how much BLEU-4 and QA agree;
# this explains WHY they diverge, against human error types. Its per-instance rows are
# also the 2020-2024 input to human_concordance.py (Fig. wmt).
#
# Three views, in decreasing order of how much weight they can carry:
#
#   1. THE 2x2 DIAGONAL. QA's failures split into ABSENT (the LLM said
#      `not stated` -> content dropped) and WRONG (the LLM picked another option ->
#      content changed). MQM independently labels `omission` and `mistranslation`. The
#      prediction is a diagonal: absent tracks omission, wrong tracks mistranslation,
#      each more strongly than the other. Specific and falsifiable.
#
#   2. THE CONTENT/SURFACE DISSOCIATION (segment level, thousands of instances). QA
#      should correlate with the content bucket and stay ~flat on surface; BLEU-4 should
#      do relatively better on surface. Two crossed comparisons, robust n.
#
#   3. MT vs HUMAN-REFERENCE GROUP MEANS. Expert MQM rates the rated human references
#      BEST while BLEU often ranks them WORST: the reference-divergence pathology.
#      QA should stay flat.
#
# NOT headlined: correlation against TOTAL MQM. Total MQM is dominated by fluency and
# style mass, so it tests neither claim; it is reported for completeness with a caveat.
# System-level grids are small-n (7-19 systems, SE ~ +-0.25 on tau) and are likewise
# reported but never leaned on.
#
# COMPUTE. This experiment SHARES the history run's cache and reference strings: the
# MQM-era references come from the MQM files in both experiments, so once the history
# run has covered the MQM-era test sets, every question bank here is a cache hit and only
# the join + statistics are new. Run the history run first and this is nearly free; run
# this first and it pays the generation cost instead.
#
# OUTPUTS (results/main/mqm_error_decomposition/<model>/):
#   tables.txt    the three views (text + LaTeX)
#   results.json  per-dataset grids, diagonal tests, group means, joined rows, meta
#   cache.jsonl   shared with the history run when --share-cache points at it
#
# USAGE (start vLLM first)
#   python src/experiments/qa/mqm_error_decomposition.py --dry-run
#   python src/experiments/qa/mqm_error_decomposition.py \
#       --segments-per-set 50 --max-systems 12 \
#       --share-cache results/main/metric_agreement_history/qwen2.5-32b
#   python src/experiments/qa/mqm_error_decomposition.py --report-only
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "bootstrap.py").exists())))  # locate src/ (robust to repo layout)
import bootstrap  # noqa: E402  (sets sys.path + data paths; must import first)

import json  # noqa: E402
import teacher_primitives as B  # noqa: E402  # type: ignore[import-not-found]
from teacher_primitives import LLMCache, VLLM_BASE_URL  # noqa: E402  # type: ignore[import-not-found]
from model_utils import detect_served_model  # noqa: E402  # type: ignore[import-not-found]
from decomposition import decomposition_alignment  # noqa: E402  # type: ignore[import-not-found]
from metrics import sentence_bleu_for_lang  # noqa: E402  # type: ignore[import-not-found]
from mqm_judgments import (  # noqa: E402  # type: ignore[import-not-found]
    HUMAN_REF,
    MT,
    MQMLoader,
    datasets_for,
    select_systems,
)
from registry import load_aux_prompts, load_prompt_set  # noqa: E402  # type: ignore[import-not-found]
from invariance import InvarianceConfig  # noqa: E402  # type: ignore[import-not-found]
from system_scoring import run_system_scoring  # noqa: E402  # type: ignore[import-not-found]
from reporting import (  # noqa: E402  # type: ignore[import-not-found]
    render_decomposition_latex,
    render_decomposition_text,
)
from compute_report import (  # noqa: E402  # type: ignore[import-not-found]
    build_compute_report,
    count_jsonl_lines,
    model_slug,
    snapshot_environment,
    write_compute_report,
)

OUT_DIR = bootstrap.REPO / "results" / "main" / "mqm_error_decomposition"
DEFAULT_PAIRS = ["en-de", "zh-en", "en-zh", "en-ru", "en-es", "he-en", "ja-zh"]


def _sample(reference, n: int, seed: int):
    """MUST match metric_agreement_history._sample: same nested shuffle, same seed, so
    the two experiments request question banks for identical segments and share cache."""
    segs = sorted(reference)
    if not n or n >= len(segs):
        return segs
    order = segs[:]
    random.Random(seed).shuffle(order)
    return sorted(order[:n])


def _write_outputs(run_dir: Path, meta: dict, datasets: list) -> None:
    rows = [{k: v for k, v in d.items() if k != "joined"} for d in datasets]
    text = (render_decomposition_text(rows) + "\n\n"
            + render_decomposition_latex(rows) + "\n")
    (run_dir / "tables.txt").write_text(text, encoding="utf-8")
    (run_dir / "results.json").write_text(
        json.dumps({"meta": meta, "datasets": datasets}, indent=2, ensure_ascii=False),
        encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(
        description="MQM error-type decomposition: what does each metric track?")
    p.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS)
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--segments-per-set", type=int, default=50,
                   help="MUST match the history run's value to share its cache.")
    p.add_argument("--max-systems", type=int, default=12,
                   help="MUST match the history run's value to share its cache.")
    p.add_argument("--n-questions", type=int, default=0,
                   help="Cap on admitted questions per reference (0 = uncapped, the default). "
                        "Scores aggregate over items globally, so a cap bounds cost only.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--backend-url", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--gen-model", default=None)
    p.add_argument("--reasoning-effort", "--effort", dest="effort",
                   choices=["low", "medium", "high", ""], default="low")
    p.add_argument("--mqm-dir", type=Path, default=bootstrap.WMT_MQM_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--share-cache", type=Path, default=None,
                   help="Read/write cache.jsonl in this directory instead of the run "
                        "dir. Point it at the history run's run dir to reuse its "
                        "question banks (identical references => every call hits). Do "
                        "NOT do this while the history run is still running: both processes "
                        "append to one file.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--fresh", action="store_true")
    args = p.parse_args()

    specs = datasets_for(pairs=None if args.datasets else args.pairs,
                        keys=args.datasets)
    if not specs:
        sys.exit(f"No MQM datasets matched pairs={args.pairs}.")
    bootstrap.require(args.mqm_dir, "WMT MQM human-judgment release")

    if args.dry_run:
        print(f"{len(specs)} MQM datasets | segments/set={args.segments_per_set} "
              f"max-systems={args.max_systems}")
        print(f"\n{'dataset':14s}{'yr':>5}{'pair':7s}{'tgt':>5}{'segs':>6}{'sys':>5}"
              f"{'href':>6}  ref system")
        for spec in specs:
            loader = MQMLoader(args.mqm_dir, spec)
            if not loader.path.exists():
                print(f"{spec.key:14s}  MISSING {loader.path}")
                continue
            ref = loader.reference_by_segment()
            segs = _sample(ref, args.segments_per_set, args.seed)
            sysmap = loader.systems(include=(MT, HUMAN_REF))
            print(f"{spec.key:14s}{spec.year:>5}{spec.pair:7s}{spec.target:>5}"
                  f"{len(segs):>6}{min(len(sysmap), args.max_systems or 99):>5}"
                  f"{spec.n_human_refs:>6}  {spec.ref_system}")
        return

    url = (args.backend_url or VLLM_BASE_URL).rstrip("/")
    B.VLLM_REASONING_EFFORT = args.effort
    model = args.model or detect_served_model(url)
    if not model:
        sys.exit(f"No served model at {url}. Start vLLM or pass --model.")
    gen_model = args.gen_model or model
    run_dir = args.out_dir / model_slug(model)
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.share_cache or run_dir
    cache_path = cache_dir / "cache.jsonl"
    results_path = run_dir / "results.json"

    if args.report_only:
        results = json.loads(results_path.read_text(encoding="utf-8"))
        _write_outputs(run_dir, results.get("meta", {}), results["datasets"])
        print((run_dir / "tables.txt").read_text(encoding="utf-8"))
        return

    datasets: list = []
    done: set = set()
    if args.fresh:
        for f in (results_path, run_dir / "tables.txt"):
            f.unlink(missing_ok=True)
        print("--fresh: wiped results (shared cache left intact).")
    elif results_path.exists():
        try:
            prior = json.loads(results_path.read_text(encoding="utf-8"))
            datasets = prior["datasets"]
            done = {d["key"] for d in datasets}
            pm = prior.get("meta") or {}
            changed = [(k, pm.get(k), v) for k, v in
                       (("segments_per_set", args.segments_per_set),
                        ("max_systems", args.max_systems),
                        ("n_questions", args.n_questions),
                        ("seed", args.seed))
                       if k in pm and pm.get(k) != v]
            if changed and done:
                lines = "\n".join(f"    {k}: stored {old!r} -> requested {new!r}"
                                   for k, old, new in changed)
                sys.exit(f"Stored results were produced with different settings:\n{lines}\n"
                         f"Resume matches on dataset name only, so continuing would report "
                         f"the OLD numbers. Re-run with --fresh (the shared LLM cache is "
                         f"kept, so nothing already computed is repaid).")
            if done:
                print(f"Resuming: {len(done)} datasets finalized, skipping.")
        except SystemExit:
            raise
        except Exception:                                       # noqa: BLE001
            datasets, done = [], set()

    aux = load_aux_prompts()
    cfg = InvarianceConfig(n_questions=args.n_questions, seed=args.seed,
                           concurrency=args.concurrency)
    env = snapshot_environment()
    calls_before = count_jsonl_lines(cache_path)
    cache = LLMCache(cache_path, url, backend="vllm")
    print(f"LLM: {model} @ {url}\nOut dir: {run_dir}\nCache: {cache_path}")
    t0 = time.time()
    meta = {"model": model, "gen_model": gen_model, "n_questions": args.n_questions,
            "segments_per_set": args.segments_per_set,
            "max_systems": args.max_systems, "seed": args.seed,
            "shared_cache": str(cache_path)}

    try:
        from tqdm import tqdm                                    # noqa: PLC0415
        outer = tqdm(total=len([s for s in specs if s.key not in done]),
                     desc="mqm datasets", unit="set", dynamic_ncols=True)
    except ImportError:
        outer = None

    for idx, spec in enumerate(specs, start=1):
        if spec.key in done:
            print(f"[{idx}/{len(specs)}] {spec.key} finalized, skipping.")
            continue
        loader = MQMLoader(args.mqm_dir, spec)
        if not loader.path.exists():
            print(f"[{spec.key}] MISSING {loader.path}, skipped")
            continue
        reference = loader.reference_by_segment()
        segs = _sample(reference, args.segments_per_set, args.seed)
        instances = loader.load_instances(include=(MT, HUMAN_REF))
        keep = set(segs)
        mqm_by_key = {(i.system, i.seg_id): i for i in instances
                      if i.seg_id in keep and i.system != spec.ref_system}
        # Same shared selector as the history run -- identical system sets mean every
        # answering call the history run already made is a cache hit here.
        # Exclude the designated reference: it is the question source and BLEU target,
        # so scoring it against itself gives BLEU=100 / QA=100% and corrupts the
        # MT-vs-human-reference comparison this experiment exists to make.
        klass = {i.system: i.system_class for i in instances
                 if i.seg_id in keep and i.system != spec.ref_system}
        names = select_systems(klass, args.max_systems, include=(MT, HUMAN_REF))
        systems = {n: {i.seg_id: i.hypothesis for i in instances
                       if i.system == n and i.seg_id in keep and i.hypothesis}
                   for n in names}
        systems = {n: h for n, h in systems.items() if h}
        if not systems:
            print(f"[{spec.key}] no hypotheses on sampled segments, skipped")
            continue
        prompts = load_prompt_set(spec.target)
        bleu_fn = sentence_bleu_for_lang(spec.target)
        print(f"\n=== [{idx}/{len(specs)}] {spec.key} ({spec.year}, {spec.pair} -> "
              f"{spec.target}): {len(segs)} segs x {len(systems)} systems ===", flush=True)
        rows, bank, n_gen = run_system_scoring(
            spec.key, {s: reference[s] for s in segs}, systems, cache, gen_model,
            model, prompts, aux, cfg, bleu_fn=bleu_fn, segments_order=segs)
        if not rows:
            print(f"[{spec.key}] no scored instances, skipped")
            if outer is not None:
                outer.update(1)
            continue
        stats = decomposition_alignment(rows, mqm_by_key, mt_only=True)
        entry = {"key": spec.key, "year": spec.year, "pair": spec.pair,
                 "target": spec.target, "domain": spec.domain,
                 "dialect": spec.dialect, "ref_system": spec.ref_system,
                 "n_human_refs": spec.n_human_refs,
                 "n_questions_admitted": len(bank), "n_generated": n_gen,
                 **stats}
        datasets = [d for d in datasets if d["key"] != spec.key] + [entry]
        _write_outputs(run_dir, meta, datasets)
        dg = stats["diagonal_segment"]
        print(f"[{spec.key}] diagonal: absent~omission {dg.get('absent_vs_omission')} "
              f"(vs mistr {dg.get('absent_vs_mistranslation')}) | "
              f"wrong~mistr {dg.get('wrong_vs_mistranslation')} "
              f"(vs omis {dg.get('wrong_vs_omission')}) | "
              f"holds={dg.get('diagonal_holds')}", flush=True)
        if outer is not None:
            outer.update(1)

    if outer is not None:
        outer.close()
    cache.close()
    wall = time.time() - t0
    _write_outputs(run_dir, meta, datasets)
    comp = build_compute_report(env, wall_clock_s=wall, concurrency=args.concurrency,
                                llm_calls_new=count_jsonl_lines(cache_path) - calls_before,
                                model=model, backend="vllm")
    comp_text = write_compute_report(run_dir, comp)
    print("\n" + (run_dir / "tables.txt").read_text(encoding="utf-8"))
    print("\n" + comp_text)
    print(f"\n-> tables:  {run_dir / 'tables.txt'}")
    print(f"-> results: {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
