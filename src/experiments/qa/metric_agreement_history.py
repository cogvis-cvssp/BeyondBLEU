#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# metric_agreement_history.py: how much of BLEU-4's verdict is content?
#
# The WMT metric-behaviour study, first stage. For every WMT test set from 2011 to 2024 it
# scores each system output with BOTH metrics on one shared question bank, then measures
# how much the two AGREE with each other -- at segment level, at system level, and as
# pairwise ranking agreement.
#
# No human judgments are used anywhere here. That is the point: agreement between the
# two metrics needs only a reference and several system outputs, so it reaches back to
# 2011, a decade before MQM exists, and involves no gold-standard protocol switch.
#
# The argument: BLEU-4 is defensible only insofar as surface overlap PROXIES content
# transfer. Where the metrics agree, the proxy holds; where they diverge, BLEU is
# reacting to something the QA metric does not treat as content. The prediction is that
# agreement is high where errors are gross content failures and collapses where errors
# are surface-only, which mqm_error_decomposition.py tests against typed MQM labels on
# the 2020-2024 subset. The per-instance rows written here are the 2011-2019 input to
# human_concordance.py (Fig. wmt).
#
# TWO ERAS, reported as an honest discontinuity rather than smoothed together:
#   2011-2019  submission archives, ALL submitted systems, no human labels
#   2020-2024  MQM releases, only the MQM-RATED subset (a quality-stratified sample)
# `era` is carried through to the output so the plot can band the background.
#
# COVERAGE: en-de is the only pair spanning all 14 years; en-ru joins 2013, the Chinese
# pairs 2017. The long series is an en-de backbone with later pairs layered on.
#
# COMPUTE. Question generation is amortised across all systems of a test set (one bank,
# N systems), and MQM-era references come from the MQM files, so those banks are
# byte-identical to the ones the error-decomposition experiment needs and are reused
# from cache. Sampling is capped by --segments-per-set; raise it for final numbers.
#
# OUTPUTS (results/main/metric_agreement_history/<model>/):
#   tables.txt    per-test-set agreement table (text + LaTeX)
#   results.json  per-test-set stats + per-system means + per-instance rows + meta
#   cache.jsonl   LLM response cache (reused across runs AND by other experiments)
#   questions_<key>.jsonl   admitted question banks (with --dump-bank)
#
# USAGE (start vLLM first; see README):
#   python src/experiments/qa/metric_agreement_history.py --segments-per-set 25 \
#       --pairs en-de --dry-run          # plan only, no LLM
#   python src/experiments/qa/metric_agreement_history.py --segments-per-set 200
#   python src/experiments/qa/metric_agreement_history.py --report-only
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
from agreement import metric_agreement  # noqa: E402  # type: ignore[import-not-found]
from metrics import sentence_bleu_for_lang  # noqa: E402  # type: ignore[import-not-found]
from registry import load_aux_prompts, load_prompt_set  # noqa: E402  # type: ignore[import-not-found]
from invariance import InvarianceConfig  # noqa: E402  # type: ignore[import-not-found]
from system_scoring import run_system_scoring  # noqa: E402  # type: ignore[import-not-found]
from mqm_judgments import (  # noqa: E402  # type: ignore[import-not-found]
    HUMAN_REF,
    MT,
    select_systems,
)
from wmt_system_outputs import (  # noqa: E402  # type: ignore[import-not-found]
    ERA_ARCHIVE,
    ERA_MQM,
    WMTSystemOutputLoader,
)
from reporting import (  # noqa: E402  # type: ignore[import-not-found]
    render_agreement_history_latex,
    render_agreement_history_text,
)
from compute_report import (  # noqa: E402  # type: ignore[import-not-found]
    build_compute_report,
    count_jsonl_lines,
    model_slug,
    snapshot_environment,
    write_compute_report,
)

OUT_DIR = bootstrap.REPO / "results" / "main" / "metric_agreement_history"
ARCHIVE_DIR = bootstrap.DATA_ROOT / "external" / "wmt" / "wmt-system-outputs"
DEFAULT_PAIRS = ['en-de', 'zh-en', 'en-zh', 'en-ru', 'en-es', 'he-en', 'ja-zh', 'de-en', 'cs-en', 'ru-en']


def _sample(testset, n: int, seed: int):
    """Deterministically pick <= n segments the reference covers, in corpus order.

    NESTED by construction: the segment list is shuffled ONCE under `seed` and the first
    n taken, so sample(25) is a subset of sample(50) is a subset of sample(200). That
    makes --segments-per-set monotonically expandable -- raising it re-uses every cached
    question bank from the smaller run instead of drawing a fresh disjoint sample and
    paying for generation again. (random.sample(segs, n) does NOT have this property.)
    """
    segs = sorted(testset.reference)
    if not n or n >= len(segs):
        return segs
    order = segs[:]
    random.Random(seed).shuffle(order)
    return sorted(order[:n])


def _write_outputs(run_dir: Path, meta: dict, datasets: list) -> None:
    rows = [{k: v for k, v in d.items() if k != "rows"} for d in datasets]
    text = (render_agreement_history_text(rows) + "\n\n"
            + render_agreement_history_latex(rows) + "\n")
    (run_dir / "tables.txt").write_text(text, encoding="utf-8")
    (run_dir / "results.json").write_text(
        json.dumps({"meta": meta, "datasets": datasets}, indent=2, ensure_ascii=False),
        encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(
        description="BLEU-4 vs QA agreement across WMT 2011-2024. No human labels.")
    p.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS)
    p.add_argument("--years", nargs="+", type=int, default=None)
    p.add_argument("--eras", nargs="+", default=[ERA_ARCHIVE, ERA_MQM],
                   choices=[ERA_ARCHIVE, ERA_MQM])
    p.add_argument("--segments-per-set", type=int, default=200,
                   help="Segments sampled per test set (0 = all). Generation cost is "
                        "per segment; answering cost is per segment x system.")
    p.add_argument("--max-systems", type=int, default=0,
                   help="Cap systems per test set (0 = all). Applied AFTER dropping "
                        "metric-tuned MBR submissions.")
    p.add_argument("--exclude-human-refs", action="store_true",
                   help="Drop rated human references from the MQM-era candidate pool. "
                        "They are kept by default: expert MQM ranks them best while "
                        "BLEU often ranks them worst, which is the pathology of "
                        "interest.")
    p.add_argument("--n-questions", type=int, default=0,
                   help="Cap on admitted questions per reference (0 = uncapped, the default). "
                        "Scores aggregate over items globally, so a cap bounds cost only.")
    p.add_argument("--min-delta-bleu", type=float, default=1.0,
                   help="Pairwise agreement: BLEU margin below which a pair is a tie.")
    p.add_argument("--min-delta-qa", type=float, default=0.05,
                   help="Pairwise agreement: QA margin below which a pair is a tie.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--backend-url", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--gen-model", default=None)
    p.add_argument("--reasoning-effort", "--effort", dest="effort",
                   choices=["low", "medium", "high", ""], default="low")
    p.add_argument("--archive-dir", type=Path, default=ARCHIVE_DIR)
    p.add_argument("--mqm-dir", type=Path, default=bootstrap.WMT_MQM_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--dump-bank", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="Report the plan and call budget, then exit. No LLM calls.")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--purge-cache", action="store_true",
                   help="With --fresh, ALSO delete cache.jsonl. Rarely wanted: the "
                        "cache is keyed on call content, so stale entries cannot be "
                        "returned for a changed prompt, and discarding it throws "
                        "away hours of GPU time.")
    p.add_argument("--fresh", action="store_true",
                   help="Wipe this model's cache + results first. Default AUTO-RESUMES: "
                        "finalized test sets are skipped and every cached LLM call is "
                        "reused, so a plain re-run continues where it stopped.")
    args = p.parse_args()

    loader = WMTSystemOutputLoader(args.archive_dir, mqm_root=args.mqm_dir)
    testsets = loader.load_testsets(
        pairs=args.pairs, years=args.years, eras=tuple(args.eras),
        include_human_refs=not args.exclude_human_refs)
    if not testsets:
        sys.exit(f"No test sets for pairs={args.pairs} years={args.years} "
                 f"eras={args.eras}. Has the fetcher been run? ({args.archive_dir})")

    # ---- plan / budget ------------------------------------------------------
    plan = []
    for t in testsets:
        segs = _sample(t, args.segments_per_set, args.seed)
        # Shared selector: the decomposition experiment MUST pick the same systems on
        # the MQM-era sets or it re-pays for answering calls this run already made.
        names = select_systems(
            {n: t.system_class.get(n, MT) for n in t.systems},
            args.max_systems,
            include=(MT,) if args.exclude_human_refs else (MT, HUMAN_REF))
        plan.append((t, segs, names))
    n_gen_segs = sum(len(s) for _, s, _ in plan)
    n_answer = sum(len(s) * len(n) for _, s, n in plan)
    print(f"{len(testsets)} test sets | {n_gen_segs} reference segments to generate "
          f"from | ~{n_answer * args.n_questions:,} answering calls at "
          f"{args.n_questions} Q/segment (upper bound: QC drops some)")
    years = sorted({t.year for t in testsets})
    print(f"years {years[0]}-{years[-1]} ({len(years)} distinct), "
          f"eras: {sorted({t.era for t in testsets})}")
    if args.dry_run:
        print(f"\n{'key':18s}{'yr':>5}{'era':>9}{'segs':>6}{'sys':>5}  sampled/total segs")
        for t, segs, names in plan:
            print(f"{t.key:18s}{t.year:>5}{t.era:>9}{len(segs):>6}{len(names):>5}  "
                  f"{len(segs)}/{t.n_segments}")
        return

    # ---- backend / model ---------------------------------------------------
    url = (args.backend_url or VLLM_BASE_URL).rstrip("/")
    B.VLLM_REASONING_EFFORT = args.effort
    model = args.model or detect_served_model(url)
    if not model:
        sys.exit(f"No served model at {url}. Start vLLM (see README) or pass --model.")
    gen_model = args.gen_model or model
    run_dir = args.out_dir / model_slug(model)
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_path, results_path = run_dir / "cache.jsonl", run_dir / "results.json"

    if args.report_only:
        # Pure recompute from the stored per-instance rows: the outcome split
        # (preserved / absent / wrong) and the artefact flags are both derivable from
        # data already on disk, so adding either costs no LLM calls and no re-run.
        results = json.loads(results_path.read_text(encoding="utf-8"))
        by_key = {t.key: t for t in testsets}
        for d in results["datasets"]:
            t = by_key.get(d["key"])
            arte = d.get("artefact_flags")
            if arte is None and t is not None:
                segs = sorted({r["seg_id"] for r in d["rows"]})
                present = {r["system"] for r in d["rows"]}
                arte = {n: f for n, f in t.artefacts(segs).items() if n in present}
                d["artefact_flags"] = arte
            d.update(metric_agreement(d["rows"], args.min_delta_bleu,
                                      args.min_delta_qa, artefacts=arte))
        _write_outputs(run_dir, results.get("meta", {}), results["datasets"])
        print((run_dir / "tables.txt").read_text(encoding="utf-8"))
        return

    # ---- resume (default) vs --fresh ---------------------------------------
    datasets: list = []
    done: set = set()
    if args.fresh:
        for f in (results_path, run_dir / "tables.txt"):
            f.unlink(missing_ok=True)
        if args.purge_cache:
            cache_path.unlink(missing_ok=True)
            print("--fresh --purge-cache: wiped results AND the LLM cache.")
        else:
            print(f"--fresh: wiped results; KEPT {count_jsonl_lines(cache_path)} cached "
                  f"LLM calls (they are content-addressed, so re-use is always safe). "
                  f"Pass --purge-cache to discard them too.")
    elif results_path.exists():
        try:
            prior = json.loads(results_path.read_text(encoding="utf-8"))
            datasets = prior["datasets"]
            done = {d["key"] for d in datasets}
            pm = prior.get("meta") or {}
            # Resume skips by test-set NAME, so a different sample size would silently
            # return the OLD numbers for every set. Fail loudly instead.
            changed = [(k, pm.get(k), v) for k, v in
                       (("segments_per_set", args.segments_per_set),
                        ("max_systems", getattr(args, "max_systems", None)),
                        ("n_questions", args.n_questions),
                        ("seed", args.seed))
                       if k in pm and pm.get(k) != v]
            if changed and done:
                lines = "\n".join(f"    {k}: stored {old!r} -> requested {new!r}"
                                   for k, old, new in changed)
                sys.exit(
                    f"Stored results in {results_path} were produced with different "
                    f"settings:\n{lines}\n"
                    f"Resume matches on test-set name only, so continuing would skip all "
                    f"{len(done)} finalized sets and report the OLD numbers.\n"
                    f"Re-run with --fresh to recompute at the new settings. The LLM cache "
                    f"is KEPT, so anything already computed is reused (nested sampling "
                    f"means a larger --segments-per-set re-uses every smaller sample).")
            if done:
                print(f"Resuming: {len(done)} test sets already finalized, skipping; "
                      f"reusing {count_jsonl_lines(cache_path)} cached LLM calls.")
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
    print(f"LLM: {model} @ {url}\nOut dir: {run_dir}")
    t0 = time.time()

    meta = {"model": model, "gen_model": gen_model, "backend": "vllm",
            "effort": args.effort, "n_questions": args.n_questions, "pairs": args.pairs,
            "segments_per_set": args.segments_per_set, "seed": args.seed,
            "min_delta_bleu": args.min_delta_bleu, "min_delta_qa": args.min_delta_qa,
            "include_human_refs": not args.exclude_human_refs}

    # Outer progress over test sets. The inner LLM calls already show their own tqdm
    # bars via progress_logging.pmap, so this is the "which of the 41 sets are we on"
    # view; it degrades to a plain counter without a TTY or without tqdm installed.
    pending = [(t, s, n) for t, s, n in plan if t.key not in done]
    try:
        from tqdm import tqdm                                    # noqa: PLC0415
        outer = tqdm(total=len(pending), desc="test sets", unit="set",
                     dynamic_ncols=True, position=0, leave=True)
    except ImportError:
        outer = None

    for idx, (t, segs, names) in enumerate(plan, start=1):
        if t.key in done:
            print(f"[{idx}/{len(plan)}] {t.key} already finalized, skipping (resume).")
            continue
        prompts = load_prompt_set(t.target)
        bleu_fn = sentence_bleu_for_lang(t.target)   # CJK needs its own tokenizer
        systems = {n: t.systems[n] for n in names}
        print(f"\n=== [{idx}/{len(plan)}] {t.key} ({t.year}, {t.era}, "
              f"{t.pair} -> {t.target}): {len(segs)} segs x {len(names)} systems ===",
              flush=True)
        rows, bank, n_gen = run_system_scoring(
            t.key, {s: t.reference[s] for s in segs}, systems, cache, gen_model,
            model, prompts, aux, cfg, bleu_fn=bleu_fn, segments_order=segs)
        if not rows:
            print(f"[{t.key}] no scored instances (no questions admitted), skipped")
            if outer is not None:
                outer.update(1)
            continue
        if args.dump_bank:
            (run_dir / f"questions_{t.key}.jsonl").write_text(
                "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in bank),
                encoding="utf-8")
        arte = {n: f for n, f in t.artefacts(segs).items() if n in names}
        if any(arte.values()):
            print(f"[{t.key}] submission-hygiene flags: "
                  f"{ {n: f for n, f in arte.items() if f} }", flush=True)
        stats = metric_agreement(rows, args.min_delta_bleu, args.min_delta_qa,
                                 artefacts=arte)
        entry = {"key": t.key, "year": t.year, "pair": t.pair, "target": t.target,
                 "era": t.era, "domain": t.domain, "n_questions_admitted": len(bank),
                 "n_generated": n_gen,
                 "system_class": {n: t.system_class.get(n, "mt") for n in names},
                 "artefact_flags": arte,
                 **stats, "rows": rows}
        datasets = [d for d in datasets if d["key"] != t.key] + [entry]
        _write_outputs(run_dir, meta, datasets)          # incremental / crash-safe
        pw = stats["pairwise"]
        print(f"[{t.key}] BLEU {stats['mean_bleu4']:.2f}  QA {stats['mean_qa']*100:.1f}%  "
              f"seg tau={stats['segment']['kendall']}  "
              f"sys tau={stats['system']['kendall']}  "
              f"pairwise={pw['agreement']} (tie {pw['tie_rate']})", flush=True)
        if outer is not None:
            outer.set_postfix_str(f"{t.key} tau={stats['segment']['kendall']}")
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
    print(f"\nTotal wall-clock: {wall:.0f}s")
    print(f"-> tables:  {run_dir / 'tables.txt'}")
    print(f"-> results: {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
