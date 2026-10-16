#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# opusparcus_quality.py: does the QA content-preservation metric track
# HUMAN paraphrase-quality judgments better than BLEU-4?
#
# OPUS-Parcus (GEM) pairs carry a graded human annot_score in [1,4] (4 = clean
# paraphrase, 1 = not a paraphrase) in the colloquial OpenSubtitles domain, across
# six languages (en, de, fi, fr, ru, sv). For each pair: reference = sent1,
# candidate = sent2. QA = fraction of QC-gated questions generated from sent1 that
# the LLM answers from sent2; BLEU-4 = sentence BLEU(sent2, sent1). Both are
# correlated with annot_score over the SAME pairs.
#
# Writes two tables:
#   correlations  per-language Pearson/Spearman/Kendall of each metric vs the human
#                 score (+ mean QA / mean BLEU, + QA-over-BLEU deltas). The mean
#                 Spearman is the rho row of Tab. validation.
#   quality bins  per-language mean metric score across the four human quality bins
#                 (Q1 bad .. Q4 good) + the Q4-Q1 separation.
# results.json is what Figs. oprank and opsim plot (src/visualization/paraphrase_quality_*).
#
# LLM: a local vLLM server on :8000. Prompts are language-agnostic ("multi") by
# default for a consistent cross-lingual comparison; per-language "not stated" token.
#
# OUTPUTS (results/main/opusparcus_quality/<model>/, OVERWRITTEN each run on completion):
#   tables.txt      both tables (text + LaTeX)
#   results.json    per-language per-instance rows (BLEU-4 + QA + human score) + stats + meta
#   cache.jsonl     LLM response cache (kept across runs)
#
# USAGE (start the server first; see README):
#   python src/experiments/qa/opusparcus_quality.py                       # all 6 langs, all pairs
#   python src/experiments/qa/opusparcus_quality.py --languages en de --limit 300   # quick
#   python src/experiments/qa/opusparcus_quality.py --report-only         # rebuild tables, no LLM
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "bootstrap.py").exists())))  # locate src/ (robust to repo layout)
import bootstrap  # noqa: E402  (sets sys.path + data paths; must import first)

import json  # noqa: E402
import teacher_primitives as B  # noqa: E402  # type: ignore[import-not-found]
from teacher_primitives import LLMCache, VLLM_BASE_URL  # noqa: E402  # type: ignore[import-not-found]
from model_utils import detect_served_model  # noqa: E402  # type: ignore[import-not-found]
from metrics import correlations, quality_bin_means  # noqa: E402  # type: ignore[import-not-found]
from registry import load_aux_prompts, load_prompt_set  # noqa: E402  # type: ignore[import-not-found]
from reporting import (  # noqa: E402  # type: ignore[import-not-found]
    render_opusparcus_bins_latex,
    render_opusparcus_bins_text,
    render_opusparcus_corr_latex,
    render_opusparcus_corr_text,
)
from invariance import InvarianceConfig  # noqa: E402  # type: ignore[import-not-found]
from scored_pairs import run_scored_pairs  # noqa: E402  # type: ignore[import-not-found]
from opusparcus import LANGUAGES, OpusparcusLoader  # noqa: E402  # type: ignore[import-not-found]
from compute_report import (  # noqa: E402  # type: ignore[import-not-found]
    build_compute_report,
    count_jsonl_lines,
    model_slug,
    snapshot_environment,
    write_compute_report,
)

OUT_DIR = bootstrap.REPO / "results" / "main" / "opusparcus_quality"


def _resolve_report_dir(base: Path, model):
    """Locate a per-model run dir for --report-only (explicit --model wins; else the
    sole model subdir with a results.json)."""
    if model:
        return base / model_slug(model)
    cands = [d for d in sorted(base.glob("*")) if (d / "results.json").exists()]
    if len(cands) == 1:
        return cands[0]
    raise SystemExit(f"--report-only: pass --model to pick a run dir under {base} "
                     f"(found: {[d.name for d in cands]}).")


def _dump_bank(run_dir, lang, bank) -> None:
    """Persist the QC-admitted question bank for one language (questions_<lang>.jsonl),
    so downstream analyses (e.g. content-word coverage) can read the exact questions
    that were scored without re-running generation."""
    out = run_dir / f"questions_{lang}.jsonl"
    out.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in bank),
                   encoding="utf-8")
    print(f"[{lang}] wrote {len(bank)} questions -> {out}")


def _lang_stats(lang: str, rows) -> dict:
    """Correlation + quality-bin stats for one language's scored rows."""
    qb = [r for r in rows if r["qa"] is not None]
    return {
        "lang": lang,
        "n": len(qb),
        "mean_qa": round(statistics.mean(r["qa"] for r in qb) * 100, 4) if qb else None,
        "mean_bleu": round(statistics.mean(r["bleu4"] for r in qb) * 1.0, 4) if qb else None,
        "mean_questions": round(statistics.mean(r["n_questions"] for r in qb), 2) if qb else None,
        "bleu": correlations([r["bleu4"] for r in qb], [r["score"] for r in qb]),
        "qa": correlations([r["qa"] for r in qb], [r["score"] for r in qb]),
        "qa_bins": quality_bin_means(qb, "qa", scale=100.0),
        "bleu_bins": quality_bin_means(qb, "bleu4", scale=1.0),  # bleu4 already on 0-100
    }


def _write_outputs(out_dir: Path, meta, datasets) -> None:
    corr_rows = [d["stats"] for d in datasets]
    bins_rows = [d["stats"] for d in datasets]
    text = (render_opusparcus_corr_text(corr_rows) + "\n\n"
            + render_opusparcus_corr_latex(corr_rows) + "\n\n"
            + render_opusparcus_bins_text(bins_rows) + "\n\n"
            + render_opusparcus_bins_latex(bins_rows) + "\n")
    (out_dir / "tables.txt").write_text(text, encoding="utf-8")
    (out_dir / "results.json").write_text(
        json.dumps({"meta": meta, "datasets": datasets}, indent=2, ensure_ascii=False),
        encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="OPUS-Parcus paraphrase-quality alignment: QA vs BLEU-4.")
    p.add_argument("--languages", nargs="+", default=LANGUAGES, choices=LANGUAGES,
                   help="Languages to evaluate (default: all six).")
    p.add_argument("--splits", nargs="+", default=["validation", "test"])
    p.add_argument("--limit", type=int, default=0, help="Pairs per language (0 = all).")
    p.add_argument("--n-questions", type=int, default=0,
                   help="Cap on admitted questions per reference (0 = uncapped, the default). "
                        "Scores aggregate over items globally, so a cap bounds cost only.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=48)
    # backend / model
    p.add_argument("--backend-url", default=None)
    p.add_argument("--model", default=None, help="Answerer model (default: auto-detect served vLLM).")
    p.add_argument("--gen-model", default=None)
    p.add_argument("--reasoning-effort", "--effort", dest="effort",
                   choices=["low", "medium", "high", ""], default="low")
    p.add_argument("--data-dir", type=Path, default=bootstrap.OPUSPARCUS_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--dump-bank", action="store_true",
                   help="Also write the QC-admitted questions to questions_<lang>.jsonl.")
    p.add_argument("--report-only", action="store_true",
                   help="Recompute tables.txt from an existing results.json (no LLM calls).")
    p.add_argument("--fresh", action="store_true",
                   help="Restart from scratch: wipe this model's cache + results before running. "
                        "Default (no flag) AUTO-RESUMES: finalized languages are skipped and every "
                        "cached LLM call is reused, so a plain re-run continues where it stopped.")
    args = p.parse_args()

    limit = None if args.limit <= 0 else args.limit

    # ---- report-only: rebuild the tables from stored per-instance rows ------
    if args.report_only:
        run_dir = _resolve_report_dir(args.out_dir, args.model)
        results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        for d in results["datasets"]:
            d["stats"] = _lang_stats(d["lang"], d["pairs"])
        _write_outputs(run_dir, results.get("meta", {}), results["datasets"])
        print((run_dir / "tables.txt").read_text(encoding="utf-8"))
        return

    aux = load_aux_prompts()

    # ---- backend / model ----------------------------------------------------
    url = (args.backend_url or VLLM_BASE_URL).rstrip("/")
    B.VLLM_REASONING_EFFORT = args.effort
    model = args.model
    if model is None:
        model = detect_served_model(url)
        if not model:
            sys.exit(f"No served model at {url}. Start vLLM (see README) or pass --model.")
        print(f"Auto-detected served vLLM model: {model}")
    gen_model = args.gen_model or model

    cfg = InvarianceConfig(n_questions=args.n_questions, seed=args.seed,
                           concurrency=args.concurrency)

    # per-model output dir: same model overwrites; a different model is kept as an ablation.
    run_dir = args.out_dir / model_slug(model)
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_path = run_dir / "cache.jsonl"
    results_path = run_dir / "results.json"

    # ---- resume (default) vs --fresh restart --------------------------------
    # AUTO-RESUME: reuse the append-only LLM cache (call-level) AND skip languages
    # already finalized in results.json. --fresh wipes both to restart from scratch.
    datasets: list = []
    done: set = set()
    if args.fresh:
        for f in (cache_path, results_path, run_dir / "tables.txt"):
            if f.exists():
                f.unlink()
        print("--fresh: wiped cache + results; starting from scratch.")
    elif results_path.exists():
        try:
            prior = json.loads(results_path.read_text(encoding="utf-8")).get("datasets", [])
            datasets = prior
            done = {d["lang"] for d in prior}
            if done:
                print(f"Resuming: {sorted(done)} already finalized, skipping; "
                      f"reusing {count_jsonl_lines(cache_path)} cached LLM calls. "
                      f"(pass --fresh to restart from scratch)")
        except Exception:  # noqa: BLE001  (corrupt/partial results.json -> ignore, cache still resumes)
            datasets, done = [], set()

    env = snapshot_environment()
    llm_calls_before = count_jsonl_lines(cache_path)
    cache = LLMCache(cache_path, url, backend="vllm")
    print(f"LLM: {model} @ {url}\nOut dir: {run_dir}")
    t0 = time.time()

    meta = {"model": model, "gen_model": gen_model, "backend": "vllm", "effort": args.effort,
            "n_questions": args.n_questions,
            "splits": args.splits, "limit": limit, "seed": args.seed}

    for lang in args.languages:
        # --dump-bank re-runs a finalized language whose bank was never persisted:
        # every LLM call is a cache hit, so this costs no generation, it just
        # rebuilds the in-memory bank so it can be written out.
        if lang in done and not (args.dump_bank
                                 and not (run_dir / f"questions_{lang}.jsonl").exists()):
            print(f"[{lang}] already finalized, skipping (resume).")
            continue
        prompts = load_prompt_set(lang)
        loader = OpusparcusLoader(args.data_dir, lang=lang, splits=args.splits)
        pairs = loader.load_pairs(limit=limit, seed=args.seed)
        mean_score = statistics.mean(pp.score for pp in pairs) if pairs else 0.0
        print(f"\n=== {lang}: {len(pairs)} pairs (mean annot_score {mean_score:.2f}) ===")
        rows, bank = run_scored_pairs(lang, pairs, cache, gen_model, model, prompts, aux, cfg)
        if args.dump_bank:
            _dump_bank(run_dir, lang, bank)
        stats = _lang_stats(lang, rows)
        # replace (not append): a --dump-bank re-run revisits an already-finalized
        # language, which would otherwise duplicate its entry in results.json.
        datasets = [d for d in datasets if d["lang"] != lang]
        datasets.append({"lang": lang, "n": stats["n"], "stats": stats, "pairs": rows})
        _write_outputs(run_dir, meta, datasets)   # incremental / crash-safe
        print(render_opusparcus_corr_text([stats]))

    cache.close()
    wall_clock = time.time() - t0
    _write_outputs(run_dir, meta, datasets)
    llm_calls_new = count_jsonl_lines(cache_path) - llm_calls_before
    comp = build_compute_report(env, wall_clock_s=wall_clock, concurrency=args.concurrency,
                                llm_calls_new=llm_calls_new, model=model, backend="vllm")
    comp_text = write_compute_report(run_dir, comp)
    print("\n" + (run_dir / "tables.txt").read_text(encoding="utf-8"))
    print("\n" + comp_text)
    print(f"\nTotal wall-clock: {wall_clock:.0f}s")
    print(f"-> tables:  {run_dir/'tables.txt'}")
    print(f"-> results: {run_dir/'results.json'}  (per-instance BLEU + QA + human score)")
    print(f"-> compute: {run_dir/'compute_report.txt'}")


if __name__ == "__main__":
    main()
