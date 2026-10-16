#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# pawsx_meaning_flip.py: is the QA content metric more sensitive to
# MEANING FLIPS (input word-perturbations) than BLEU-4?
#
# PAWS-X pairs hold surface overlap HIGH in both classes; only the meaning differs
# (label=1 true paraphrase, label=0 meaning-flipped by word scrambling / argument
# swaps). This is the COMPLEMENT of the paraphrase-invariance experiment: there a
# good metric stays FLAT (content fixed, wording varies); here it must MOVE (wording
# near-fixed, content flips). reference = sentence1, candidate = sentence2.
#
# HEADLINE: ROC-AUC per metric = P(score(paraphrase) > score(flipped)) over the SAME
# question-bearing pairs. 0.5 = blind to the flip, 1.0 = perfect detector. 7 languages
# (en/de/fr/es/zh/ja/ko), each BLEU-scored with a language-appropriate tokenizer.
#
# LLM: a local vLLM server on :8000. Prompts are language-agnostic ("multi") by
# default for a consistent cross-lingual comparison; per-language "not stated" token.
#
# OUTPUTS (results/main/pawsx_meaning_flip/<model>/, auto-resumed; --fresh to restart):
#   table.txt      per-language AUC table (text + LaTeX)
#   results.json   per-language per-instance rows (BLEU-4 + QA + label) + stats + meta
#   compute_report.{txt,json}, cache.jsonl
#
# USAGE:
#   python src/experiments/qa/pawsx_meaning_flip.py                    # all 7 langs, test split
#   python src/experiments/qa/pawsx_meaning_flip.py --languages en de --limit 300
#   python src/experiments/qa/pawsx_meaning_flip.py --report-only
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "bootstrap.py").exists())))  # locate src/ (robust to repo layout)
import bootstrap  # noqa: E402

import teacher_primitives as B  # noqa: E402  # type: ignore[import-not-found]
from teacher_primitives import LLMCache, VLLM_BASE_URL  # noqa: E402  # type: ignore[import-not-found]
from model_utils import detect_served_model  # noqa: E402  # type: ignore[import-not-found]
from metrics import roc_auc, sentence_bleu_for_lang  # noqa: E402  # type: ignore[import-not-found]
from registry import load_aux_prompts, load_prompt_set  # noqa: E402  # type: ignore[import-not-found]
from reporting import (  # noqa: E402  # type: ignore[import-not-found]
    render_pawsx_flip_latex,
    render_pawsx_flip_text,
)
from invariance import InvarianceConfig  # noqa: E402  # type: ignore[import-not-found]
from scored_pairs import run_scored_pairs  # noqa: E402  # type: ignore[import-not-found]
from pawsx import LANGUAGES, PawsxLoader  # noqa: E402  # type: ignore[import-not-found]
from compute_report import (  # noqa: E402  # type: ignore[import-not-found]
    build_compute_report,
    count_jsonl_lines,
    model_slug,
    snapshot_environment,
    write_compute_report,
)

OUT_DIR = bootstrap.REPO / "results" / "main" / "pawsx_meaning_flip"


def _resolve_report_dir(base: Path, model):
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
    """ROC-AUC (paraphrase>flipped) + per-class means for one language's scored rows."""
    qb = [r for r in rows if r["qa"] is not None]
    pos = [r for r in qb if r["score"] == 1.0]   # label 1 = true paraphrase
    neg = [r for r in qb if r["score"] == 0.0]   # label 0 = meaning-flipped

    def mean(rs, k, scale=1.0):
        v = [r[k] for r in rs]
        return round(statistics.mean(v) * scale, 4) if v else None

    return {
        "lang": lang, "n": len(qb), "n_para": len(pos), "n_flip": len(neg),
        "mean_questions": round(statistics.mean(r["n_questions"] for r in qb), 2) if qb else None,
        "auc_bleu": (round(roc_auc([r["bleu4"] for r in pos], [r["bleu4"] for r in neg]), 4)
                     if pos and neg else None),
        "auc_qa": (round(roc_auc([r["qa"] for r in pos], [r["qa"] for r in neg]), 4)
                   if pos and neg else None),
        "bleu_para": mean(pos, "bleu4"), "bleu_flip": mean(neg, "bleu4"),
        "qa_para": mean(pos, "qa", 100.0), "qa_flip": mean(neg, "qa", 100.0),
    }


def _write_outputs(out_dir: Path, meta, datasets) -> None:
    stats_rows = [d["stats"] for d in datasets]
    text = (render_pawsx_flip_text(stats_rows) + "\n\n"
            + render_pawsx_flip_latex(stats_rows) + "\n")
    (out_dir / "table.txt").write_text(text, encoding="utf-8")
    (out_dir / "results.json").write_text(
        json.dumps({"meta": meta, "datasets": datasets}, indent=2, ensure_ascii=False),
        encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="PAWS-X meaning-flip discrimination: QA vs BLEU-4.")
    p.add_argument("--languages", nargs="+", default=LANGUAGES, choices=LANGUAGES)
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--limit", type=int, default=0, help="Pairs per language (0 = all).")
    p.add_argument("--n-questions", type=int, default=0,
                   help="Cap on admitted questions per reference (0 = uncapped, the default). "
                        "Scores aggregate over items globally, so a cap bounds cost only.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--backend-url", default=None)
    p.add_argument("--model", default=None, help="Answerer model (default: auto-detect served vLLM).")
    p.add_argument("--gen-model", default=None)
    p.add_argument("--reasoning-effort", "--effort", dest="effort",
                   choices=["low", "medium", "high", ""], default="low")
    p.add_argument("--data-dir", type=Path, default=bootstrap.PAWSX_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--dump-bank", action="store_true",
                   help="Also write the QC-admitted questions to questions_<lang>.jsonl.")
    p.add_argument("--report-only", action="store_true",
                   help="Recompute table.txt from an existing results.json (no LLM calls).")
    p.add_argument("--fresh", action="store_true",
                   help="Restart from scratch: wipe this model's cache + results. Default AUTO-RESUMES.")
    args = p.parse_args()

    limit = None if args.limit <= 0 else args.limit

    if args.report_only:
        run_dir = _resolve_report_dir(args.out_dir, args.model)
        results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        for d in results["datasets"]:
            d["stats"] = _lang_stats(d["lang"], d["pairs"])
        _write_outputs(run_dir, results.get("meta", {}), results["datasets"])
        print((run_dir / "table.txt").read_text(encoding="utf-8"))
        return

    aux = load_aux_prompts()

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

    run_dir = args.out_dir / model_slug(model)
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_path = run_dir / "cache.jsonl"
    results_path = run_dir / "results.json"

    # ---- resume (default) vs --fresh restart --------------------------------
    datasets, done = [], set()
    if args.fresh:
        for f in (cache_path, results_path, run_dir / "table.txt"):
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
        except Exception:  # noqa: BLE001
            datasets, done = [], set()

    env = snapshot_environment()
    llm_calls_before = count_jsonl_lines(cache_path)
    cache = LLMCache(cache_path, url, backend="vllm")
    print(f"LLM: {model} @ {url}\nOut dir: {run_dir}")
    t0 = time.time()

    meta = {"model": model, "gen_model": gen_model, "backend": "vllm", "effort": args.effort,
            "n_questions": args.n_questions,
            "split": args.split, "limit": limit, "seed": args.seed}

    for lang in args.languages:
        # --dump-bank re-runs a finalized language whose bank was never persisted:
        # every LLM call is a cache hit, so this costs no generation, it just
        # rebuilds the in-memory bank so it can be written out.
        if lang in done and not (args.dump_bank
                                 and not (run_dir / f"questions_{lang}.jsonl").exists()):
            print(f"[{lang}] already finalized, skipping (resume).")
            continue
        prompts = load_prompt_set(lang)
        loader = PawsxLoader(args.data_dir, lang=lang, split=args.split)
        pairs = loader.load_pairs(limit=limit, seed=args.seed)
        n_para = sum(1 for pp in pairs if pp.score == 1.0)
        print(f"\n=== {lang}: {len(pairs)} pairs ({n_para} paraphrase / {len(pairs)-n_para} flipped) ===")
        rows, bank = run_scored_pairs(lang, pairs, cache, gen_model, model, prompts, aux, cfg,
                                      bleu_fn=sentence_bleu_for_lang(lang))
        if args.dump_bank:
            _dump_bank(run_dir, lang, bank)
        stats = _lang_stats(lang, rows)
        # replace (not append): a --dump-bank re-run revisits an already-finalized
        # language, which would otherwise duplicate its entry in results.json.
        datasets = [d for d in datasets if d["lang"] != lang]
        datasets.append({"lang": lang, "n": stats["n"], "stats": stats, "pairs": rows})
        _write_outputs(run_dir, meta, datasets)   # incremental / crash-safe
        print(render_pawsx_flip_text([stats]))

    cache.close()
    wall_clock = time.time() - t0
    _write_outputs(run_dir, meta, datasets)
    llm_calls_new = count_jsonl_lines(cache_path) - llm_calls_before
    comp = build_compute_report(env, wall_clock_s=wall_clock, concurrency=args.concurrency,
                                llm_calls_new=llm_calls_new, model=model, backend="vllm")
    comp_text = write_compute_report(run_dir, comp)
    print("\n" + (run_dir / "table.txt").read_text(encoding="utf-8"))
    print("\n" + comp_text)
    print(f"\nTotal wall-clock: {wall_clock:.0f}s")
    print(f"-> table:   {run_dir/'table.txt'}")
    print(f"-> results: {run_dir/'results.json'}")


if __name__ == "__main__":
    main()
