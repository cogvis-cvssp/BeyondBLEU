#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# paraphrase_invariance.py: is the QA content-preservation metric
# more PARAPHRASE-INVARIANT than BLEU-4?
#
# Content is held FIXED and only WORDING varies across equivalent human renderings
# of the same source; a good content metric barely moves (low within-group spread)
# yet still drops for out-of-group renderings (the discrimination floor). We measure
# this on two datasets (the SNR rows of Tab. validation):
#
#   WMT19  1997 sets of up to 6 human paraphrases (Freitag et al. 2020), en->de.
#   WMT21  newstest2021 en->de independent references A/C/D (+B where rated).
#
# For each dataset: pick a per-group reference rendering, QC-gate questions generated
# from it, answer them shown every other in-group rendering (within) and out-of-group
# renderings (cross/floor), score BLEU-4 for every pair, then aggregate to
# within-mean / within-SD / CV / floor / gap / SNR / NSR / discriminability.
#
# LLM: a local vLLM server on :8000 (Qwen2.5-32B in the paper). German prompts.
#
# OUTPUTS (results/main/paraphrase_invariance/<model>/, OVERWRITTEN each run on completion):
#   table.txt        the reproduced paraphrase-invariance table (text + LaTeX)
#   results.json     per-instance rows (every rendering pair: BLEU-4 + QA) + stats + meta
#   cache.jsonl      LLM response cache (kept, so re-runs are fast / identical)
#
# USAGE (start the server first; see README):
#   python src/experiments/qa/paraphrase_invariance.py                    # full reproduction
#   python src/experiments/qa/paraphrase_invariance.py --limit-groups 40  # quick smoke test
#   python src/experiments/qa/paraphrase_invariance.py --datasets wmt19   # one dataset
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "bootstrap.py").exists())))  # locate src/ (robust to repo layout)
import bootstrap  # noqa: E402  (sets sys.path + data paths; must import first)

import teacher_primitives as B  # noqa: E402  # type: ignore[import-not-found]
from teacher_primitives import LLMCache, VLLM_BASE_URL  # noqa: E402  # type: ignore[import-not-found]
from model_utils import detect_served_model  # noqa: E402  # type: ignore[import-not-found]
from metrics import invariance_table_row  # noqa: E402  # type: ignore[import-not-found]
from registry import load_aux_prompts, load_prompt_set  # noqa: E402  # type: ignore[import-not-found]
from reporting import (  # noqa: E402  # type: ignore[import-not-found]
    render_invariance_table_latex,
    render_invariance_table_text,
)
from invariance import InvarianceConfig, run_invariance  # noqa: E402  # type: ignore[import-not-found]
from wmt19_paraphrase import WMT19ParaphraseLoader  # noqa: E402  # type: ignore[import-not-found]
from wmt21_multiref import WMT21MultiRefLoader  # noqa: E402  # type: ignore[import-not-found]
from compute_report import (  # noqa: E402  # type: ignore[import-not-found]
    build_compute_report,
    count_jsonl_lines,
    model_slug,
    snapshot_environment,
    write_compute_report,
)

OUT_DIR = bootstrap.REPO / "results" / "main" / "paraphrase_invariance"


def _resolve_report_dir(base: Path, model: Optional[str]) -> Path:
    """Locate a per-model run dir for --report-only (explicit --model wins; else the
    sole model subdir with a results.json)."""
    if model:
        return base / model_slug(model)
    cands = [d for d in sorted(base.glob("*")) if (d / "results.json").exists()]
    if len(cands) == 1:
        return cands[0]
    raise SystemExit(f"--report-only: pass --model to pick a run dir under {base} "
                     f"(found: {[d.name for d in cands]}).")


def _loaders(names, args):
    reg = {
        "wmt19": lambda: WMT19ParaphraseLoader(args.wmt19_dir),
        "wmt21": lambda: WMT21MultiRefLoader(args.wmt21_dir),
    }
    return [(n, reg[n]()) for n in names]


def main() -> None:
    p = argparse.ArgumentParser(description="Paraphrase-invariance experiment: QA metric vs BLEU-4.")
    p.add_argument("--datasets", nargs="+", default=["wmt19", "wmt21"],
                   choices=["wmt19", "wmt21"], help="Datasets to evaluate (default: both).")
    p.add_argument("--limit-groups", type=int, default=0,
                   help="Rendering groups per dataset (0 = all; default reproduces the paper).")
    p.add_argument("--n-questions", type=int, default=0,
                   help="Cap on admitted questions per reference (0 = uncapped, the default). "
                        "Scores aggregate over items globally, so a cap bounds cost only.")
    p.add_argument("--neg-per-group", type=int, default=2, help="Cross-group renderings per group.")
    p.add_argument("--ref-select", choices=["first", "longest", "random", "medoid"], default="medoid")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--lang", default="de", help="Target language for prompts (default: de).")
    # backend / model
    p.add_argument("--backend-url", default=None)
    p.add_argument("--model", default=None, help="Answerer model (default: auto-detect served vLLM).")
    p.add_argument("--gen-model", default=None, help="Generator model (default: same as --model).")
    p.add_argument("--reasoning-effort", "--effort", dest="effort",
                   choices=["low", "medium", "high", ""], default="low")
    # data overrides
    p.add_argument("--wmt19-dir", type=Path, default=bootstrap.WMT19_PARAPHRASE_DIR)
    p.add_argument("--wmt21-dir", type=Path, default=bootstrap.WMT21_METRICS_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--report-only", action="store_true",
                   help="Recompute table.txt from an existing results.json (no LLM calls).")
    p.add_argument("--fresh", action="store_true",
                   help="Restart from scratch: wipe this model's cache + results before running. "
                        "Default (no flag) AUTO-RESUMES: finalized datasets are skipped and every "
                        "cached LLM call is reused, so a plain re-run continues where it stopped.")
    args = p.parse_args()

    limit = None if args.limit_groups <= 0 else args.limit_groups

    # ---- report-only: rebuild the table from stored per-instance rows -------
    if args.report_only:
        run_dir = _resolve_report_dir(args.out_dir, args.model)
        results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        rows = [(d["label"],
                 invariance_table_row(d["pairs"], "bleu"),
                 invariance_table_row(d["pairs"], "qa"))
                for d in results["datasets"]]
        _write_table(run_dir, rows)
        print(render_invariance_table_text(rows))
        return

    # ---- prompts (language-keyed) -------------------------------------------
    prompts = load_prompt_set(args.lang)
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

    cfg = InvarianceConfig(
        n_questions=args.n_questions,
        neg_per_group=args.neg_per_group, ref_select=args.ref_select, seed=args.seed,
        concurrency=args.concurrency)

    # per-model output dir: re-running with the SAME model overwrites; a DIFFERENT
    # model writes its own dir (the model is an important ablation axis).
    run_dir = args.out_dir / model_slug(model)
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_path = run_dir / "cache.jsonl"
    results_path = run_dir / "results.json"

    # ---- resume (default) vs --fresh restart --------------------------------
    # AUTO-RESUME: reuse the append-only LLM cache AND skip datasets already
    # finalized in results.json. --fresh wipes both to restart from scratch.
    datasets_out, rows, done = [], [], set()
    if args.fresh:
        for f in (cache_path, results_path, run_dir / "table.txt"):
            if f.exists():
                f.unlink()
        print("--fresh: wiped cache + results; starting from scratch.")
    elif results_path.exists():
        try:
            prior = json.loads(results_path.read_text(encoding="utf-8")).get("datasets", [])
            datasets_out = prior
            done = {d["name"] for d in prior}
            rows = [(d["label"], invariance_table_row(d["pairs"], "bleu"),
                     invariance_table_row(d["pairs"], "qa")) for d in prior]
            if done:
                print(f"Resuming: {sorted(done)} already finalized, skipping; "
                      f"reusing {count_jsonl_lines(cache_path)} cached LLM calls. "
                      f"(pass --fresh to restart from scratch)")
        except Exception:  # noqa: BLE001
            datasets_out, rows, done = [], [], set()

    env = snapshot_environment()
    llm_calls_before = count_jsonl_lines(cache_path)
    cache = LLMCache(cache_path, url, backend="vllm")
    print(f"LLM: {model} @ {url}  (lang={args.lang})\nOut dir: {run_dir}")
    t0 = time.time()

    meta = {"model": model, "gen_model": gen_model, "backend": "vllm", "effort": args.effort,
            "lang": args.lang, "n_questions": args.n_questions,             "neg_per_group": args.neg_per_group,
            "ref_select": args.ref_select, "limit_groups": limit, "seed": args.seed}

    for name, loader in _loaders(args.datasets, args):
        if name in done:
            print(f"[{name}] already finalized, skipping (resume).")
            continue
        groups = loader.load_groups(limit=limit, seed=args.seed)
        print(f"\n=== {loader.label}: {len(groups)} groups "
              f"(mean {sum(len(g.variants) for g in groups)/max(1,len(groups)):.2f} variants) ===")
        res, pairs, bank = run_invariance(name, groups, cache, gen_model, model,
                                          prompts, aux, cfg)
        row = (loader.label, invariance_table_row(pairs, "bleu"), invariance_table_row(pairs, "qa"))
        rows.append(row)
        datasets_out.append({"name": name, "label": loader.label, "n_groups": res["n_groups"],
                             "n_questions_admitted": res["n_questions_admitted"],
                             "stats": {"bleu": res["bleu"], "qa": res["qa"],
                                       "wilcoxon": res.get("wilcoxon")},
                             "pairs": pairs})
        # incremental write so an interrupted run still leaves valid outputs
        _write_results(run_dir, meta, datasets_out)
        _write_table(run_dir, rows)
        print(render_invariance_table_text([row]))

    cache.close()
    wall_clock = time.time() - t0
    _write_results(run_dir, meta, datasets_out)
    _write_table(run_dir, rows)
    # computational-cost report for this run
    llm_calls_new = count_jsonl_lines(cache_path) - llm_calls_before
    comp = build_compute_report(env, wall_clock_s=wall_clock, concurrency=args.concurrency,
                                llm_calls_new=llm_calls_new, model=model, backend="vllm")
    comp_text = write_compute_report(run_dir, comp)
    print("\n" + render_invariance_table_text(rows))
    print("\n" + comp_text)
    print(f"\nTotal wall-clock: {wall_clock:.0f}s")
    print(f"-> table:   {run_dir/'table.txt'}")
    print(f"-> results: {run_dir/'results.json'}  (per-instance BLEU + QA rows)")
    print(f"-> compute: {run_dir/'compute_report.txt'}")


def _write_table(out_dir: Path, rows) -> None:
    text = render_invariance_table_text(rows)
    latex = render_invariance_table_latex(rows)
    (out_dir / "table.txt").write_text(text + "\n\n" + latex + "\n", encoding="utf-8")


def _write_results(out_dir: Path, meta, datasets_out) -> None:
    (out_dir / "results.json").write_text(
        json.dumps({"meta": meta, "datasets": datasets_out}, indent=2, ensure_ascii=False),
        encoding="utf-8")


if __name__ == "__main__":
    main()
