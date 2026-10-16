#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# qa_eval.py: the QA metric on any set of references and system outputs.
#
#   1. Build a QC-gated question bank from the references, or load one with --bank.
#   2. Answer every question once per system, using that system's output as the passage.
#   3. Report QA (pooled over questions) and corpus BLEU-4 per system, both computed on
#      the references that carry at least one question.
#
# Inputs are .txt (one sentence per line; the line number is the id) or .jsonl with
# {"id": ..., "reference": ...} per line for references and {"id": ..., "hypothesis": ...}
# for systems. Every reference id must appear in every system file.
#
# OUTPUTS (<out-dir>/<served model>/, auto-resumed from the LLM cache; --fresh to restart):
#   questions.jsonl  the bank (only written when it was generated here)
#   scores.json      per-system QA, BLEU-4 and per-segment counts, plus run metadata
#   cache.jsonl      raw LLM responses, so a rerun is free
#
# USAGE (an LLM served at BEYONDBLEU_VLLM_URL, see src/server/serve_qwen.sh):
#   python src/qa_evaluation/qa_eval.py --lang en --references refs.txt --out-dir runs/mydata
#   python src/qa_evaluation/qa_eval.py --lang en --references refs.txt \
#       --bank runs/mydata/qwen2.5-32b/questions.jsonl \
#       --systems sysA.txt sysB.txt --out-dir runs/mydata
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "bootstrap.py").exists())))  # locate src/ (robust to repo layout)
import bootstrap  # noqa: E402,F401

import teacher_primitives as B  # noqa: E402  # type: ignore[import-not-found]
from teacher_primitives import LLMCache, VLLM_BASE_URL  # noqa: E402  # type: ignore[import-not-found]
from bank_io import bind_bank, read_bank, write_bank  # noqa: E402  # type: ignore[import-not-found]
from model_utils import detect_served_model  # noqa: E402  # type: ignore[import-not-found]
from metrics import corpus_bleu_for_lang  # noqa: E402  # type: ignore[import-not-found]
from registry import NOT_STATED, load_aux_prompts, load_prompt_set, unit_prompt_texts  # noqa: E402  # type: ignore[import-not-found]
from invariance import InvarianceConfig  # noqa: E402  # type: ignore[import-not-found]
from qa_generation import build_question_bank  # noqa: E402  # type: ignore[import-not-found]
from answer_generation import answer_bank  # noqa: E402  # type: ignore[import-not-found]
from compute_report import model_slug  # noqa: E402  # type: ignore[import-not-found]

N_OPTIONS = 6
NOT_STATED_INDEX = N_OPTIONS - 1


def read_texts(path: Path, field: str) -> dict:
    """{id: text} from a .txt file (ids are line numbers, from 0) or a .jsonl file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if path.suffix != ".jsonl":
        return {str(i): line.strip() for i, line in enumerate(lines)}
    out = {}
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "id" not in row or field not in row:
            sys.exit(f"{path}:{n}: expected keys 'id' and '{field}', got {sorted(row)}.")
        sid = str(row["id"])
        if sid in out:
            sys.exit(f"{path}:{n}: duplicate id {sid!r}.")
        out[sid] = (row[field] or "").strip()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Build a QA bank from references and score systems on it.")
    p.add_argument("--lang", required=True, choices=sorted(NOT_STATED),
                   help="Language of the references and system outputs.")
    p.add_argument("--references", type=Path, required=True, help=".txt or .jsonl references.")
    p.add_argument("--systems", type=Path, nargs="*", default=[],
                   help=".txt or .jsonl system outputs; each file's stem names the system.")
    p.add_argument("--bank", type=Path, default=None,
                   help="Score on an existing bank (.jsonl or .jsonl.gz) instead of generating one.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-questions", type=int, default=0,
                   help="Cap on candidate questions per reference, applied after screening and "
                        "before distractors and gates (0 = uncapped, the default).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--backend-url", default=None, help="LLM endpoint (default: BEYONDBLEU_VLLM_URL).")
    p.add_argument("--model", default=None, help="Served model name (default: auto-detect).")
    p.add_argument("--fresh", action="store_true", help="Delete the LLM cache before running.")
    args = p.parse_args()

    refs = {s: r for s, r in read_texts(args.references, "reference").items() if r}
    if not refs:
        sys.exit(f"No non-empty references in {args.references}.")
    systems = {}
    for path in args.systems:
        name = path.stem
        if name in systems:
            sys.exit(f"Two system files share the name {name!r}; rename one.")
        hyps = read_texts(path, "hypothesis")
        missing = [s for s in refs if s not in hyps]
        if missing:
            sys.exit(f"{path}: {len(missing)} reference ids have no output, e.g. {missing[0]!r}.")
        systems[name] = hyps

    url = (args.backend_url or VLLM_BASE_URL).rstrip("/")
    model = args.model or detect_served_model(url)
    if not model:
        sys.exit(f"No served model at {url}. Start one with src/server/serve_qwen.sh or pass --model.")
    B.VLLM_REASONING_EFFORT = "low"          # the setting every released bank was built with

    run_dir = args.out_dir / model_slug(model)
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_path = run_dir / "cache.jsonl"
    if args.fresh and cache_path.exists():
        cache_path.unlink()
    cache = LLMCache(cache_path, url)
    prompts = load_prompt_set(args.lang)
    cfg = InvarianceConfig(n_questions=args.n_questions, seed=args.seed,
                           concurrency=args.concurrency, n_options=N_OPTIONS)
    print(f"model: {model} @ {url}  lang={args.lang}  references={len(refs)}  "
          f"systems={sorted(systems) or 'none'}\nOut dir: {run_dir}", flush=True)
    t0 = time.time()

    # ---- 1. the bank ----------------------------------------------------------
    if args.bank:
        bank, differ = bind_bank(read_bank(args.bank), refs)
        if differ:
            print(f"[bank] WARNING: {len(differ)} references differ from the bank's and are "
                  f"skipped, e.g. {sorted(differ)[0]!r}.", flush=True)
        if not bank:
            sys.exit(f"No question in {args.bank} matches these reference ids and texts.")
        n_gen = None
    else:
        segments = [{"seg_id": s, "reference": r, "set": args.references.stem,
                     "pair": args.lang, "line": i, "source": ""}
                    for i, (s, r) in enumerate(refs.items())]
        print(f"\n[bank] gen+QC over {len(segments)} references ...", flush=True)
        bank, n_gen = build_question_bank(
            cache, model, segments, cfg.n_questions, cfg.concurrency, desc="bank gen+QC",
            answer_prompt=prompts.answerer, n_options=cfg.n_options,
            not_stated=prompts.not_stated,
            world_knowledge_probe=cfg.world_knowledge_probe,
            ambiguity_gate=cfg.ambiguity_gate,
            ambiguity_prompt=load_aux_prompts()["ambiguity"],
            unit_prompts=unit_prompt_texts(prompts))
        write_bank(run_dir / "questions.jsonl", bank)
    q_by_seg: dict = {}
    for q in bank:
        q_by_seg.setdefault(q["seg_id"], []).append(q)
    print(f"[bank] {len(bank)} questions" + (f" admitted of {n_gen}" if n_gen else "")
          + f" over {len(q_by_seg)}/{len(refs)} references", flush=True)

    # ---- 2-3. answer and score each system on the same references -------------
    use = [s for s in refs if s in q_by_seg]
    bleu = corpus_bleu_for_lang(args.lang)
    scores = {}
    for name, hyps in systems.items():
        seg_by_id = {s: {"cand": hyps[s]} for s in use}
        answers = answer_bank(cache, model, prompts.answerer, N_OPTIONS, bank, seg_by_id,
                              ["cand"], cfg.concurrency, desc=name)
        per_segment = []
        for s in use:
            chosen = [answers.get((q["qid"], "cand")) for q in q_by_seg[s]]
            per_segment.append({
                "id": s, "n_questions": len(chosen),
                "n_correct": sum(c == q["gold_index"] for c, q in zip(chosen, q_by_seg[s])),
                "n_not_stated": sum(c == NOT_STATED_INDEX for c in chosen)})
        n_q = sum(r["n_questions"] for r in per_segment)
        n_correct = sum(r["n_correct"] for r in per_segment)
        scores[name] = {
            # Pooled over questions, the paper's headline: a reference counts in
            # proportion to the questions it carries. qa_macro averages per reference.
            "qa": round(100 * n_correct / n_q, 4),
            "qa_macro": round(100 * statistics.mean(r["n_correct"] / r["n_questions"]
                                                    for r in per_segment), 4),
            "bleu4": round(bleu([hyps[s] for s in use], [refs[s] for s in use]), 4),
            "n_segments": len(use), "n_questions": n_q, "per_segment": per_segment}
        print(f"  {name}: QA={scores[name]['qa']}  BLEU-4={scores[name]['bleu4']}  "
              f"({len(use)} references, {n_q} questions)", flush=True)
    cache.close()

    meta = {"model": model, "url": url, "lang": args.lang,
            "references": str(args.references), "bank_from": str(args.bank) if args.bank else None,
            "n_references": len(refs), "n_references_with_questions": len(use),
            "n_questions": len(bank), "n_generated": n_gen,
            "n_questions_cap": args.n_questions, "seed": args.seed,
            "wall_clock_s": round(time.time() - t0, 1)}
    (run_dir / "scores.json").write_text(
        json.dumps({"meta": meta, "systems": scores}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(f"\n-> {run_dir}/scores.json")


if __name__ == "__main__":
    main()
