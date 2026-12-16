#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# ablation_qa_vs_bleu.py: is the QA content metric more sensitive to
# INPUT DISTORTIONS (temporal shuffle / frame dropping / feature corruption) than
# BLEU-4, measured on real SLT decoded output?
#
# For an SLT model, distorting the input video degrades the decoded translation.
# We ask how much each metric drops under each distortion, relative to the model's
# undistorted (baseline) output:
#   1. GENERATE a QA bank ONCE from the Phoenix-2014T test REFERENCES (gold German),
#      QC-gated (references are identical across models/conditions, so one bank
#      serves all).
#   2. For each (model, condition) ANSWER that bank using the decoded PREDICTION as
#      the passage -> QA accuracy per sample.
#   3. Compare per-condition BLEU-4 vs QA retention (% of baseline kept). A more
#      content-sensitive metric retains LESS under content-destroying distortions.
#
# Consumes the decoded predictions from
# results/main/slt_predictions/<model>/ablation_predictions/<dataset>/<condition>.json (produced by
# src/experiments/slt/ablation_predictions.py). LLM = local vLLM; German prompts for
# Phoenix. Both metrics are scored on the SAME question-bearing samples.
#
# OUTPUTS (results/main/ablation_qa_vs_bleu/<llm>/, auto-resumed; --fresh to restart):
#   questions.jsonl  the QC'd QA bank (generated once, reused across conditions)
#   results.json     per (model,condition) BLEU-4 + QA% + per-sample rows + meta
#   tables.txt       per-model QA-vs-BLEU sensitivity table (text + LaTeX)
#   compute_report.{txt,json}, cache.jsonl
#
# USAGE (vLLM serving the LLM on :8000):
#   python src/experiments/slt/ablation_qa_vs_bleu.py                       # all models/conditions
#   python src/experiments/slt/ablation_qa_vs_bleu.py --models gfslt_vlp --limit 200
#   python src/experiments/slt/ablation_qa_vs_bleu.py --report-only
#   python src/experiments/slt/ablation_qa_vs_bleu.py --models mymodel --conditions baseline \
#       --pred-root runs/preds --out-dir runs/qa \
#       --bank data/qa_banks/phoenix.jsonl.gz
#                                     # a new model, scored on the published bank
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "bootstrap.py").exists())))  # locate src/ (robust to repo layout)
import bootstrap  # noqa: E402

import teacher_primitives as B  # noqa: E402  # type: ignore[import-not-found]
from teacher_primitives import LLMCache, VLLM_BASE_URL  # noqa: E402  # type: ignore[import-not-found]
from bank_io import bind_bank, read_bank  # noqa: E402  # type: ignore[import-not-found]
from model_utils import detect_served_model  # noqa: E402  # type: ignore[import-not-found]
from metrics import corpus_bleu  # noqa: E402  # type: ignore[import-not-found]
from registry import load_aux_prompts, load_prompt_set, unit_prompt_texts
from utils_prompt import read_prompt  # noqa: E402  # type: ignore[import-not-found]
from reporting import (  # noqa: E402  # type: ignore[import-not-found]
    render_ablation_qa_bleu_latex,
    render_ablation_qa_bleu_text,
)
from invariance import InvarianceConfig  # noqa: E402  # type: ignore[import-not-found]
from qa_generation import build_question_bank  # noqa: E402  # type: ignore[import-not-found]
from answer_generation import answer_bank  # noqa: E402  # type: ignore[import-not-found]
from slt_predictions import AblationPredictionsLoader  # noqa: E402  # type: ignore[import-not-found]
from compute_report import (  # noqa: E402  # type: ignore[import-not-found]
    build_compute_report, count_jsonl_lines, model_slug, snapshot_environment, write_compute_report,
)

OUT_DIR = bootstrap.REPO / "results" / "main" / "ablation_qa_vs_bleu"
PRED_ROOT = bootstrap.SLT_PREDICTIONS_DIR
LANG_BY_DATASET = {"phoenix": "de", "csl": "zh"}
N_OPTIONS = 6

# BLEU scoring convention matching the prediction driver / original eval.
_CJK_RE = re.compile(r"([一-鿿　-〿＀-￯])")
_FW = str.maketrans({"？": "?", "，": ",", "！": "!", "：": ":", "；": ";", "（": "(", "）": ")", "、": ",", "　": " "})


def _score_bleu(dataset: str, preds, refs):
    if not preds:
        return None
    if dataset == "csl":
        cj = lambda t: re.sub(r"\s+", " ", _CJK_RE.sub(r" \1 ", (t or "").translate(_FW))).strip()  # noqa: E731
        return round(corpus_bleu([cj(p) for p in preds], [cj(r) for r in refs]), 4)
    return round(corpus_bleu([p + " ." for p in preds], [r + " ." for r in refs]), 4)


def _resolve_report_dir(base: Path, model):
    if model:
        return base / model_slug(model)
    cands = [d for d in sorted(base.glob("*")) if (d / "results.json").exists()]
    if len(cands) == 1:
        return cands[0]
    raise SystemExit(f"--report-only: pass --model to pick a run dir under {base} (found {[d.name for d in cands]}).")


def _add_scores(rows, floor=None):
    """Add retention (raw) and, when a mismatch floor is available, floor-corrected
    retention + grounding factor, all ADDITIVE, in place. Returns rows.

      bleu_ret / qa_ret    = metric(cond) / metric(baseline) * 100          (raw)
      bleu_ret_fc/qa_ret_fc= (metric-floor)/(baseline-floor) * 100          (floor-corrected)
      grounding_qa/_bleu   = 1 - ret_fc/100  (fraction of the model's input-contributed
                             content the distortion ablates; QA = content grounding)
    """
    base = next((r for r in rows if r["condition"] == "baseline"), None)
    b0 = base["bleu4"] if base else None
    q0 = base["qa"] if base else None
    bf = floor.get("bleu") if floor else None
    qf = floor.get("qa") if floor else None
    for r in rows:
        b, q = r.get("bleu4"), r.get("qa")
        r["bleu_ret"] = round(b / b0 * 100, 1) if (b0 and b is not None) else None
        r["qa_ret"] = round(q / q0 * 100, 1) if (q0 and q is not None) else None
        # floor-corrected retention + grounding factor
        if bf is not None and b is not None and b0 is not None and (b0 - bf) > 0:
            r["bleu_ret_fc"] = round((b - bf) / (b0 - bf) * 100, 1)
            r["grounding_bleu"] = round(1 - r["bleu_ret_fc"] / 100, 3)
        else:
            r["bleu_ret_fc"] = r.get("bleu_ret_fc"); r["grounding_bleu"] = r.get("grounding_bleu")
        if qf is not None and q is not None and q0 is not None and (q0 - qf) > 0:
            r["qa_ret_fc"] = round((q - qf) / (q0 - qf) * 100, 1)
            r["grounding_qa"] = round(1 - r["qa_ret_fc"] / 100, 3)
        else:
            r["qa_ret_fc"] = r.get("qa_ret_fc"); r["grounding_qa"] = r.get("grounding_qa")
    return rows


def _write_outputs(out_dir: Path, meta, datasets, bank):
    if bank is not None:
        (out_dir / "questions.jsonl").write_text(
            "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in bank), encoding="utf-8")
    (out_dir / "results.json").write_text(
        json.dumps({"meta": meta, "models": datasets}, indent=2, ensure_ascii=False), encoding="utf-8")
    blocks = []
    for d in datasets:
        rows = _add_scores(d["conditions"], d.get("floor"))
        blocks.append(render_ablation_qa_bleu_text(d["model"], rows, d.get("floor")))
        blocks.append(render_ablation_qa_bleu_latex(d["model"], rows, d.get("floor")))
    (out_dir / "tables.txt").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def _floor_pass(cache, answer_model, prompts, bank, q_by_seg, base_pred, refs,
                dataset, n_options, concurrency, seed, floor_limit):
    """Mismatch floor: answer each sample's questions with a DIFFERENT sample's
    baseline prediction (a coherent but wrong-day forecast). This is the metric
    value with NO content match, the anchor for floor-corrected retention /
    grounding. Returns {'qa', 'bleu', 'n'}."""
    sids = [s for s in q_by_seg if s in base_pred]
    sids = sorted(sids)
    if floor_limit and floor_limit < len(sids):
        sids = sorted(random.Random(seed).sample(sids, floor_limit))
    n = len(sids)
    if n < 2:
        return None
    offset = n // 2                                    # guarantees a different sample
    mism = {sids[i]: base_pred[sids[(i + offset) % n]] for i in range(n)}
    seg_by_id = {s: {"cand": mism[s]} for s in sids}
    bank_c = [q for q in bank if q["seg_id"] in seg_by_id]
    ans = answer_bank(cache, answer_model, prompts.answerer, n_options, bank_c, seg_by_id,
                      ["cand"], concurrency, desc="floor(mismatch)")
    per = []
    for s in sids:
        qs = q_by_seg[s]
        nc = sum(1 for q in qs if ans.get((q["qid"], "cand")) == q["gold_index"])
        per.append(nc / len(qs))
    qa_floor = round(statistics.mean(per) * 100, 4)
    bleu_floor = _score_bleu(dataset, [mism[s] for s in sids], [refs[s] for s in sids])
    return {"qa": qa_floor, "bleu": bleu_floor, "n": n}


def main() -> None:
    p = argparse.ArgumentParser(description="SLT input-ablation: QA vs BLEU-4 sensitivity.")
    p.add_argument("--dataset", choices=["phoenix", "csl"], default="phoenix")
    p.add_argument("--models", nargs="+", default=None, help="Model keys (default: all with predictions).")
    p.add_argument("--conditions", nargs="+", default=None, help="Condition subset (default: all present).")
    p.add_argument("--limit", type=int, default=0, help="Sample the QA bank to N references (0 = all).")
    p.add_argument("--n-questions", type=int, default=0,
                   help="Cap on admitted questions per reference (0 = uncapped, the default). "
                        "Scores aggregate over items globally, so a cap bounds cost only.")
    p.add_argument("--answer-scope", choices=["none", "ref", "unit"], default="none",
                   help="Reach of the subsampler's duplicate-answer rule (only applies with "
                        "--n-questions > 0): 'none' (default) leaves repetition to the "
                        "per-unit dedup pass; 'ref' admits an answer once per reference; "
                        "'unit' once per anchoring unit.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--backend-url", default=None)
    p.add_argument("--model", default=None, help="LLM (default: auto-detect served vLLM).")
    p.add_argument("--gen-model", default=None)
    p.add_argument("--reasoning-effort", "--effort", dest="effort",
                   choices=["low", "medium", "high", ""], default="low")
    p.add_argument("--no-floor", action="store_true",
                   help="Skip the mismatch-floor pass (then only raw retention is reported).")
    p.add_argument("--floor-limit", type=int, default=0,
                   help="Samples for the mismatch-floor estimate (0 = all question-bearing samples).")
    p.add_argument("--pred-root", type=Path, default=PRED_ROOT)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--answer-prompt", type=Path, default=None,
                   help="Answer with this prompt file instead of the language's answerer, "
                        "e.g. src/prompts/legacy/answerer_de_corruption_sweep.txt to re-answer "
                        "the Phoenix corruption-sweep bank as the paper's sweep did.")
    p.add_argument("--bank", type=Path, default=None,
                   help="Score against an existing bank instead of generating one, e.g. "
                        "data/qa_banks/phoenix.jsonl.gz to score a new model on the "
                        "paper's bank. Released banks store ref_sha256; your references are "
                        "checked against it.")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--fresh", action="store_true",
                   help="Wipe this LLM's cache + results before running (default AUTO-RESUMES).")
    args = p.parse_args()

    limit = None if args.limit <= 0 else args.limit
    loader = AblationPredictionsLoader(args.pred_root, dataset=args.dataset)
    lang = LANG_BY_DATASET[args.dataset]

    if args.report_only:
        run_dir = _resolve_report_dir(args.out_dir, args.model)
        res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        qpath = run_dir / "questions.jsonl"      # absent unless this run was regenerated here
        bank = read_bank(qpath) if qpath.is_file() else None
        _write_outputs(run_dir, res.get("meta", {}), res["models"], bank)
        print((run_dir / "tables.txt").read_text(encoding="utf-8"))
        return

    models = args.models or loader.models()
    if not models:
        sys.exit(f"No models with predictions under {args.pred_root} for dataset={args.dataset}.")

    prompts = load_prompt_set(lang)
    if args.answer_prompt:
        prompts = dataclasses.replace(prompts, answerer=read_prompt(args.answer_prompt))
    aux = load_aux_prompts()

    url = (args.backend_url or VLLM_BASE_URL).rstrip("/")
    B.VLLM_REASONING_EFFORT = args.effort
    model = args.model
    if model is None:
        model = detect_served_model(url)
        if not model:
            sys.exit(f"No served model at {url}. Start vLLM or pass --model.")
        print(f"Auto-detected served vLLM model: {model}")
    gen_model = args.gen_model or model

    cfg = InvarianceConfig(n_questions=args.n_questions, seed=args.seed,
                           concurrency=args.concurrency, n_options=N_OPTIONS)

    run_dir = args.out_dir / model_slug(model)
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_path = run_dir / "cache.jsonl"
    results_path = run_dir / "results.json"

    # ---- resume (default) vs --fresh ----------------------------------------
    prior_models, done = [], set()
    if args.fresh:
        for f in (cache_path, results_path, run_dir / "tables.txt", run_dir / "questions.jsonl"):
            if f.exists():
                f.unlink()
        print("--fresh: wiped cache + results.")
    elif results_path.exists():
        try:
            prior = json.loads(results_path.read_text(encoding="utf-8")).get("models", [])
            prior_models = prior
            done = {(d["model"], c["condition"]) for d in prior for c in d["conditions"]}
            if done:
                print(f"Resuming: {len(done)} (model,condition) pairs already scored; "
                      f"reusing {count_jsonl_lines(cache_path)} cached LLM calls.")
        except Exception:  # noqa: BLE001
            prior_models, done = [], set()

    env = snapshot_environment()
    llm_before = count_jsonl_lines(cache_path)
    cache = LLMCache(cache_path, url, backend="vllm")
    print(f"LLM: {model} @ {url}  dataset={args.dataset}  models={models}\nOut dir: {run_dir}")
    t0 = time.time()

    # ---- QA bank: generate ONCE from the references -------------------------
    refs = loader.references(models[0])                       # {sample_id: gold reference}
    sids = sorted(refs)
    if limit and limit < len(sids):
        sids = sorted(random.Random(args.seed).sample(sids, limit))
    segments = [{"seg_id": s, "reference": refs[s], "set": args.dataset,
                 "pair": lang, "line": i, "source": ""} for i, s in enumerate(sids)]
    if args.bank:
        # Reuse a fixed bank. Questions are only valid for the exact reference they were
        # generated from, so a reference that differs from the bank's is dropped loudly.
        bank, differ = bind_bank(read_bank(args.bank), {s: refs[s] for s in sids})
        if differ:
            print(f"[bank] WARNING: {len(differ)} references differ from the bank's and are "
                  f"skipped, e.g. {sorted(differ)[0]!r}. See data/qa_banks/README.md for the "
                  f"exact reference normalisation per dataset.", flush=True)
        if not bank:
            sys.exit(f"No question in {args.bank} matches these predictions' sample ids and references.")
        n_gen = None
        print(f"[bank] loaded {len(bank)} questions from {args.bank}", flush=True)
    else:
        print(f"\n[bank] gen+QC over {len(segments)} references ...", flush=True)
        bank, n_gen = build_question_bank(
            cache,
            gen_model,
            segments,
            cfg.n_questions,
            cfg.concurrency,
            desc="bank gen+QC",
            answer_prompt=prompts.answerer,
            n_options=cfg.n_options,
            not_stated=prompts.not_stated,
            world_knowledge_probe=cfg.world_knowledge_probe,
            ambiguity_gate=cfg.ambiguity_gate,
            ambiguity_prompt=aux["ambiguity"],
            unit_prompts=unit_prompt_texts(prompts),
            answer_scope=args.answer_scope)
    q_by_seg: dict = {}
    for q in bank:
        q_by_seg.setdefault(q["seg_id"], []).append(q)
    print(f"[bank] {len(bank)} questions" + (f" admitted of {n_gen}" if n_gen else "")
          + f" over {len(q_by_seg)} references", flush=True)

    meta = {"model": model, "gen_model": gen_model, "backend": "vllm", "effort": args.effort,
            "dataset": args.dataset, "lang": lang, "n_questions": args.n_questions,
            "limit": limit, "seed": args.seed,
            "answer_scope": args.answer_scope,
            "n_bank": len(bank), "n_refs_with_q": len(q_by_seg), "n_generated": n_gen,
            "bank_from": str(args.bank) if args.bank else None}

    # ---- answer each (model, condition), score QA + BLEU on the SAME samples -
    # Process baseline FIRST: every retention in the interim table (printed after each
    # condition) is relative to it.
    _PRIORITY = ["baseline"]

    def _order(avail):
        return [c for c in _PRIORITY if c in avail] + [c for c in avail if c not in _PRIORITY]

    floor_limit = None if args.floor_limit <= 0 else args.floor_limit
    out_models = {d["model"]: d for d in prior_models}       # resume-merge by model
    for mdl in models:
        # An explicit --conditions list is a request, not a promise: models differ in
        # which conditions were decoded (the SLRT families support only a subset), so
        # intersect with what this model actually has rather than letting the loader
        # raise FileNotFoundError partway through a sweep.
        avail = list(loader.conditions(mdl))
        if args.conditions:
            absent = [c for c in args.conditions if c not in avail]
            if absent:
                print(f"  {mdl}: no predictions for {', '.join(absent)} , skipped.", flush=True)
            conds = _order([c for c in args.conditions if c in avail])
        else:
            conds = _order(avail)
        entry = out_models.setdefault(mdl, {"model": mdl, "conditions": []})
        cond_by_name = {c["condition"]: c for c in entry["conditions"]}
        # ---- mismatch-floor pass (once per model; resume-aware) --------------
        if not args.no_floor and not entry.get("floor"):
            base_pred = loader.predictions(mdl, "baseline")
            fl = _floor_pass(cache, model, prompts, bank, q_by_seg, base_pred, refs,
                             args.dataset, N_OPTIONS, cfg.concurrency, args.seed, floor_limit)
            if fl:
                entry["floor"] = fl
                print(f"  {mdl}/floor(mismatch): n={fl['n']}  QA={fl['qa']}%  BLEU={fl['bleu']}", flush=True)
                _write_outputs(run_dir, meta, list(out_models.values()), bank)
        for cond in conds:
            if (mdl, cond) in done:
                continue
            preds = loader.predictions(mdl, cond)
            # samples with a question AND a prediction (same set for BLEU and QA)
            use = [s for s in q_by_seg if s in preds]
            if not use:
                continue
            seg_by_id = {s: {"cand": preds[s]} for s in use}
            bank_c = [q for q in bank if q["seg_id"] in seg_by_id]
            answers = answer_bank(cache, model, prompts.answerer, N_OPTIONS, bank_c, seg_by_id,
                                  ["cand"], cfg.concurrency, desc=f"{mdl}/{cond}")
            per_sample = []
            for s in use:
                qs = q_by_seg[s]
                nc = sum(1 for q in qs if answers.get((q["qid"], "cand")) == q["gold_index"])
                per_sample.append({"sample_id": s, "qa_acc": round(nc / len(qs), 4),
                                   "n_correct": nc, "n_q": len(qs)})
            # GLOBAL (micro) aggregation: every admitted question counts once, so a
            # reference weighs in proportion to the content it carries. The former
            # per-reference mean gave a 1-question reference the same weight as a
            # 20-question one, i.e. ~20x the weight per unit of content, and it flattered
            # every system by 1.8-3.6 points because systems do better on short, sparse
            # references. `qa_macro` is kept alongside for comparability with numbers
            # produced before the change; `per_sample` is retained because a bootstrap CI
            # must still resample REFERENCES (items within one share a passage and a
            # translation, so resampling items independently understates the interval).
            n_correct = sum(r["n_correct"] for r in per_sample)
            n_total = sum(r["n_q"] for r in per_sample)
            qa_micro = round(100 * n_correct / n_total, 4) if n_total else None
            qa_macro = round(statistics.mean(r["qa_acc"] for r in per_sample) * 100, 4)
            bleu = _score_bleu(args.dataset, [preds[s] for s in use], [refs[s] for s in use])
            rec = {"condition": cond, "n": len(use), "bleu4": bleu, "qa": qa_micro,
                   "qa_macro": qa_macro, "n_q": n_total, "per_sample": per_sample}
            cond_by_name[cond] = rec
            entry["conditions"] = list(cond_by_name.values())
            print(f"  {mdl}/{cond}: n={len(use)}  BLEU-4={bleu}  QA={qa_micro}% (macro {qa_macro}%)", flush=True)
            _write_outputs(run_dir, meta, list(out_models.values()), bank)   # crash-safe
            # interim table for this model (retention needs baseline, done first)
            print("\n" + render_ablation_qa_bleu_text(
                mdl, _add_scores(entry["conditions"], entry.get("floor")), entry.get("floor")),
                flush=True)

    cache.close()
    wall = time.time() - t0
    datasets = list(out_models.values())
    _write_outputs(run_dir, meta, datasets, bank)
    comp = build_compute_report(env, wall_clock_s=wall, concurrency=args.concurrency,
                                llm_calls_new=count_jsonl_lines(cache_path) - llm_before,
                                model=model, backend="vllm")
    write_compute_report(run_dir, comp)
    print("\n" + (run_dir / "tables.txt").read_text(encoding="utf-8"))
    print(f"\nTotal wall-clock: {wall:.0f}s\n-> {run_dir}/tables.txt | results.json")


if __name__ == "__main__":
    main()
