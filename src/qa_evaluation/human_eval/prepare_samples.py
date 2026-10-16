#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# prepare_samples.py: build the frozen annotation pack for the human evaluation.
#
# A run persists only the ADMITTED question bank: the extracted spans, the
# span->question provenance, the gate decisions on rejected items and the LLM's
# per-item answers all live in the (untracked, regenerable) LLM cache. So the pack is
# built by a TRACED run over a sample of references (Phoenix-2014T, CSL-Daily,
# OPUS-Parcus or WMT MQM): traced_pipeline calls the shipped unit_pipeline stages one
# at a time and records what each kept and dropped, so the pack an annotator judges is
# built by the code that builds the banks the metric scores.
#
# The reference sample is split into three DISJOINT pools:
#   pool A  ->  stages 1, 2, 2b, 3  (units, questions, repetition decisions, options)
#   pool B  ->  stage 5             (answering system output)
#   pool C  ->  stage 4             (gate-rejected items): traced, never annotated whole
# so an annotator can never have read the reference of a question they later
# answer from a system hypothesis.
#
# Pool C exists for two reasons. Stage 4 SHOWS the reference, so drawing it from pool B
# would let an annotator read a pool-B reference in stage 4 and then answer a question
# about that same reference from a system hypothesis in stage 5, which is exactly the
# contamination the split is supposed to prevent. And the
# gates are lopsided: per 100 references the ambiguity and round-trip gates each
# reject ~60 items but the world-knowledge probe rejects ~10, so a per-gate rate needs
# far more traced references than any annotation budget wants annotated. Tracing is
# cheap (~2.5 s/reference, cached); annotating is not. Pool C is traced only to
# harvest rejections.
#
# USAGE (vLLM server on :8000, from the repo root)
#   python src/qa_evaluation/human_eval/prepare_samples.py --pilot
#   python src/qa_evaluation/human_eval/prepare_samples.py --n-refs-a 60 --n-refs-b 60 ...
#   python src/qa_evaluation/human_eval/prepare_samples.py --offline        # stages 3+5, no LLM
#   python src/qa_evaluation/human_eval/prepare_samples.py --fill-teacher --pack <pack.json>
# -----------------------------------------------------------------------------

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

import teacher_primitives as B  # noqa: E402  # type: ignore[import-not-found]
from teacher_primitives import (  # noqa: E402  # type: ignore[import-not-found]
    LLMCache, VLLM_BASE_URL, build_answer_input, parse_choice, sha256_text,
)
from unit_pipeline import (  # noqa: E402  # type: ignore[import-not-found]
    CLOSED_CLASS, QPF_TEMPS, parse_json,
)
from model_utils import detect_served_model  # noqa: E402  # type: ignore[import-not-found]
from progress_logging import pmap  # noqa: E402  # type: ignore[import-not-found]
from registry import (  # noqa: E402  # type: ignore[import-not-found]
    NOT_STATED, load_aux_prompts, load_prompt_set, unit_prompt_texts,
)
from mqm_judgments import (  # noqa: E402  # type: ignore[import-not-found]
    HUMAN_REF, MQMLoader, datasets_for,
)
from opusparcus import OpusparcusLoader  # noqa: E402  # type: ignore[import-not-found]
from slt_predictions import AblationPredictionsLoader  # noqa: E402  # type: ignore[import-not-found]
from common import ANNOTATIONS_DIR, PACKS_DIR  # noqa: E402  # type: ignore[import-not-found]


HERE = Path(__file__).resolve().parent
PRED_ROOT = bootstrap.SLT_PREDICTIONS_DIR
SHIPPED_BANK = bootstrap.REPO / "results" / "main" / "ablation_qa_vs_bleu"   # run-dir banks, with references

# --- the reported Phoenix-2014T configuration (ablation_qa_vs_bleu.py defaults) ---
N_OPTIONS = 6
# 0 = UNCAPPED, the shipped default. Not a free parameter of the pack: a cap would
# subsample the bank the annotator judges but not the bank the metric scores, and the
# harness's whole claim is that those are the same bank.
N_QUESTIONS = 0

# Default target language per dataset. Phoenix-2014T is German only; OPUS-Parcus ships
# six languages and defaults to English, where stage 1 needs no gloss at all because the
# annotator reads the reference directly.
DEFAULT_LANG = {"phoenix": "de", "csl": "zh", "opusparcus": "en", "wmt": None}
GATES = ("roundtrip", "world_knowledge", "ambiguity")   # in firing order

# Annotation load per annotator. Pilot is ~1.5 h; standard is ~3-4 h and is the size
# at which the per-gate breakdowns stop being anecdotes.
#
# Measured yields per reference on Phoenix-2014T at the shipped defaults (30 traced
# references, uncapped): 5.4 units, 14.2 candidate questions, 4.1 units carrying more
# than one candidate (stage 2b's pool), 9.1 admitted items, 1.3 gate rejections.
#
# n_refs_a is 20 rather than 12 because stage 2b's pool is per UNIT: 12 references
# yield only ~21 judgements on kept candidates, so its false-keep rate would carry a
# +-18pp interval. Stage 1 costs two answers per reference whatever its span count, so
# the extra references are nearly free there.
#
# n_refs_c is only traced, never annotated in full: it exists so stage 4 can sample a
# balanced set over gates that fire at very different rates.
PRESETS = {
    "pilot":    {"n_refs_a": 20, "n_refs_b": 25, "n_refs_c": 200,
                 "n_questions_eval": 40, "n_dedup_eval": 60,
                 "n_options_eval": 30, "n_gating_eval": 21, "n_answer_eval": 50},
    "standard": {"n_refs_a": 30, "n_refs_b": 60, "n_refs_c": 200,
                 "n_questions_eval": 150, "n_dedup_eval": 120,
                 "n_options_eval": 150, "n_gating_eval": 60, "n_answer_eval": 200},
}


# ---------------------------------------------------------------------------
# traced generation: mirrors qa_generation, recording decisions
# ---------------------------------------------------------------------------

def _ambiguity_indices(cache, model: str, reference: str, question: str,
                       content_opts: List[str], ambiguity_prompt: str) -> Optional[List[int]]:
    """unit_pipeline.options_ambiguous, returning WHICH options the gate accepted.

    Same call signature, so it hits the same cache entry the gate would."""
    payload = json.dumps({"passage": reference, "question": question, "answers": content_opts},
                         ensure_ascii=False)
    obj = parse_json(cache.call("wmt_qc_ambiguity", model, ambiguity_prompt, payload,
                                max_tokens=512, temperature=0.0))
    idxs = obj.get("correct") if isinstance(obj, dict) else (obj if isinstance(obj, list) else None)
    if not isinstance(idxs, list):
        return None
    return sorted({i for i in idxs if isinstance(i, int) and 0 <= i < len(content_opts)})


def trace_segment(cache, model: str, seg: Dict, prompts, aux: Dict,
                  texts: Dict[str, str], cap: int = N_QUESTIONS) -> Dict:
    """Trace one reference through the shipped content-unit pipeline.

    Delegates to traced_pipeline, which instruments unit_pipeline rather than
    reimplementing it, so the pack an annotator judges is built by the same code
    that builds the banks the metric scores."""
    from traced_pipeline import trace_split          # local: avoids an import cycle
    return trace_split(cache, model, seg, prompts, aux, texts, cap=cap)


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def load_corpus(args) -> Tuple[Dict[str, str], Dict[str, str], Dict]:
    """(references, hypotheses, meta) keyed by seg_id, for whichever corpus is asked for.

    Every corpus has the same shape as far as this harness is concerned: a reference the
    question bank is generated FROM, and (except for wmt) a second string the answerer is
    asked to answer from. What differs is where that second string comes from.

      phoenix/csl  reference = the gold spoken-language translation, hypothesis = an SLT
                   system's baseline output. Stage 5 measures whether the LLM reads a
                   machine translation the way a person does.
      opusparcus   reference = sent1, hypothesis = sent2 of a graded paraphrase pair. The
                   pair also carries a HUMAN annot_score in [1,4], which travels with the
                   stage-5 items: it is the only corpus here where human-LLM agreement
                   can be read against an independent judgement of how good the candidate
                   actually is, so a disagreement can be attributed rather than just
                   counted.
    """
    if args.dataset in ("phoenix", "csl"):
        loader = AblationPredictionsLoader(args.pred_root, dataset=args.dataset)
        if args.slt_model not in loader.models():
            raise SystemExit(f"No baseline predictions for {args.slt_model} under "
                             f"{args.pred_root}.")
        return (loader.references(args.slt_model),
                loader.predictions(args.slt_model, "baseline"),
                {"system": args.slt_model, "condition": "baseline", "scores": {}})

    if args.dataset == "wmt":
        # HUMAN references only: ref-A, ref-B and any further rated human translation in
        # the release. MT outputs are excluded: extraction is measured on the kind of text
        # the metric generates its question bank FROM, which is always a human reference,
        # and a campaign's MT hypotheses are the candidate side instead. Every human
        # reference of a segment is taken as its own reference string, since each is an
        # independent translation and wmt21.en-de ships four of them.
        #
        # Stage 1 needs no candidate side, and stages 4/5 are the only ones that would, so
        # pool B and pool C must be 0 for this corpus until a system output is wired in.
        spec = next(d for d in datasets_for() if d.key == args.mqm_set)
        loader = MQMLoader(bootstrap.WMT_MQM_DIR, spec)
        if not loader.path.exists():
            raise SystemExit(f"MQM file missing for {spec.key}: {loader.path}")
        refs = {}
        for inst in loader.load_instances(include=(HUMAN_REF,)):
            text = " ".join((inst.hypothesis or "").split())
            if text:
                refs[f"{inst.system}#{inst.seg_id}"] = text
        if not refs:
            raise SystemExit(f"No human references found in {spec.key}.")
        n_sys = len({k.split("#", 1)[0] for k in refs})
        print(f"{spec.key}: {len(refs)} human reference strings from {n_sys} "
              f"reference system(s)")
        return refs, {}, {"system": spec.key, "condition": "human-references",
                          "scores": {}}

    pairs = OpusparcusLoader(bootstrap.OPUSPARCUS_DIR, lang=args.lang).load_pairs(
        limit=args.limit, seed=args.seed)
    if not pairs:
        raise SystemExit(f"No OPUS-Parcus pairs for {args.lang!r} under "
                         f"{bootstrap.OPUSPARCUS_DIR}.")
    return ({p.pid: p.reference for p in pairs},
            {p.pid: p.candidate for p in pairs},
            {"system": f"opusparcus-{args.lang}", "condition": "paraphrase",
             "scores": {p.pid: p.score for p in pairs}})


def stratified_refs(refs: Dict[str, str], n: int, rng: random.Random,
                    exclude: Optional[set] = None) -> List[str]:
    """Sample n sample_ids spread evenly over reference-length terciles.

    Phoenix references run from two-word fragments to full forecast sentences and
    the pipeline behaves very differently across that range; a flat random sample
    of 20 is mostly fragments."""
    pool = [s for s in sorted(refs) if s not in (exclude or set())]
    if n >= len(pool):
        return pool
    pool.sort(key=lambda s: (len(refs[s].split()), s))
    third = max(1, len(pool) // 3)
    buckets = [pool[:third], pool[third:2 * third], pool[2 * third:]]
    out: List[str] = []
    for i, b in enumerate(buckets):
        k = n // 3 + (1 if i < n % 3 else 0)
        out += rng.sample(b, min(k, len(b)))
    # top up if a bucket was short
    rest = [s for s in pool if s not in set(out)]
    out += rng.sample(rest, min(max(0, n - len(out)), len(rest)))
    return sorted(out)


def _round_robin(groups: Dict[str, List[Dict]], n: int, rng: random.Random) -> List[Dict]:
    """Take up to n items, cycling over groups so no single type dominates."""
    keys = sorted(groups)
    for k in keys:
        rng.shuffle(groups[k])
    out: List[Dict] = []
    while len(out) < n and any(groups[k] for k in keys):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


# ---------------------------------------------------------------------------
# pack assembly
# ---------------------------------------------------------------------------

def build_dedup_items(traces: List[Dict], n: int, rng: random.Random) -> List[Dict]:
    """Stage 2b: one repetition decision per judged unit.

    ONE designated candidate per unit, and each unit used at most once, so a candidate
    list is never shown to the annotator twice: a second look at the same list is a
    second judgement anchored on the first.

    Two strata, because the two rates have different denominators: only a DROPPED
    candidate can be a false drop, only a KEPT one a false keep. Which stratum a unit
    lands in is decided by the shuffle, not by whether the pipeline dropped anything
    there. The keep stratum must contain contested units (where the pass did drop
    something, just possibly not enough) as well as untouched ones, or the false-keep
    rate would only ever be measured where the pass declined to act."""
    drop_pool: List[Tuple[Dict, Dict, int]] = []
    keep_pool: List[Tuple[Dict, Dict, int]] = []
    for t in traces:
        for d in t.get("dedup", []):
            if not d["decided"]:            # one candidate: no LLM call, nothing to audit
                continue
            dropped = [i for i, c in enumerate(d["candidates"]) if not c["kept"]]
            kept = [i for i, c in enumerate(d["candidates"]) if c["kept"]]
            if dropped:
                drop_pool.append((t, d, rng.choice(dropped)))
            if kept:
                keep_pool.append((t, d, rng.choice(kept)))
    rng.shuffle(drop_pool)
    rng.shuffle(keep_pool)

    used: set = set()
    chosen: List[Tuple[Dict, Dict, int, str]] = []

    def take(pool: List[Tuple[Dict, Dict, int]], limit: int, stratum: str) -> None:
        got = 0
        for t, d, idx in pool:
            if got >= limit or len(chosen) >= n:
                return
            key = (t["seg_id"], d["unit"])
            if key in used:
                continue
            used.add(key)
            chosen.append((t, d, idx, stratum))
            got += 1

    half = n // 2
    take(drop_pool, half, "drop")
    take(keep_pool, n - len(chosen), "keep")
    take(drop_pool, n - len(chosen), "drop")        # top up if a stratum ran dry
    chosen.sort(key=lambda c: (c[0]["seg_id"], c[1]["unit_position"], c[1]["unit"]))
    return [{"item_id": f"R{i:04d}", "seg_id": t["seg_id"], "reference": t["reference"],
             "unit": d["unit"], "unit_position": d["unit_position"],
             "candidates": [{"question": c["question"], "answer": c["answer"]}
                            for c in d["candidates"]],
             "target": idx, "stratum": stratum,
             # The verdict under audit. Hidden from the annotator, like stage 3's key.
             "pipeline_kept": [c["kept"] for c in d["candidates"]]}
            for i, (t, d, idx, stratum) in enumerate(chosen, 1)]


def build_stage_items(traces_a: List[Dict], traces_b: List[Dict], traces_c: List[Dict],
                      preds: Dict[str, str], args, rng: random.Random,
                      corpus: Optional[Dict] = None) -> Dict[str, List[Dict]]:
    # --- stage 1: every pool-A reference -------------------------------------
    # Spans copied out of the sentence, each with the word
    # position the question generator anchored on.
    s1 = [{"item_id": f"F{i:04d}", "seg_id": t["seg_id"], "reference": t["reference"],
           "lang": args.lang,
           "units": [{"unit_id": f"{t['seg_id']}#u{j}", "unit": u["unit"],
                      "position": u["position"]}
                     for j, u in enumerate(t["units"], 1)]}
          for i, t in enumerate(traces_a, 1)]

    # --- stage 2b: repetition decisions over pool A's units ------------------
    s2b = build_dedup_items(traces_a, args.n_dedup_eval, rng)

    # --- stage 2: admitted questions, spread over source spans ---------------
    # unit_item_count travels with the item: generation is uncapped, so the quality
    # question is whether a unit's 4th admitted question is as good as its 1st, and a
    # round-robin sample over units flattens exactly that.
    per_unit: Dict[Tuple[str, str], int] = Counter()
    for t in traces_a:
        for a in t["admitted"]:
            per_unit[(a["seg_id"], a["unit"])] += 1
    by_type: Dict[str, List[Dict]] = defaultdict(list)
    for t in traces_a:
        for a in t["admitted"]:
            by_type[a["unit"]].append(a)          # spread over source units
    picked = _round_robin(by_type, args.n_questions_eval, rng)
    picked.sort(key=lambda a: (a["seg_id"], a["qid"]))
    s2 = [{"item_id": f"Q{i:04d}", "seg_id": a["seg_id"], "qid": a["qid"],
           "reference": a["reference"], "unit": a["unit"],
           "unit_item_count": per_unit[(a["seg_id"], a["unit"])],
           "question": a["question"]} for i, a in enumerate(picked, 1)]

    # --- stage 3: a subset of stage 2's items, with their options ------------
    # probe_choice is the world-knowledge gate's own answer with the passage withheld.
    # It is what part 0's closed-book human answer is measured against: an admitted item
    # is one the probe could not answer, so a human who can is the gate's residual miss.
    sub = rng.sample(picked, min(args.n_options_eval, len(picked)))
    sub.sort(key=lambda a: (a["seg_id"], a["qid"]))
    s3 = [{"item_id": f"O{i:04d}", "seg_id": a["seg_id"], "qid": a["qid"],
           "reference": a["reference"], "question": a["question"],
           "options": a["options"], "gold_index": a["gold_index"],
           "probe_choice": (a.get("gate_detail") or {}).get("probe_choice")}
          for i, a in enumerate(sub, 1)]

    # --- stage 4: rejected items, balanced over the gates that fired ---------
    # Pool A + pool C only. Never pool B: stage 4 displays the reference, and pool B's
    # references are the ones stage 5 asks the annotator to judge from a hypothesis
    # alone.
    by_gate: Dict[str, List[Dict]] = defaultdict(list)
    for t in traces_a + traces_c:
        for r in t["rejected"]:
            by_gate[r["gate"]].append(r)
    rej = _round_robin({g: by_gate.get(g, []) for g in GATES}, args.n_gating_eval, rng)
    rng.shuffle(rej)                                   # do not group by gate on screen
    s4 = [{"item_id": f"G{i:04d}", "seg_id": r["seg_id"], "qid": r["qid"],
           "reference": r["reference"], "question": r["question"], "options": r["options"],
           "gold_index": r["gold_index"], "gate": r["gate"], "gate_detail": r["gate_detail"]} for i, r in enumerate(rej, 1)]

    # --- stage 5: the answerer's own task, in two conditions -----------------
    # The same task twice, over DISJOINT halves of pool B:
    #   reference   the passage is the reference the questions came from
    #   hypothesis  the passage is a real system translation of that reference
    # Disjoint because a judge who has just read a reference remembers its content and
    # would answer the hypothesis item from memory rather than from the translation.
    #
    # The reference condition is a CONTROL on the judge, not an independent test of the
    # model: every admitted item passed the round-trip gate, which requires the answerer
    # to pick the key from the reference, so the model is right there by construction.
    # What it measures is whether a person recovers the same answer from text that
    # demonstrably contains it: the ceiling against which the hypothesis condition is read.
    corpus = corpus or {}
    system = corpus.get("system", args.slt_model)
    condition = corpus.get("condition", "baseline")
    scores = corpus.get("scores") or {}
    n_ref = args.n_answer_ref if args.n_answer_ref is not None else args.n_answer_eval // 2
    n_hyp = args.n_answer_hyp if args.n_answer_hyp is not None else args.n_answer_eval - n_ref

    segs_b = sorted({t["seg_id"] for t in traces_b})
    rng.shuffle(segs_b)
    half = len(segs_b) // 2
    for_ref, for_hyp = set(segs_b[:half]), set(segs_b[half:])
    by_seg = {t["seg_id"]: t for t in traces_b}

    def pick(seg_ids: set, need: int, want_pred: bool) -> List[Dict]:
        pool = [a for sid in sorted(seg_ids) for a in by_seg[sid]["admitted"]
                if (not want_pred) or sid in preds]
        got = rng.sample(pool, min(need, len(pool)))
        return sorted(got, key=lambda a: (a["seg_id"], a["qid"]))

    s5: List[Dict] = []
    for kind, chosen in (("reference", pick(for_ref, n_ref, False)),
                         ("hypothesis", pick(for_hyp, n_hyp, True))):
        for a in chosen:
            passage = a["reference"] if kind == "reference" else preds[a["seg_id"]]
            s5.append({"item_id": f"A{len(s5) + 1:04d}", "seg_id": a["seg_id"], "qid": a["qid"],
                       "passage": passage, "passage_kind": kind,
                       # kept so a reader of the pack can tell what was translated, and so
                       # the report can quote the pair; never shown for a hypothesis item.
                       "reference": a["reference"],
                       "question": a["question"], "options": a["options"],
                       "gold_index": a["gold_index"],
                       "slt_model": system if kind == "hypothesis" else "human reference",
                       "condition": condition if kind == "hypothesis" else "reference",
                       **({"human_score": scores[a["seg_id"]]} if a["seg_id"] in scores else {}),
                       "teacher_choice": None})

    return {"unit_extraction": s1, "question_generation": s2, "repetition": s2b,
            "answer_options": s3, "gating": s4, "answer_quality": s5}


# ---------------------------------------------------------------------------
# English glosses: a reading aid for the annotator
# ---------------------------------------------------------------------------

# Known gap: this prompt file is not in the repository, so building a non-English pack
# needs --no-gloss (or a gloss prompt supplied at this path).
GLOSS_PROMPT = HERE / "gloss_prompt.txt"


def gloss_stage1(cache, model: str, items: List[Dict], concurrency: int) -> int:
    """Fill reference_en / unit_en / left_out_en on the stage-1 items, one call per
    unique string.

    Stage 1 is the safe case for a model-written gloss. Stages 3 and 5 ask the annotator
    to answer the same item the LLM answered, so a gloss there can carry that model's
    reading into the very judgement that measures agreement with it (see gloss_stage3
    and gloss_stage5). Stage 1 asks neither question: whether a span is IN the sentence
    is decidable on the surface form, and whether a left-out word is content needs that
    word's meaning, not the LLM's answer.

    Every fragment is glossed INSIDE the reference it came from. A bare span glossed
    alone comes back junk ('starke böen' as "strong boeans", 'am wetter' as "I am
    wetter"), and the context line fixes both.

    The LEFT-OUT words are glossed too, and they are where the aid matters most: the
    recall question asks whether a word the extractor skipped was content, which is a
    question about what the word MEANS, and what is left over after the closed-class
    filter is almost entirely bare function words. 'wieder' -> "again" is content;
    'denn' -> "for" is a connector. Which words those are is computed by importing the
    stage-1 CLI's own splitter, so the glossed list cannot drift from the numbered list
    the annotator is shown.
    """
    from human_eval_unit_extraction import split_left_out
    jobs = set()
    for it in items:
        if it.get("reference"):
            jobs.add((it["reference"], ""))
            for u in it.get("units", []):
                if u.get("unit"):
                    jobs.add((u["unit"], it["reference"]))
            for _pos, word in split_left_out(it)[0]:        # asked-about words only
                jobs.add((word, it["reference"]))
    todo = sorted(jobs)
    if not todo:
        return 0
    prompt = GLOSS_PROMPT.read_text(encoding="utf-8")

    def work(job: Tuple[str, str]) -> str:
        text, ctx = job
        user = f"CONTEXT: {ctx}\nTEXT: {text}" if ctx and ctx != text else f"TEXT: {text}"
        return (cache.call("human_eval_gloss", model, prompt, user,
                           max_tokens=512, temperature=0.0) or "").strip()

    gloss = {j: g for j, g in zip(todo, pmap(work, todo, concurrency, "glossing")) if g}
    for it in items:
        if gloss.get((it.get("reference"), "")):
            it["reference_en"] = gloss[(it["reference"], "")]
        for u in it.get("units", []):
            if gloss.get((u.get("unit"), it.get("reference"))):
                u["unit_en"] = gloss[(u["unit"], it["reference"])]
        # Keyed by the surface word: the same word left out twice in one reference gets
        # the same gloss, which is also why it costs one call rather than two.
        words = {w: gloss[(w, it["reference"])] for _pos, w in split_left_out(it)[0]
                 if gloss.get((w, it.get("reference")))}
        if words:
            it["left_out_en"] = words
    return len(todo)


def gloss_stage2(cache, model: str, items: List[Dict], concurrency: int) -> int:
    """Fill reference_en / unit_en / question_en on the stage-2 items.

    Stage 2 is glossed for the same reason stage 1 is, and unlike stages 3 and 5 it can
    be: it never shows an answer and never measures agreement with the LLM, so a
    model-written gloss cannot leak the LLM's own choice into a judgement about the
    LLM. The residual confound is real but narrower: a gloss that silently repairs a
    misreading hides exactly the invented binding the `grounded_binding` code is there to
    catch (a reference saying `im südosten` with a question saying `im Süden und Osten`
    reads as grounded if both are glossed 'in the southeast'). The CLI therefore prints
    the gloss BESIDE the original and tells the judge to decide the binding on the
    original.
    """
    jobs = set()
    for it in items:
        ref = it.get("reference")
        if not ref:
            continue
        jobs.add((ref, ""))
        for key in ("unit", "question"):
            if it.get(key):
                jobs.add((it[key], ref))
    todo = sorted(jobs)
    if not todo:
        return 0
    prompt = GLOSS_PROMPT.read_text(encoding="utf-8")

    def work(job: Tuple[str, str]) -> str:
        text, ctx = job
        user = f"CONTEXT: {ctx}\nTEXT: {text}" if ctx and ctx != text else f"TEXT: {text}"
        return (cache.call("human_eval_gloss", model, prompt, user,
                           max_tokens=512, temperature=0.0) or "").strip()

    gloss = {j: g for j, g in zip(todo, pmap(work, todo, concurrency, "glossing stage 2")) if g}
    for it in items:
        ref = it.get("reference")
        if gloss.get((ref, "")):
            it["reference_en"] = gloss[(ref, "")]
        for key in ("unit", "question"):
            if gloss.get((it.get(key), ref)):
                it[f"{key}_en"] = gloss[(it[key], ref)]
    return len(todo)



def gloss_marked(cache, model: str, items: List[Dict], concurrency: int) -> int:
    """Fill reference_marked / reference_marked_en: the reference with every extractable
    span bracketed, and a gloss of THAT, brackets carried across.

    Glossing the marked source rather than matching span glosses into a freely written
    reference gloss, because the two glosses are generated independently and a span's
    gloss appears verbatim in its reference's gloss only about 78% of the time
    ('regenschauer' -> "rain showers" against a reference gloss reading "showers"). String
    matching would therefore leave a fifth of spans silently unmarked in English, and an
    annotator could not tell a mismatch from a span that carries nothing.

    The model occasionally answers with single brackets; that is repaired when the count
    is right. Anything else is discarded rather than shown half-marked."""
    from human_eval_unit_extraction import marked_reference
    prompt = GLOSS_PROMPT.read_text(encoding="utf-8")
    todo = [it for it in items if it.get("units") and it.get("reference")]
    if not todo:
        return 0

    def work(it: Dict) -> Tuple[str, Optional[str]]:
        marked, _hidden = marked_reference(it)
        n = marked.count("[[")
        user = ("TEXT contains [[ ]] markers. Reproduce EVERY marker in your gloss, "
                "wrapping the English words that correspond to the marked source words. "
                "Do not add or drop markers.\n"
                f"TEXT: {marked}")
        got = (cache.call("human_eval_gloss_marked", model, prompt, user,
                          max_tokens=512, temperature=0.0) or "").strip()
        if got.count("[[") != n or got.count("]]") != n:
            if n and got.count("[") == n and got.count("]") == n:   # single-bracket reply
                got = got.replace("[", "[[").replace("]", "]]")
            else:
                got = ""
        return marked, (got or None)

    kept = 0
    for it, (marked, gloss) in zip(todo, pmap(work, todo, concurrency, "marked glosses")):
        it["reference_marked"] = marked
        if gloss:
            it["reference_marked_en"] = gloss
            kept += 1
    return kept


def gloss_stage3(cache, model: str, items: List[Dict], concurrency: int) -> int:
    """Literal English glosses for stage 3's reference, question and every option.

    A LITERAL gloss, not a fluent translation, and the distinction is load-bearing: two of
    the distractor codes ask whether an option is a synonym of the key or in the wrong
    register, and a fluent translation normalises both away: it can invent synonymy the
    source does not have, or hide synonymy it does. The gloss prompt is explicitly told to
    keep broken input broken.

    Every option is glossed INSIDE its reference, since a bare fragment glossed alone comes
    back junk. The glosses are shown BESIDE the originals, never instead of them: stage 3
    asks the annotator to answer the item the model answered, so a gloss written by that
    same model can carry its misreading into the judgement measuring agreement with it.
    Prefer --gloss-model with a second served model, and record which model wrote them."""
    prompt = GLOSS_PROMPT.read_text(encoding="utf-8")
    jobs = set()
    for it in items:
        ref = it.get("reference") or ""
        if not ref:
            continue
        jobs.add((ref, ""))
        jobs.add((it["question"], ref))
        for o in it.get("options") or []:
            jobs.add((o, ref))
    todo = sorted(jobs)
    if not todo:
        return 0

    def work(job: Tuple[str, str]) -> str:
        text, ctx = job
        user = f"CONTEXT: {ctx}\nTEXT: {text}" if ctx and ctx != text else f"TEXT: {text}"
        return (cache.call("human_eval_gloss", model, prompt, user,
                           max_tokens=512, temperature=0.0) or "").strip()

    got = {j: g for j, g in zip(todo, pmap(work, todo, concurrency, "glossing stage 3")) if g}
    for it in items:
        ref = it.get("reference") or ""
        if got.get((ref, "")):
            it["reference_en"] = got[(ref, "")]
        if got.get((it["question"], ref)):
            it["question_en"] = got[(it["question"], ref)]
        opts = it.get("options") or []
        if any(got.get((o, ref)) for o in opts):
            it["options_en"] = [got.get((o, ref), "") for o in opts]
    return len(todo)


def fill_stage2_options(pack_path: Path, items: List[Dict]) -> int:
    """Attach each stage-2 question's answer options to its item, from the traced run.

    Stage 2 deliberately withholds the key, so the pack does not carry it. Recovering it
    is a join on qid against traces.jsonl, which records every admitted item's options and
    gold index. Nothing is regenerated, so the options attached here are exactly the ones
    the metric scores. Revealing them to a judge ANCHORS the judgement on the key, which
    is why the CLI only shows them when asked and marks the response when it does."""
    tr = pack_path.parent / "traces.jsonl"
    if not tr.exists():
        raise SystemExit(f"No {tr}: options can only be recovered from a traced pack.")
    adm: Dict[str, Dict] = {}
    for line in tr.read_text(encoding="utf-8").splitlines():
        if line.strip():
            for a in json.loads(line).get("admitted", []):
                adm[a["qid"]] = a
    n = 0
    for it in items:
        a = adm.get(it.get("qid"))
        if not a:
            continue
        it["options"] = a["options"]
        it["gold_index"] = a["gold_index"]
        it["correct_answer"] = a["correct_answer"]
        n += 1
    return n


def gloss_stage5(cache, model: str, items: List[Dict], concurrency: int) -> int:
    """Literal glosses for stage 5's passage, question and options.

    Same reasoning as stage 3: a reading aid beside the original, never instead of it.
    The confound is sharper here than anywhere else, because stage 5 measures agreement
    with the very model that would write the gloss, so prefer --gloss-model, and note
    that a gloss of a MACHINE translation must keep it broken: a gloss that repairs a
    disfluent hypothesis hands the judge content the translation did not carry, which
    would inflate agreement in the metric's favour."""
    prompt = GLOSS_PROMPT.read_text(encoding="utf-8")
    jobs = set()
    for it in items:
        psg = it.get("passage") or it.get("hypothesis") or ""
        if not psg:
            continue
        jobs.add((psg, ""))
        jobs.add((it["question"], psg))
        for o in it.get("options") or []:
            jobs.add((o, psg))
    todo = sorted(jobs)
    if not todo:
        return 0

    def work(job: Tuple[str, str]) -> str:
        text, ctx = job
        user = f"CONTEXT: {ctx}\nTEXT: {text}" if ctx and ctx != text else f"TEXT: {text}"
        return (cache.call("human_eval_gloss", model, prompt, user,
                           max_tokens=512, temperature=0.0) or "").strip()

    got = {j: g for j, g in zip(todo, pmap(work, todo, concurrency, "glossing stage 5")) if g}
    for it in items:
        psg = it.get("passage") or it.get("hypothesis") or ""
        if got.get((psg, "")):
            it["passage_en"] = got[(psg, "")]
        if got.get((it["question"], psg)):
            it["question_en"] = got[(it["question"], psg)]
        opts = it.get("options") or []
        if any(got.get((o, psg)) for o in opts):
            it["options_en"] = [got.get((o, psg), "") for o in opts]
    return len(todo)

def _gloss_model(args, llm: str) -> str:
    """Pick the glossing model, warning when it is the model under evaluation.

    A gloss written by the extractor's own model inherits its misreadings, so a span it
    invented can read as grounded to someone working from the gloss. Use a different
    served model when there is one; when there is not, the confound is at least recorded
    in the pack."""
    gm = args.gloss_model or llm
    if gm == llm:
        print(f"  ! stage-1 glosses written by the LLM under evaluation ({gm}); a "
              f"span it misread can read as grounded to an annotator working from the "
              f"gloss. Pass --gloss-model to use another served model.")
    return gm


def answer_stage5(cache, model: str, answer_prompt: str, items: List[Dict],
                  concurrency: int) -> int:
    """Fill teacher_choice (the LLM's answer) for stage-5 items: the answerer's own
    task, verbatim."""
    todo = [it for it in items if it.get("teacher_choice") is None]
    if not todo:
        return 0

    def work(it: Dict) -> Optional[int]:
        user = build_answer_input(it.get("passage") or it["hypothesis"],
                                  it["question"], it["options"])
        return parse_choice(cache.call("wmt_answer", model, answer_prompt, user), N_OPTIONS)

    for it, choice in zip(todo, pmap(work, todo, concurrency, "LLM answers")):
        it["teacher_choice"] = choice
    return len(todo)


def check_closed_class() -> None:
    """Warn if stage 1's copy of CLOSED_CLASS has drifted from the pipeline's.

    Stage 1 counts a left-out closed-class word as correctly left out WITHOUT asking a
    human, on the grounds that the pipeline's own screen already refuses it as an
    answer. That argument only holds while the two sets agree, and this is the only
    module that imports both."""
    from human_eval_unit_extraction import CLOSED_CLASS as MIRROR
    drift = CLOSED_CLASS ^ MIRROR
    if drift:
        print(f"  ! human_eval_unit_extraction.CLOSED_CLASS has drifted from "
              f"unit_pipeline.CLOSED_CLASS: {sorted(drift)}. Stage 1 decides those "
              f"words without asking; re-sync the copy before annotating.")


def pack_id_of(stages: Dict[str, List[Dict]]) -> str:
    return sha256_text(json.dumps(stages, ensure_ascii=False, sort_keys=True))[:12]


def write_pack(out_dir: Path, meta: Dict, stages: Dict[str, List[Dict]],
               traces: Optional[List[Dict]] = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "pack_id": pack_id_of(stages),
            "sizes": {k: len(v) for k, v in stages.items()}}
    path = out_dir / "pack.json"
    path.write_text(json.dumps({"meta": meta, "stages": stages}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    if traces is not None:
        (out_dir / "traces.jsonl").write_text(
            "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces), encoding="utf-8")
    summary = [f"pack {meta['pack_id']}  ({meta.get('mode')})", ""]
    summary += [f"  {k:<22} {len(v):>5} items" for k, v in stages.items()]
    (out_dir / "pack_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"\n-> {path}")
    return path


# ---------------------------------------------------------------------------
# offline pack (no LLM): stages 3 and 5 from the shipped artifacts
# ---------------------------------------------------------------------------

def offline_pack(args, rng: random.Random) -> Dict[str, List[Dict]]:
    bank_path = args.bank or next(iter(sorted(SHIPPED_BANK.glob("*/questions.jsonl"))), None)
    if not bank_path or not Path(bank_path).exists():
        raise SystemExit(f"No shipped bank found under {SHIPPED_BANK}; pass --bank.")
    bank = [json.loads(l) for l in Path(bank_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    bank = [q for q in bank if q.get("set") == args.dataset]
    if not bank:
        raise SystemExit(f"{bank_path} holds no {args.dataset} questions.")
    preds = AblationPredictionsLoader(args.pred_root, dataset=args.dataset).predictions(
        args.slt_model, "baseline")

    by_seg: Dict[str, List[Dict]] = defaultdict(list)
    for q in bank:
        by_seg[q["seg_id"]].append(q)
    segs = sorted(by_seg)
    rng.shuffle(segs)
    half = max(1, len(segs) // 2)
    pool_a, pool_b = set(segs[:half]), set(segs[half:])

    qa = [q for s in pool_a for q in by_seg[s]]
    sub = sorted(rng.sample(qa, min(args.n_options_eval, len(qa))),
                 key=lambda q: (q["seg_id"], q["qid"]))
    s3 = [{"item_id": f"O{i:04d}", "seg_id": q["seg_id"], "qid": q["qid"],
           "reference": q["reference"], "question": q["question"], "options": q["options"],
           "gold_index": q["gold_index"]} for i, q in enumerate(sub, 1)]

    qb = [q for s in pool_b for q in by_seg[s] if s in preds]
    pick = sorted(rng.sample(qb, min(args.n_answer_eval, len(qb))),
                  key=lambda q: (q["seg_id"], q["qid"]))
    s5 = [{"item_id": f"A{i:04d}", "seg_id": q["seg_id"], "qid": q["qid"],
           "hypothesis": preds[q["seg_id"]], "question": q["question"], "options": q["options"],
           "gold_index": q["gold_index"], "slt_model": args.slt_model, "condition": "baseline",
           "teacher_choice": None} for i, q in enumerate(pick, 1)]

    print(f"offline: bank={bank_path} ({len(bank)} questions), "
          f"predictions={args.slt_model}/baseline ({len(preds)} samples)")
    # Stages 1, 2, 2b and 4 all need the traced run: the shipped bank keeps only what
    # was admitted, so the spans, the repetition pass's candidate lists and the gates'
    # rejections are not recoverable from it.
    return {"unit_extraction": [], "question_generation": [], "repetition": [],
            "answer_options": s3, "gating": [], "answer_quality": s5}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Build the human-evaluation annotation pack.")
    p.add_argument("--dataset", choices=["phoenix", "csl", "opusparcus", "wmt"],
                   default="phoenix",
                   help="phoenix/csl: gold gloss translation vs an SLT system's output. "
                        "opusparcus: sent1 vs sent2 of a graded paraphrase pair. "
                        "wmt: MQM references (stage 1 only; no candidate side wired).")
    p.add_argument("--mqm-set", default="wmt21.en-de",
                   help="wmt only: which MQM (campaign, language-pair) release to draw "
                        "references from.")
    p.add_argument("--lang", default=None,
                   help=f"Target language. Default per dataset: {DEFAULT_LANG}. Phoenix is "
                        f"German only; opusparcus takes en/de/fi/fr/ru/sv.")
    p.add_argument("--limit", type=int, default=None,
                   help="opusparcus: sample this many pairs before the pools are drawn "
                        "(default: all of them).")
    p.add_argument("--slt-model", default="gfslt_vlp",
                   help="phoenix only: whose baseline output stage 5 judges.")
    p.add_argument("--name", default=None, help="Pack directory name (default: <dataset>_<stamp>).")
    p.add_argument("--size", choices=list(PRESETS), default="pilot",
                   help="Annotation load per annotator: pilot ~1 h, standard ~3-4 h.")
    p.add_argument("--pilot", dest="size", action="store_const", const="pilot",
                   help="Alias for --size pilot (the default).")
    p.add_argument("--n-refs-a", type=int, default=None, help="References for stages 1-3.")
    p.add_argument("--n-refs-b", type=int, default=None, help="References for stage 5 (disjoint).")
    p.add_argument("--n-refs-c", type=int, default=None,
                   help="References traced only to harvest stage-4 gate rejections "
                        "(disjoint from A and B; never shown whole to an annotator).")
    p.add_argument("--n-questions-eval", type=int, default=None)
    p.add_argument("--n-dedup-eval", type=int, default=None,
                   help="Stage 2b repetition decisions (one per unit).")
    p.add_argument("--n-options-eval", type=int, default=None)
    p.add_argument("--n-gating-eval", type=int, default=None)
    p.add_argument("--n-answer-eval", type=int, default=None)
    p.add_argument("--n-answer-ref", type=int, default=None,
                   help="Stage 5 items whose passage is the REFERENCE (default: half of "
                        "--n-answer-eval). A control on the judge: the model is right "
                        "there by construction, since the round-trip gate required it.")
    p.add_argument("--n-answer-hyp", type=int, default=None,
                   help="Stage 5 items whose passage is a real system translation "
                        "(default: the remainder of --n-answer-eval).")
    p.add_argument("--exclude-pack", type=Path, nargs="+", default=None,
                   help="Draw references DISJOINT from these packs' pools, so a second "
                        "pack continues the annotation instead of re-judging the same "
                        "references. Annotations are keyed per pack (the store refuses a "
                        "pack_id mismatch), and extraction_table.py pools packs of the "
                        "same dataset into one row.")
    p.add_argument("--stages", nargs="+", default=None,
                   choices=["unit_extraction", "question_generation", "repetition",
                            "answer_options", "gating", "answer_quality"],
                   help="Only populate these stages; the rest are emptied. Stage 1 is "
                        "otherwise one item per pool-A reference whether you want it or "
                        "not, so a pack built for a later stage would offer the same "
                        "references for stage 1 again and double-count them in the "
                        "pooled table.")
    p.add_argument("--force", action="store_true",
                   help="Rebuild even if the pack already has annotations (which the new "
                        "pack_id will orphan).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--backend-url", default=None)
    p.add_argument("--model", default=None, help="Served LLM name (default: auto-detect served vLLM).")
    p.add_argument("--reasoning-effort", "--effort", dest="effort",
                   choices=["low", "medium", "high", ""], default="low")
    p.add_argument("--pred-root", type=Path, default=PRED_ROOT)
    p.add_argument("--offline", action="store_true",
                   help="No LLM: build stages 3+5 only, from the shipped bank + predictions.")
    p.add_argument("--bank", type=Path, default=None, help="--offline: which questions.jsonl to use.")
    p.add_argument("--no-gloss", dest="gloss", action="store_false",
                   help="Skip the English glosses shown under stage 1's reference and spans.")
    p.add_argument("--gloss-model", default=None,
                   help="Model that writes the stage-1 glosses (default: the served "
                        "LLM). Prefer a DIFFERENT model from the one under evaluation.")
    p.add_argument("--fill-teacher", action="store_true",
                   help="Add the LLM's answers to an existing pack's stage 5.")
    p.add_argument("--fill-options", action="store_true",
                   help="Attach each stage-2 question's answer options to its item, from "
                        "the pack's traced run. Only useful with run_eval --show-options.")
    p.add_argument("--fill-gloss", action="store_true",
                   help="Add stage-1 English glosses to an existing pack, without rebuilding it.")
    p.add_argument("--pack", type=Path, default=None,
                   help="--fill-teacher / --fill-gloss: which pack.json.")
    args = p.parse_args()
    for k, v in PRESETS[args.size].items():          # explicit --n-* wins over the preset
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.dataset == "wmt" and not args.lang:
        args.lang = next(d.target for d in datasets_for() if d.key == args.mqm_set)
    args.lang = args.lang or DEFAULT_LANG[args.dataset]
    fixed = {"phoenix": "de", "csl": "zh"}
    if args.dataset in fixed and args.lang != fixed[args.dataset]:
        raise SystemExit(f"{args.dataset} references are {fixed[args.dataset]}; "
                         f"--lang {fixed[args.dataset]} only.")
    if args.dataset == "wmt" and (args.n_refs_b or args.n_refs_c):
        raise SystemExit("wmt has no candidate side wired: pass --n-refs-b 0 --n-refs-c 0.")
    if args.lang not in NOT_STATED:
        raise SystemExit(f"No 'not stated' sentinel registered for {args.lang!r} "
                         f"(known: {sorted(NOT_STATED)}). Add one in src/prompts/registry.py.")
    # Stage 1's gloss is a reading aid for an annotator who does not read the reference
    # language. In English there is nothing to aid, and a gloss of English into English
    # only adds a paraphrase the annotator might read instead of the reference.
    if args.gloss and args.lang == "en":
        args.gloss = False
        print("  (--lang en: stage-1 glosses skipped, the reference is already English)")

    rng = random.Random(args.seed)
    stamp = time.strftime("%Y%m%d_%H%M")
    prompts = load_prompt_set(args.lang)
    aux = load_aux_prompts()
    # Every prompt the shipped scheme uses, so the pack is built from the configuration
    # the metric runs. Adding a pass to the pipeline means adding it here too.
    _u = unit_prompt_texts(prompts)
    UNIT_TEXTS = {"extract": _u["extract_units"], "gen_qa": _u["gen_qa_from_unit"],
                  "distractors": _u["gen_distractors"],
                  "verbs": _u["extract_verbs"],
                  "participants": _u["extract_participants"],
                  "dedup": _u["dedup_unit"]}

    # --- post-hoc fills into an existing pack --------------------------------
    if args.fill_teacher or args.fill_gloss or args.fill_options:
        pack_path = Path(args.pack) if args.pack else None
        if pack_path and pack_path.is_dir():
            pack_path = pack_path / "pack.json"
        if not pack_path:
            cands = sorted(PACKS_DIR.glob("*/pack.json"), key=lambda q: q.stat().st_mtime, reverse=True)
            if not cands:
                raise SystemExit(f"No pack under {PACKS_DIR}; pass --pack.")
            pack_path = cands[0]
        pack = json.loads(pack_path.read_text(encoding="utf-8"))
        model, url = _resolve_teacher(args)
        cache = LLMCache(pack_path.parent / "cache.jsonl", url, backend="vllm")
        done = []
        if args.fill_options:
            n = fill_stage2_options(pack_path,
                                    pack["stages"].get("question_generation", []))
            pack["meta"]["stage2_options"] = {"n": n, "stamp": stamp}
            done.append(f"{n} stage-2 option sets")
        if args.fill_teacher:
            n = answer_stage5(cache, model, prompts.answerer,
                              pack["stages"].get("answer_quality", []), args.concurrency)
            pack["meta"]["teacher_answers"] = {"model": model, "n": n, "stamp": stamp}
            done.append(f"{n} LLM answers")
        if args.fill_gloss:
            gm = _gloss_model(args, model)
            n = gloss_stage1(cache, gm, pack["stages"].get("unit_extraction", []),
                             args.concurrency)
            n += gloss_stage2(cache, gm, pack["stages"].get("question_generation", []),
                              args.concurrency)
            n += gloss_stage3(cache, gm, pack["stages"].get("answer_options", []),
                              args.concurrency)
            n += gloss_stage5(cache, gm, pack["stages"].get("answer_quality", []),
                              args.concurrency)
            nm = gloss_marked(cache, gm, pack["stages"].get("unit_extraction", []),
                              args.concurrency)
            pack["meta"]["glosses"] = {"model": gm, "n_strings": n, "n_marked": nm,
                                       "stage": "unit_extraction+question_generation",
                                       "stamp": stamp}
            done.append(f"{n} stage-1 glosses ({gm})")
        cache.close()
        # pack_id hashes the ITEMS, and both fills mutate them: keep the original so
        # annotations recorded before the fill still validate against this pack.
        keep = pack["meta"].get("pack_id")
        pack_path.write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Filled {' and '.join(done)} into {pack_path} (pack_id {keep} unchanged).")
        return

    out_dir = PACKS_DIR / (args.name or f"{args.dataset}_{args.lang}_{stamp}")
    # Rebuilding a pack that has already been annotated changes pack_id (it hashes the
    # items), and the annotation store then refuses the existing responses. Adding a
    # stage to a pack someone is mid-way through is exactly how that happens, so refuse
    # rather than silently orphan the work.
    prior_ann = sorted((ANNOTATIONS_DIR / out_dir.name).glob("*__*.json"))
    if prior_ann and not args.force:
        raise SystemExit(
            f"{out_dir.name} already has annotations ({', '.join(p.name for p in prior_ann)}).\n"
            f"Rebuilding changes pack_id and orphans them. Use a different --name, or "
            f"--force if you accept that.")

    # --- offline pack --------------------------------------------------------
    if args.offline:
        if args.dataset != "phoenix":
            raise SystemExit("--offline reads the shipped Phoenix bank and SLT predictions; "
                             "for other corpora run the traced build (drop --offline).")
        stages = offline_pack(args, rng)
        write_pack(out_dir, {"mode": "offline", "dataset": args.dataset, "lang": args.lang,
                             "slt_model": args.slt_model, "seed": args.seed, "created": stamp,
                             "note": "stages 1/2/2b/4 need a traced re-run (drop --offline)"},
                   stages)
        return

    # --- traced re-run -------------------------------------------------------
    model, url = _resolve_teacher(args)
    refs, preds, corpus = load_corpus(args)
    print(f"{args.dataset}/{args.lang}: {len(refs)} references, "
          f"{len(preds)} with a candidate ({corpus['condition']})")

    used: set = set()
    for q in (args.exclude_pack or []):
        q = Path(q)
        q = q / "pack.json" if q.is_dir() else q
        prior = json.loads(q.read_text(encoding="utf-8")).get("meta", {})
        for pool in (prior.get("pools") or {}).values():
            used |= set(pool)
    if used:
        print(f"excluding {len(used)} references already drawn by "
              f"{len(args.exclude_pack)} earlier pack(s)")
    pool_a = stratified_refs(refs, args.n_refs_a, rng, exclude=used)
    pool_b = stratified_refs(refs, args.n_refs_b, rng, exclude=used | set(pool_a))
    pool_c = stratified_refs(refs, args.n_refs_c, rng,
                             exclude=used | set(pool_a) | set(pool_b))
    print(f"LLM {model} @ {url}\n"
          f"pool A (stages 1-3): {len(pool_a)} refs   pool B (stage 5): {len(pool_b)} refs   "
          f"pool C (stage 4 only): {len(pool_c)} refs   "
          f"(disjoint, length-stratified, seed {args.seed})")

    out_dir.mkdir(parents=True, exist_ok=True)
    cache = LLMCache(out_dir / "cache.jsonl", url, backend="vllm")
    segs = [{"seg_id": s, "reference": refs[s]} for s in pool_a + pool_b + pool_c]
    t0 = time.time()
    traces = pmap(lambda s: trace_segment(cache, model, s, prompts, aux, UNIT_TEXTS,
                                          cap=N_QUESTIONS),
                  segs, args.concurrency, "trace gen+QC")
    traces = [t for t in traces if t]
    ta = [t for t in traces if t["seg_id"] in set(pool_a)]
    tb = [t for t in traces if t["seg_id"] in set(pool_b)]
    tc = [t for t in traces if t["seg_id"] in set(pool_c)]
    n_adm = sum(len(t["admitted"]) for t in traces)
    n_rej = sum(len(t["rejected"]) for t in traces)
    n_dedup = sum(1 for t in traces for d in t.get("dedup", []) if d["decided"])
    print(f"  traced {len(traces)} references in {time.time() - t0:.0f}s: "
          f"{sum(len(t['units']) for t in traces)} units, "
          f"{n_dedup} units with a repetition decision, "
          f"{n_adm} admitted / {n_rej} gate-rejected questions")
    by_gate = Counter(r["gate"] for t in ta + tc for r in t["rejected"])
    print("  stage-4 pool (A+C) by gate: "
          + ", ".join(f"{g} {by_gate.get(g, 0)}" for g in GATES))

    stages = build_stage_items(ta, tb, tc, preds, args, rng, corpus)
    if args.stages:
        stages = {k: (v if k in args.stages else []) for k, v in stages.items()}
        print(f"  populated stages: {', '.join(k for k, v in stages.items() if v)}")
    check_closed_class()
    gloss_meta = None
    if args.gloss:
        gm = _gloss_model(args, model)
        n = gloss_stage1(cache, gm, stages["unit_extraction"], args.concurrency)
        n += gloss_stage2(cache, gm, stages["question_generation"], args.concurrency)
        n += gloss_stage3(cache, gm, stages["answer_options"], args.concurrency)
        n += gloss_stage5(cache, gm, stages["answer_quality"], args.concurrency)
        nm = gloss_marked(cache, gm, stages["unit_extraction"], args.concurrency)
        gloss_meta = {"model": gm, "stage": "unit_extraction+question_generation",
                      "stamp": stamp, "n_strings": n, "n_marked": nm}
    answer_stage5(cache, model, prompts.answerer, stages["answer_quality"], args.concurrency)
    cache.close()

    write_pack(out_dir, {
        "mode": "traced", "dataset": args.dataset, "lang": args.lang,
        "slt_model": corpus["system"], "condition": corpus["condition"],
        "teacher": model, "effort": args.effort, "seed": args.seed, "created": stamp,
        "glosses": gloss_meta,
        "config": {"n_options": N_OPTIONS, "n_questions": N_QUESTIONS,
                   "qpf_temps": list(QPF_TEMPS), "answer_scope": "none",
                   "verb_pass": bool(UNIT_TEXTS["verbs"]),
                   "participant_pass": bool(UNIT_TEXTS["participants"]),
                   "dedup_unit": bool(UNIT_TEXTS["dedup"]),
                   "gates": list(GATES), "gen_mode": "units"},
        "pools": {"a": pool_a, "b": pool_b, "c": pool_c},
        "yield": {"units": sum(len(t["units"]) for t in traces), "admitted": n_adm,
                  "rejected": n_rej},
    }, stages, traces)


def _resolve_teacher(args) -> Tuple[str, str]:
    url = (args.backend_url or VLLM_BASE_URL).rstrip("/")
    B.VLLM_REASONING_EFFORT = args.effort
    model = args.model or detect_served_model(url)
    if not model:
        raise SystemExit(f"No served model at {url}. Start vLLM (src/server/serve_qwen.sh), "
                         f"pass --model, or use --offline.")
    return model, url


if __name__ == "__main__":
    main()
