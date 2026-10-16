#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# traced_pipeline.py: the shipped content-unit pipeline, instrumented.
#
# Every stage here is the one `unit_pipeline` runs in production; this module only
# calls them one at a time and records what each kept and dropped, so the pipeline
# can be read at any point rather than only at the end. Nothing is reimplemented, so
# the human evaluation judges the pipeline that actually builds the banks.
#
#   A   extract_units / generate_qa   spans (phrase ∪ verb ∪ participant pass) -> questions
#   A2  dedup_repeats                 per unit, keep the probes that differ
#   A1  screen                        metalinguistic, closed-class, polar, answer-in-question
#   S   subsample                     diversity-greedy, only when a cap is asked for
#   B   generate_distractors + gates  round-trip, world-knowledge probe, ambiguity
#
# A2 runs BEFORE the screen, as in the shipped path, and its per-unit decision is
# recorded candidate by candidate: it is the one stage whose errors leave no trace
# anywhere else. A dropped candidate that probed content nothing else probes makes
# that content silently untested: the unit still looks probed, since the stage's
# contract only guarantees one survivor per unit, not one per aspect.
# -----------------------------------------------------------------------------

import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_samples import _ambiguity_indices  # noqa: E402

import unit_pipeline as U  # noqa: E402  # type: ignore[import-not-found]
from teacher_primitives import (  # noqa: E402  # type: ignore[import-not-found]
    build_answer_input, parse_choice, sha256_text, shuffle_content, stable_seed,
)

N_OPTIONS = 6


def assemble_and_gate(cache, model: str, seg_id: str, reference: str, qa: Dict,
                      distractors: List[str], answer_prompt: str, not_stated: str,
                      ambiguity_prompt: str) -> Dict:
    """unit_pipeline's gate sequence, recording WHICH gate fired instead of silently
    dropping (the one thing the shipped path has no reason to keep).

    An ADMITTED item records every gate's verdict too, not just the fact that none
    fired. The world-knowledge probe's choice is what stage 3's closed-book pass is
    compared against: an admitted item is by construction one the LLM could NOT
    answer with the passage withheld, so a human who can is a residual false admission
    of that gate, and the comparison needs the probe's own answer on the same item."""
    correct = qa["correct_answer"]
    seed = stable_seed(seg_id, qa["question"], correct)
    shuffled5, gold_index, _ = shuffle_content(correct, distractors, seed)
    options6 = shuffled5 + [not_stated]
    rec = {**qa, "seg_id": seg_id, "reference": reference,
           "options": options6, "gold_index": gold_index,
           "qid": sha256_text("␟".join([seg_id, qa["question"], correct]))[:16]}

    rt = parse_choice(cache.call("unit_qc_roundtrip", model, answer_prompt,
                                 build_answer_input(reference, qa["question"], options6)),
                      N_OPTIONS)
    if rt != gold_index:
        return {**rec, "gate": "roundtrip", "gate_detail": {"teacher_choice": rt}}
    probe = parse_choice(cache.call("unit_qc_probe", model, answer_prompt,
                                    build_answer_input("", qa["question"], options6)), N_OPTIONS)
    if probe == gold_index:
        return {**rec, "gate": "world_knowledge", "gate_detail": {"probe_choice": probe}}
    idxs = _ambiguity_indices(cache, model, reference, qa["question"], shuffled5, ambiguity_prompt)
    if idxs is not None and len(idxs) > 1:
        return {**rec, "gate": "ambiguity", "gate_detail": {"accepted_options": idxs}}
    return {**rec, "gate": None,
            "gate_detail": {"teacher_choice": rt, "probe_choice": probe,
                            "accepted_options": idxs}}


def _key(q: Dict) -> Tuple[str, str]:
    """Identifies a candidate within a reference. generate_qa already deduplicates on
    normalised (question, answer), so the raw pair is unique here."""
    return q["question"], q["correct_answer"]


def trace_dedup(cache, model: str, reference: str, qas: List[Dict],
                prompt: str) -> Tuple[List[Dict], List[Dict]]:
    """A2, with its per-unit decision recorded candidate by candidate.

    Calls the shipped dedup_repeats and then reconstructs what it was shown: the
    grouping is by unit in generation order, exactly as the pipeline builds it, so the
    candidate index recorded here is the index the LLM saw in its `candidates`
    list. Nothing about the decision is recomputed, only which candidate survived it."""
    kept = U.dedup_repeats(cache, model, reference, qas, prompt)
    kept_keys = {_key(q) for q in kept}
    groups: Dict[str, List[Dict]] = {}
    for q in qas:
        groups.setdefault(q["unit"], []).append(q)
    decisions = [{
        "unit": unit,
        "unit_position": group[0]["unit_position"],
        # A lone candidate short-circuits inside dedup_repeats without an LLM call, so
        # there is no decision to audit. Recorded anyway, flagged, so a count of
        # auditable units is honest about how many units were actually judged.
        "decided": len(group) > 1,
        "candidates": [{"i": i, "question": q["question"], "answer": q["correct_answer"],
                        "kept": _key(q) in kept_keys} for i, q in enumerate(group)],
    } for unit, group in groups.items()]
    return kept, decisions


def trace_split(cache, model: str, seg: Dict, prompts, aux: Dict, texts: Dict[str, str],
                cap: int = 0) -> Dict:
    """Run one reference through every stage of the shipped pipeline, recording each.

    cap <= 0 means UNCAPPED, the shipped default: scores aggregate over items globally,
    so a reference contributes in proportion to the content it carries and a cap only
    bounds cost. A cap subsamples with generate_bank_units' default answer_scope
    ('none'), as the pipeline does."""
    reference = seg["reference"]

    units = U.extract_units(cache, model, reference, texts["extract"],
                            texts["verbs"], texts["participants"])
    generated = U.generate_qa(cache, model, reference, units, texts["gen_qa"])

    qas, dedup = trace_dedup(cache, model, reference, generated, texts["dedup"])
    kept_keys = {_key(q) for q in qas}
    dedup_dropped = [q for q in generated if _key(q) not in kept_keys]

    a1_kept, a1_dropped = [], []
    for qa in qas:
        reason = U.screen(qa)
        (a1_dropped if reason else a1_kept).append({**qa, "flags": [reason] if reason else []})

    kept = (U.subsample([dict(q) for q in a1_kept], cap, answer_scope="none")
            if cap > 0 else [dict(q) for q in a1_kept])
    sub_keys = {_key(q) for q in kept}
    sub_dropped = [{**q, "reason": "not_selected"} for q in a1_kept
                   if _key(q) not in sub_keys]

    admitted, rejected, no_distractors = [], [], []
    for qa in kept:
        ds = U.generate_distractors(cache, model, reference, qa, texts["distractors"])
        if not ds:
            no_distractors.append(qa)
            continue
        rec = assemble_and_gate(cache, model, seg["seg_id"], reference, qa, ds,
                                prompts.answerer, prompts.not_stated, aux["ambiguity"])
        (admitted if rec["gate"] is None else rejected).append(rec)

    return {"seg_id": seg["seg_id"], "reference": reference, "units": units,
            "stage_a": generated, "dedup": dedup, "dedup_dropped": dedup_dropped,
            "a1_dropped": a1_dropped, "a1_kept": a1_kept,
            "subsampled": kept, "sub_dropped": sub_dropped,
            "no_distractors": no_distractors, "admitted": admitted, "rejected": rejected}
