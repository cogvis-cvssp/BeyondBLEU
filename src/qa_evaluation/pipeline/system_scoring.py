from __future__ import annotations

# -----------------------------------------------------------------------------
# system_scoring.py: QA + BLEU scoring of MANY system hypotheses per reference.
#
# The (reference, one candidate) case is scored by scored_pairs.py. This is the
# multi-system case a WMT test set presents: one reference, N system outputs, all
# scored on the SAME question bank so BLEU and QA see identical instances.
#
# Generate + QC-gate questions from the reference ONCE per segment, then answer that
# bank against every system's hypothesis. Generation is the expensive call (8k-token
# budget vs 1k for answering), so amortising it over N systems is what makes a
# 40-test-set history affordable at all.
# -----------------------------------------------------------------------------

from typing import Callable, Dict, List, Optional, Sequence, Tuple

from answer_generation import answer_bank  # type: ignore[import-not-found]
from invariance import InvarianceConfig  # type: ignore[import-not-found]
from metrics import sentence_bleu  # type: ignore[import-not-found]
from qa_generation import build_question_bank  # type: ignore[import-not-found]
from registry import unit_prompt_texts  # type: ignore[import-not-found]


def run_system_scoring(tag: str, reference: Dict[int, str],
                       systems: Dict[str, Dict[int, str]], cache, gen_model: str,
                       answer_model: str, prompts, aux: Dict[str, str],
                       cfg: InvarianceConfig,
                       bleu_fn: Optional[Callable[[str, str], float]] = None,
                       segments_order: Optional[Sequence[int]] = None,
                       ) -> Tuple[List[Dict], List[Dict], int]:
    """Score every (system, segment) with both metrics on one shared question bank.

    reference   seg_id -> reference text (questions are generated from this)
    systems     system -> {seg_id: hypothesis}
    bleu_fn     (hyp, ref) -> BLEU-4 in [0,100]; pass a language-appropriate tokenizer
                for CJK targets (metrics.sentence_bleu_for_lang).

    Returns (rows, bank, n_generated):
      rows  one per (system, segment) that has questions AND a hypothesis:
            {system, seg_id, bleu4, qa, n_questions, n_correct, n_not_stated}
      bank  the QC-admitted question records
    """
    bleu = bleu_fn or sentence_bleu
    seg_ids = list(segments_order) if segments_order is not None else sorted(reference)
    seg_ids = [s for s in seg_ids if reference.get(s, "").strip()]

    segments = [{"seg_id": str(s), "reference": reference[s], "set": tag,
                 "pair": tag, "line": i, "source": ""}
                for i, s in enumerate(seg_ids)]
    names = sorted(systems)
    seg_by_id = {str(s): {n: systems[n][s] for n in names
                          if s in systems[n] and systems[n][s].strip()}
                 for s in seg_ids}

    print(f"\n[{tag}] gen+QC over {len(segments)} references "
          f"(amortised across {len(names)} systems) ...", flush=True)
    bank, n_gen = build_question_bank(
        cache,
        gen_model,
        segments,
        cfg.n_questions,
        cfg.concurrency,
        desc=f"{tag} gen+QC",
        answer_prompt=prompts.answerer,
        n_options=cfg.n_options,
        not_stated=prompts.not_stated,
        world_knowledge_probe=cfg.world_knowledge_probe,
        ambiguity_gate=cfg.ambiguity_gate,
        ambiguity_prompt=aux["ambiguity"],
        unit_prompts=unit_prompt_texts(prompts))

    q_by_seg: Dict[str, List[Dict]] = {}
    for q in bank:
        q_by_seg.setdefault(q["seg_id"], []).append(q)
    print(f"[{tag}] admitted {len(bank)}/{n_gen} questions over "
          f"{len(q_by_seg)}/{len(segments)} segments", flush=True)
    if not bank:
        return [], [], n_gen

    print(f"[{tag}] answering {len(bank)} questions x <= {len(names)} systems ...",
          flush=True)
    answers = answer_bank(cache, answer_model, prompts.answerer, cfg.n_options,
                          bank, seg_by_id, names, cfg.concurrency,
                          desc=f"{tag} answer")

    rows: List[Dict] = []
    for s in seg_ids:
        qs = q_by_seg.get(str(s), [])
        if not qs:
            continue
        ref = reference[s]
        for name in names:
            hyp = systems[name].get(s, "")
            if not hyp.strip():
                continue
            n_correct = sum(1 for q in qs
                            if answers.get((q["qid"], name)) == q["gold_index"])
            n_ns = sum(1 for q in qs if answers.get((q["qid"], name)) == 5)
            rows.append({"system": name, "seg_id": s,
                         "bleu4": round(bleu(hyp, ref), 4),
                         "qa": round(n_correct / len(qs), 4),
                         "n_questions": len(qs), "n_correct": n_correct,
                         "n_not_stated": n_ns})
    return rows, bank, n_gen
