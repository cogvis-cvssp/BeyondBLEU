from __future__ import annotations

# -----------------------------------------------------------------------------
# scored_pairs.py: QA + BLEU scoring of human-scored (reference, candidate) pairs.
#
# For each ScoredPair: generate + QC-gate questions from the reference, answer them
# shown ONLY the candidate, and score QA = fraction answered correctly + BLEU-4 of
# candidate vs reference. Emits one row per pair carrying the human score alongside
# both metrics: the input to the correlation and quality-bin analyses (OPUS-Parcus,
# PAWS-X).
# -----------------------------------------------------------------------------

from typing import Dict, List

from metrics import sentence_bleu  # type: ignore[import-not-found]
from qa_generation import build_question_bank  # type: ignore[import-not-found]
from registry import unit_prompt_texts  # type: ignore[import-not-found]
from answer_generation import answer_bank  # type: ignore[import-not-found]

# Reuse the invariance config shape for the generation knobs.
from invariance import InvarianceConfig  # type: ignore[import-not-found]


def run_scored_pairs(tag: str, pairs, cache, gen_model: str, answer_model: str,
                     prompts, aux: Dict[str, str], cfg: InvarianceConfig,
                     bleu_fn=None):
    """Score a list of ScoredPair. Returns (rows, bank):
      rows  per-pair {pid, score, bleu4, bleu01, qa, n_questions, reference, candidate}.
      bank  the QC-admitted question records.
    bleu_fn: optional (hyp, ref) -> BLEU-4 [0,100]; defaults to metrics.sentence_bleu
    (pass a language-appropriate tokenizer, e.g. for CJK)."""
    bleu = bleu_fn or sentence_bleu
    segments = [{"seg_id": p.pid, "reference": p.reference, "set": tag,
                 "pair": p.lang, "line": i, "source": ""} for i, p in enumerate(pairs)]
    seg_by_id = {p.pid: {"cand": p.candidate} for p in pairs}
    score_by_id = {p.pid: p.score for p in pairs}

    print(f"\n[{tag}] gen+QC over {len(segments)} references ...", flush=True)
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
          f"{len(q_by_seg)}/{len(pairs)} pairs", flush=True)

    print(f"[{tag}] answering from the candidate ...", flush=True)
    answers = answer_bank(cache, answer_model, prompts.answerer, cfg.n_options,
                          bank, seg_by_id, ["cand"], cfg.concurrency, desc=f"{tag} answer")

    rows = []
    for p in pairs:
        qs = q_by_seg.get(p.pid, [])
        b = bleu(p.candidate, p.reference)
        qa = None
        if qs:
            nc = sum(1 for q in qs if answers.get((q["qid"], "cand")) == q["gold_index"])
            qa = round(nc / len(qs), 4)
        rows.append({"pid": p.pid, "score": score_by_id[p.pid],
                     "bleu4": round(b, 4), "bleu01": round(b / 100, 6), "qa": qa,
                     "n_questions": len(qs), "reference": p.reference, "candidate": p.candidate})
    return rows, bank
