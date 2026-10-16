from __future__ import annotations

# -----------------------------------------------------------------------------
# qa_generation.py: build a QC-gated question bank from a list of segments.
#
# Runs the content-unit pipeline (unit_pipeline.generate_bank_units) over every
# segment in parallel and pools the records that pass every gate.
# -----------------------------------------------------------------------------

from typing import Dict, List, Tuple

from progress_logging import pmap  # type: ignore[import-not-found]
from unit_pipeline import generate_bank_units  # type: ignore[import-not-found]


def build_question_bank(cache, model: str, segments: List[Dict],
                        n_questions: int, concurrency: int, desc: str,
                        answer_prompt: str,
                        n_options: int,
                        not_stated: str,
                        world_knowledge_probe: bool,
                        ambiguity_gate: bool,
                        ambiguity_prompt: str,
                        unit_prompts: Dict[str, str],
                        answer_scope: str = "none") -> Tuple[List[Dict], int]:
    """Generate and QC-gate questions for each segment.

    Returns (records that passed every gate, number of questions generated before any
    filtering).
    `unit_prompts` comes from registry.unit_prompt_texts(prompts); `n_questions` <= 0
    leaves the bank uncapped, which is the default. See unit_pipeline for the stages.
    """
    if not unit_prompts:
        raise ValueError("build_question_bank requires unit_prompts="
                         "registry.unit_prompt_texts(prompts).")

    def gen_one(seg: Dict) -> Dict:
        try:
            adm, n_gen = generate_bank_units(
                cache, model, seg, n_questions, unit_prompts, answer_prompt, n_options,
                not_stated, world_knowledge_probe, ambiguity_gate, ambiguity_prompt,
                answer_scope=answer_scope)
        except Exception as e:  # noqa: BLE001  (one bad segment must not kill the run)
            print(f"    {desc}: generation failed for {seg.get('seg_id')}: {e}", flush=True)
            return {"gen": 0, "adm": []}
        return {"gen": n_gen, "adm": adm}

    per_seg = pmap(gen_one, segments, concurrency, desc,
                   extra=lambda res: f"admitted {sum(len(r['adm']) for r in res if r)} q")
    bank = [rec for r in per_seg if r for rec in r["adm"]]
    return bank, sum(r["gen"] for r in per_seg if r)
