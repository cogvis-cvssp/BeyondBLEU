from __future__ import annotations

# -----------------------------------------------------------------------------
# invariance.py: paraphrase-invariance pipeline component.
#
# Given groups of equivalent renderings (a RenderingGroup list), this runs the full
# QA + BLEU invariance measurement for ONE dataset:
#   1. pick a per-group reference rendering (medoid by default);
#   2. generate + QC-gate questions from that reference (qa_generation.build_question_bank);
#   3. answer the questions shown each of the OTHER in-group renderings (within);
#   4. answer them shown out-of-group renderings (cross = discrimination floor);
#   5. score BLEU-4 for every rendering pair and emit per-pair rows.
# The rows are aggregated by metrics.invariance_analysis into within/cross spread,
# gap, SNR/NSR and discriminability. This is the reusable core shared by the
# paraphrase-invariance experiment across datasets.
# -----------------------------------------------------------------------------

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from teacher_primitives import build_answer_input, parse_choice  # type: ignore[import-not-found]
from progress_logging import pmap  # type: ignore[import-not-found]
from metrics import invariance_analysis, pick_reference, sentence_bleu  # type: ignore[import-not-found]
from qa_generation import build_question_bank  # type: ignore[import-not-found]
from registry import unit_prompt_texts  # type: ignore[import-not-found]
from answer_generation import answer_bank  # type: ignore[import-not-found]


@dataclass
class InvarianceConfig:
    """Question-generation + measurement settings shared across datasets."""

    n_questions: int = 0               # 0 = uncapped; a cap only bounds cost, not correctness
    neg_per_group: int = 2             # cross-group renderings per group (the floor)
    ref_select: str = "medoid"         # per-group reference rendering selection
    seed: int = 42
    concurrency: int = 48
    n_options: int = 6
    world_knowledge_probe: bool = True
    ambiguity_gate: bool = True


def run_invariance(tag: str, groups, cache, gen_model: str, answer_model: str,
                   prompts, aux: Dict[str, str], cfg: InvarianceConfig
                   ) -> Tuple[Dict, List[Dict], List[Dict]]:
    """Run the invariance measurement for one dataset.

    Returns (res, pairs, bank):
      res    metrics.invariance_analysis output + n_groups / n_questions_admitted.
      pairs  per-rendering-pair rows {group_id, kind, bleu4, bleu01, qa}.
      bank   the QC-admitted question records (for optional persistence/inspection).
    """
    ref_rng = random.Random(cfg.seed)
    segments, seg_by_id, ref_idx = [], {}, {}
    kmax = max(len(g.variants) for g in groups)
    for g in groups:
        rj = pick_reference(g.variants, cfg.ref_select, ref_rng)
        ref_idx[g.gid] = rj
        seg_by_id[g.gid] = {f"var{i}": g.variants[i] for i in range(len(g.variants))}
        segments.append({"seg_id": g.gid, "reference": g.variants[rj], "set": tag,
                         "pair": g.pair, "line": 0, "source": ""})
    candidates = [f"var{i}" for i in range(kmax)]

    # 1-2. generate + QC-gate questions from each group's reference rendering
    print(f"\n[{tag}] gen+QC over {len(segments)} groups ...", flush=True)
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
    print(f"[{tag}] admitted {len(bank)}/{n_gen} questions over {len(q_by_seg)} groups", flush=True)

    # 3. answer questions shown each in-group rendering (within)
    print(f"[{tag}] answering within-group renderings ...", flush=True)
    within_ans = answer_bank(cache, answer_model, prompts.answerer, cfg.n_options,
                             bank, seg_by_id, candidates, cfg.concurrency, desc=f"{tag} within")

    # 4. answer questions shown out-of-group renderings (cross = floor)
    rng = random.Random(cfg.seed)
    allv = [(g.gid, v) for g in groups for v in g.variants]
    negtext: Dict[Tuple[str, str], str] = {}
    cross_tasks = []
    for gid, qs in q_by_seg.items():
        negs, tries = [], 0
        while len(negs) < cfg.neg_per_group and tries < 30:
            tries += 1
            nid, ntext = rng.choice(allv)
            if nid != gid:
                negs.append(ntext)
        for k, ntext in enumerate(negs):
            negtext[(gid, f"neg{k}")] = ntext
            for q in qs:
                cross_tasks.append((q, ntext, f"neg{k}"))

    def _cross(task):
        q, ntext, negkey = task
        user = build_answer_input(ntext, q["question"], q["options"])
        try:
            chosen = parse_choice(cache.call("wmt_answer", answer_model, prompts.answerer, user),
                                  cfg.n_options)
        except Exception:  # noqa: BLE001
            chosen = None
        return (q["seg_id"], negkey, chosen == q["gold_index"])

    cross_res = pmap(_cross, cross_tasks, cfg.concurrency, f"{tag} cross")
    cross_acc: Dict[Tuple[str, str], List[bool]] = {}
    for t in cross_res:
        if t is not None:
            cross_acc.setdefault((t[0], t[1]), []).append(t[2])

    # 5. assemble per-pair rows (within + cross) with BLEU-4 and QA
    pairs: List[Dict] = []
    id2g = {g.gid: g for g in groups}
    for g in groups:
        rj = ref_idx[g.gid]
        qs = q_by_seg.get(g.gid, [])
        for i in range(len(g.variants)):
            if i == rj:
                continue
            b = sentence_bleu(g.variants[i], g.variants[rj])
            qa = None
            if qs:
                nc = sum(1 for q in qs if within_ans.get((q["qid"], f"var{i}")) == q["gold_index"])
                qa = nc / len(qs)
            pairs.append({"group_id": g.gid, "kind": "within",
                          "bleu4": round(b, 4), "bleu01": round(b / 100, 6), "qa": qa})
    for (gid, negkey), ntext in negtext.items():
        rj = ref_idx[gid]
        b = sentence_bleu(ntext, id2g[gid].variants[rj])
        oks = cross_acc.get((gid, negkey))
        pairs.append({"group_id": gid, "kind": "cross",
                      "bleu4": round(b, 4), "bleu01": round(b / 100, 6),
                      "qa": round(sum(oks) / len(oks), 6) if oks else None})

    res, _ = invariance_analysis(pairs)
    res["n_groups"] = len(groups)
    res["n_questions_admitted"] = len(bank)
    res["q_per_group"] = [len(q_by_seg.get(g.gid, [])) for g in groups]
    return res, pairs, bank
