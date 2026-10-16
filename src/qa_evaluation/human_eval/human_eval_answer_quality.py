from __future__ import annotations

# -----------------------------------------------------------------------------
# human_eval_answer_quality.py: STAGE 5. Does the LLM read a translation the
# way a person does?
#
# The annotator answers exactly the task the answerer is given (a passage, the
# question, six options) and nothing else: the gold index and the LLM's own choice
# are withheld. Two conditions, over disjoint halves of the reference pool:
#
#   reference   the passage is the reference the questions were generated from. A
#               CONTROL on the judge rather than a test of the model: every admitted
#               item passed the round-trip gate, which required the answerer to pick the
#               key from the reference, so the model is correct here by construction.
#               What varies is whether a person recovers the same answer from text that
#               demonstrably contains it, which is the ceiling for the other condition.
#   hypothesis  the passage is a real system translation of a reference the annotator has
#               never seen. This is the task the metric actually performs.
#
# The halves use different references because a judge who has just read a reference
# answers its translation from memory rather than from the translation.
#
# Human-LLM agreement on the hypothesis condition is what licenses reading the
# metric's per-system score as a content score.
# -----------------------------------------------------------------------------

from collections import Counter
from typing import Dict, List, Optional, Tuple

from common import BACK, QUIT, SKIP, UI, cohen_kappa, dim, prop

# Running agreement is OFF by default, and not for tidiness: this stage withholds the
# model's choice, and a live agreement counter leaks it one item at a time: 4/4 becoming
# 4/5 says the model disagreed with you on the item you just answered. Knowing that pulls
# later judgements toward the model, so the flag stamps every response it touches and the
# complete summary is printed once the stage is finished, when there is nothing left to bias.
SHOW_AGREEMENT = False

STAGE = "answer_quality"
TITLE = "Stage 5: answer quality (system output)"


def progress(items: List[Dict], responses: Dict[str, Dict]) -> str:
    """Header line: how far through, split by condition and, only if explicitly asked
    for, the running agreement with the model."""
    by_id = {it["item_id"]: it for it in items}
    done, agree, seen = Counter(), Counter(), Counter()
    for iid, r in responses.items():
        it = by_id.get(iid)
        if not it or r.get("choice") is None:
            continue
        kind = it.get("passage_kind", "hypothesis")
        done[kind] += 1
        if it.get("teacher_choice") is not None:
            seen[kind] += 1
            agree[kind] += int(r["choice"] == it["teacher_choice"])
    out = (f"{sum(done.values())}/{len(items)} answered"
           + (f"  ({done['reference']} ref, {done['hypothesis']} sys)" if done else ""))
    if SHOW_AGREEMENT and sum(seen.values()):
        # Split by condition, because pooling them is misleading in this stage: on a
        # reference passage the model is correct by construction (the round-trip gate
        # required it), so a pooled figure is dominated by the control half and moves
        # for reasons that have nothing to do with reading a translation.
        parts = [f"{tag} {100 * agree[k] / seen[k]:.0f}% ({agree[k]}/{seen[k]})"
                 for k, tag in (("reference", "ref"), ("hypothesis", "sys")) if seen[k]]
        out += "  ·  align " + " · ".join(parts)
    return out


def annotate(item: Dict, ui: UI) -> object:
    ui.header()
    kind = item.get("passage_kind", "hypothesis")
    passage = item.get("passage") or item["hypothesis"]
    if kind == "hypothesis":
        ui.note(f"system: {item.get('slt_model', '?')} / {item.get('condition', '?')}; this is "
                f"machine output and may be ungrammatical; read it charitably.")
        label, asked = "System translation", "this TRANSLATION"
    else:
        ui.note("This passage is a human reference translation, not system output.")
        label, asked = "Reference translation", "this PASSAGE"
    ui.block(label, passage, item.get("passage_en"))
    ui.block("Question", item["question"], item.get("question_en"))
    ui.options(item["options"], gloss=item.get("options_en"))
    if item.get("passage_en") or item.get("options_en"):
        ui.note("English lines are literal glosses written by a model, as a reading aid. "
                "Answer from the ORIGINAL where you can.")
    res = ui.integer(f"Which option does {asked} support?", 1, len(item["options"]))
    if res in (BACK, SKIP, QUIT):
        return res
    return {"choice": int(res) - 1, "passage_kind": kind,
            **({"agreement_shown": True} if SHOW_AGREEMENT else {})}


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def _one(items: List[Dict], responses: Dict[str, Dict], kind: Optional[str]):
    """The whole block for one condition, or for everything when kind is None."""
    keep = {i: r for i, r in responses.items()
            if kind is None or (r.get("passage_kind")
                                or {it["item_id"]: it.get("passage_kind", "hypothesis")
                                    for it in items}.get(i)) == kind}
    return _summarize_subset(items, keep)


def summarize(items: List[Dict], responses: Dict[str, Dict]) -> Tuple[Dict, List[str]]:
    kinds = sorted({it.get("passage_kind", "hypothesis") for it in items})
    out, lines = _summarize_subset(items, responses)
    if len(kinds) > 1:
        out["by_passage_kind"] = {}
        for k in kinds:
            sub, sub_lines = _one(items, responses, k)
            out["by_passage_kind"][k] = sub
            lines += ["", f"  --- passage = {k.upper()} " + "-" * (54 - len(k))] + sub_lines[1:]
        lines += ["", dim("  The reference condition is a control on the judge: the model"),
                  dim("  is correct there by construction, since the round-trip gate"),
                  dim("  required it to pick the key from the reference.")]
    return out, lines


def _summarize_subset(items: List[Dict], responses: Dict[str, Dict]) -> Tuple[Dict, List[str]]:
    by_id = {it["item_id"]: it for it in items}
    n = n_agree = n_h_correct = n_t_correct = 0
    n_h_ns = n_t_ns = 0
    cell = Counter()                       # (LLM correct, human correct)
    pairs: List[Tuple[object, object]] = []
    n_with_teacher = 0
    for item_id, r in responses.items():
        it = by_id.get(item_id)
        if not it or r.get("choice") is None:
            continue
        n += 1
        human, gold = r["choice"], it["gold_index"]
        ns = len(it["options"]) - 1
        n_h_correct += int(human == gold)
        n_h_ns += int(human == ns)
        teacher = it.get("teacher_choice")
        if teacher is None:
            continue
        n_with_teacher += 1
        n_agree += int(human == teacher)
        n_t_correct += int(teacher == gold)
        n_t_ns += int(teacher == ns)
        cell[(teacher == gold, human == gold)] += 1
        pairs.append((human, teacher))

    kappa = cohen_kappa(pairs) if pairs else None
    out = {"n": n, "n_with_teacher": n_with_teacher,
           "agreement": 100 * n_agree / n_with_teacher if n_with_teacher else None,
           "kappa": kappa,
           "human_accuracy": 100 * n_h_correct / n if n else None,
           "teacher_accuracy": 100 * n_t_correct / n_with_teacher if n_with_teacher else None,
           "human_not_stated": n_h_ns, "teacher_not_stated": n_t_ns,
           "confusion": {f"teacher_{'ok' if a else 'wrong'}__human_{'ok' if b else 'wrong'}": v
                         for (a, b), v in cell.items()}}
    lines = [f"  {n} (question, passage) items answered"]
    if not n_with_teacher:
        lines += ["", dim("  no LLM answers in the pack; run prepare_samples.py --fill-teacher"),
                  "", f"  human answers matching gold                       {prop(n_h_correct, n)}"]
        return out, lines
    lines += ["", "  Human vs LLM",
              f"    same option chosen                               {prop(n_agree, n_with_teacher)}",
              f"    Cohen's kappa                                    {kappa:.3f}",
              "", "  Accuracy against the pipeline's gold answer",
              f"    human                                            {prop(n_h_correct, n)}",
              f"    LLM                                              {prop(n_t_correct, n_with_teacher)}",
              "", "  Joint outcomes",
              f"    both correct                                     {prop(cell[(True, True)], n_with_teacher)}",
              f"    LLM correct, human wrong                         {prop(cell[(True, False)], n_with_teacher)}",
              f"    human correct, LLM wrong                         {prop(cell[(False, True)], n_with_teacher)}",
              f"    both wrong                                       {prop(cell[(False, False)], n_with_teacher)}",
              "", "  Reaches for 'not stated'",
              f"    human                                            {prop(n_h_ns, n)}",
              f"    LLM                                              {prop(n_t_ns, n_with_teacher)}"]
    return out, lines
