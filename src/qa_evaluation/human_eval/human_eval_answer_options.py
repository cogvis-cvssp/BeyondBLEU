from __future__ import annotations

# -----------------------------------------------------------------------------
# human_eval_answer_options.py: STAGE 3. Are the key and the four distractors
# sound, and is the item answerable as posed?
#
# Three parts, in this order for a reason:
#   0. CLOSED BOOK: question and options with NO passage. The distractor prompt is
#      built around one claim: "a reader who has NOT seen the passage must find all
#      five options equally possible". This measures that claim directly. Note what
#      an admitted item is: one the LLM's world-knowledge probe could NOT answer
#      with the passage withheld. So a human who can answer it anyway is a residual
#      false admission of that gate, which nothing else in the harness can see.
#   A. BLIND: the annotator answers the MCQ from the reference with the key
#      hidden. Agreement with the gold index is item validity measured without
#      anchoring, and it is the same task the LLM's round-trip gate performs,
#      so the two are directly comparable.
#   B. REVEALED: key accuracy, then each distractor: clearly wrong / also
#      correct / synonym of the key / wrong kind / implausible.
#
# The order is what makes part 0 sound, and it is one-way: the reference cannot be
# un-seen. Stepping back into part 0 after it has been shown is allowed (the
# alternative is losing the item) but flags the response, and the report drops those
# from the closed-book rate rather than quietly counting a contaminated guess.
#
# The 'also correct' and 'synonym' rates are what the LLM ambiguity gate let
# through; stage 4 measures the same gate's errors in the other direction.
# -----------------------------------------------------------------------------

from collections import Counter
from typing import Dict, List, Tuple

from common import (
    BACK, QUIT, SKIP, UI, ask_series, bold, counts_table, dim, green, prop, red, rule,
)

STAGE = "answer_options"
TITLE = "Stage 3: answer options"

KEY_ACCURACY = [
    ("h", "high:     correct, and the best answer to the question"),
    ("m", "medium:   acceptable but imprecise, or one of several equally good"),
    ("l", "low:      wrong"),
]
# 'i' split in two: the distractor prompt treats "does not answer the question at all"
# and "answers it but implausibly" as different failures, and its worked examples turn
# on the first: four other words lifted from the sentence leave the key as the only
# option of the right kind, which is the failure that makes an item guessable.
DISTRACTOR = [
    ("o", "ok:       clearly wrong given the reference, and plausible"),
    ("a", "also:     also correct or acceptable (ambiguous item)"),
    ("s", "synonym:  a paraphrase/synonym/spelling variant of the key"),
    ("k", "kind:     does not answer this question at all (wrong type of thing)"),
    ("i", "implaus:  right kind, but too odd to compete with the key"),
]

GUIDELINES = f"""
{bold('  Stage 3 guidelines')}
{rule()}
{bold('  Part 0: the closed-book guess')}
  You are shown the question and the six options with NO passage. Pick the one you
  would bet on. If they all look equally possible, that is the intended state of a
  good item; pick any of them; a spread of arbitrary guesses is what a sound item
  looks like in the aggregate. What matters is the case where one option is obviously
  the answer without the passage, because then the item tests nothing.

{bold('  Distractors: k or i?')}
  k: it does not answer THIS question. Question asks WHERE, option is a time or a
      weather phenomenon. Dropping it into the question's slot gives nonsense. These
      are the ones that give an item away: they leave the key as the only option of
      the right kind.
  i: it does answer the question, and is of the right kind, but no reader would
      seriously pick it: wrong register, absurd for this context, wrong language.
{rule()}
"""


def _distractor_indices(item: Dict) -> List[int]:
    """Content options 0-4 minus the key (option 5 is the 'not stated' sentinel)."""
    return [i for i in range(min(5, len(item["options"]))) if i != item["gold_index"]]


def annotate(item: Dict, ui: UI) -> object:
    ui.header()
    # Glosses BESIDE the originals, never instead of them. Two distractor codes ask about
    # synonymy with the key and about register, which a gloss can smooth over or invent, so
    # the original is what the judgement is made on.
    ui.block("Question", item["question"], item.get("question_en"))
    ui.options(item["options"], gloss=item.get("options_en"))
    if item.get("question_en") or item.get("options_en"):
        ui.note("English lines are literal glosses written by a model, as a reading aid. "
                "Judge on the ORIGINAL where you can: a gloss can hide a synonym of the "
                "key, or invent one that is not there.")
    # The reference is printed by the `blind` step, not here: everything above it must
    # be answerable without it. `seen` survives a :b, so a closed-book answer given
    # after the reference appeared is recorded as what it is.
    state = {"revealed": False, "contaminated": False}

    def closed_book(u: UI, a: Dict) -> object:
        if state["revealed"]:
            state["contaminated"] = True
            print(red("\n  ! the reference is already on screen, so this answer is no "
                      "longer closed-book and the report will exclude it."))
        else:
            u.note("The reference is NOT shown yet, and will not be until you answer. "
                   "If all five look equally possible, that is what a SOUND item looks "
                   "like; pick any of them and move on. The point is not whether you "
                   "are right: it is whether the bank as a whole can be solved without "
                   "reading anything, so an arbitrary spread of guesses is the good "
                   "outcome. Chance is 1 in 6.")
        return u.integer("Closed book: which option would you bet on?",
                         1, len(item["options"]))

    def blind(u: UI, a: Dict) -> object:
        if not state["revealed"]:
            state["revealed"] = True
            ui.block("Reference", item["reference"], item.get("reference_en"))
            ui.options(item["options"], gloss=item.get("options_en"))
        return u.integer("Which option does the REFERENCE support? (key hidden)",
                         1, len(item["options"]))

    def key_accuracy(u: UI, a: Dict) -> object:
        gold = item["gold_index"]
        print(f"\n{dim('The pipeline marked')} "
              f"{bold(str(gold + 1))}) {green(item['options'][gold])} {dim('as the key.')}")
        if a.get("blind") is not None:
            same = (a["blind"] - 1) == gold
            print(dim("  your blind answer " + ("matches." if same else
                                                f"was {a['blind']}) {item['options'][a['blind'] - 1]}.")))
        return u.choice("Is the key correct?", KEY_ACCURACY)

    def distractor(idx: int):
        def step(u: UI, a: Dict) -> object:
            return u.choice(f"Distractor {idx + 1}) {item['options'][idx]}", DISTRACTOR)
        return step

    steps = [("closed_book", closed_book), ("blind", blind), ("key_accuracy", key_accuracy)]
    steps += [(f"d{i}", distractor(i)) for i in _distractor_indices(item)]

    res = ask_series(ui, steps)
    if res in (BACK, SKIP, QUIT):
        return res
    return {
        "closed_book_choice": int(res["closed_book"]) - 1,      # 0-based, as gold_index is
        "closed_book_contaminated": state["contaminated"],
        "blind_choice": int(res["blind"]) - 1,                 # 0-based, comparable to gold_index
        "key_accuracy": res["key_accuracy"],
        "distractors": {str(i): res[f"d{i}"] for i in _distractor_indices(item) if f"d{i}" in res},
    }


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def summarize(items: List[Dict], responses: Dict[str, Dict]) -> Tuple[Dict, List[str]]:
    by_id = {it["item_id"]: it for it in items}
    key, dist = Counter(), Counter()
    n = n_blind_gold = n_blind_notstated = 0
    n_clean = n_ambiguous_item = n_giveaway_item = 0
    n_cb = n_cb_gold = n_cb_notstated = n_cb_dropped = 0
    n_probe_guessed = 0
    for item_id, r in responses.items():
        it = by_id.get(item_id)
        if not it or not r.get("key_accuracy"):
            continue
        n += 1
        key[r["key_accuracy"]] += 1
        codes = list((r.get("distractors") or {}).values())
        dist.update(codes)
        n_blind_gold += int(r.get("blind_choice") == it["gold_index"])
        n_blind_notstated += int(r.get("blind_choice") == len(it["options"]) - 1)
        n_ambiguous_item += int(any(c in ("a", "s") for c in codes))
        n_giveaway_item += int(any(c == "k" for c in codes))
        n_clean += int(r["key_accuracy"] == "h" and codes and all(c == "o" for c in codes))
        if r.get("closed_book_choice") is None:
            continue
        if r.get("closed_book_contaminated"):
            n_cb_dropped += 1
            continue
        n_cb += 1
        n_cb_gold += int(r["closed_book_choice"] == it["gold_index"])
        n_cb_notstated += int(r["closed_book_choice"] == len(it["options"]) - 1)
        # The probe's own answer on the same item, when the pack recorded it. On an
        # ADMITTED item it never equals gold (that is why the item was admitted), so
        # this is a sanity check on the pack, not a rate.
        n_probe_guessed += int(it.get("probe_choice") == it["gold_index"])
    n_d = sum(dist.values())
    chance = 100.0 / max(1, len(items[0]["options"]) if items else 6)

    out = {"n": n, "key_accuracy": dict(key), "distractors": dict(dist),
           "blind_matches_gold": n_blind_gold, "blind_not_stated": n_blind_notstated,
           "closed_book_n": n_cb, "closed_book_matches_gold": n_cb_gold,
           "closed_book_not_stated": n_cb_notstated,
           "closed_book_excluded": n_cb_dropped,
           "items_with_ambiguity": n_ambiguous_item,
           "items_with_wrong_kind_distractor": n_giveaway_item, "clean_items": n_clean}
    lines = [f"  {n} items judged, {n_d} distractors", ""]
    if n_cb or n_cb_dropped:
        lines += ["  Guessability (closed book: no passage shown)",
                  f"    human guessed the key                            {prop(n_cb_gold, n_cb)}",
                  f"    chance is {chance:.1f}%; the LLM's probe scored 0% by "
                  f"construction{'' if not n_probe_guessed else f' (! {n_probe_guessed} pack anomalies)'}",
                  f"    human guessed 'not stated'                       {prop(n_cb_notstated, n_cb)}"]
        if n_cb_dropped:
            lines.append(f"    excluded, reference already seen                 {n_cb_dropped}")
        lines.append("")
    lines += ["  Item validity (blind human answer from the reference)",
              f"    human = pipeline gold                            {prop(n_blind_gold, n)}",
              f"    human chose 'not stated'                         {prop(n_blind_notstated, n)}",
              "", "  Key accuracy"]
    lines += counts_table(key, KEY_ACCURACY, n)
    lines += ["", "  Distractors"]
    lines += counts_table(dist, DISTRACTOR, n_d)
    lines += ["", "  Per item",
              f"    at least one ambiguous/synonym distractor        {prop(n_ambiguous_item, n)}",
              f"    at least one wrong-kind distractor              {prop(n_giveaway_item, n)}",
              f"    clean (key high, all four distractors ok)        {prop(n_clean, n)}"]
    return out, lines
