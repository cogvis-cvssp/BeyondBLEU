from __future__ import annotations

# -----------------------------------------------------------------------------
# human_eval_question_generation.py: STAGE 2. Does a generated question test the
# content unit it was anchored on, and can it be answered from the reference?
#
# The annotator sees reference, source unit and question, and deliberately NOT
# the answer or the options, so the judgement cannot be anchored on the key
# (stage 3 evaluates those, on a subset of the same items).
#
# Items are sampled from ADMITTED questions: this measures what the metric
# actually uses. What the gates threw away is stage 4.
#
# `grounded_binding` checks that a question borrows words from the rest of the sentence
# only where the PASSAGE ITSELF ties them to the unit. An invented binding ("wie stark
# ist der wind an der nordsee?" where the sentence ties the gusts, not the wind, to the
# North Sea) is the one failure no automatic gate can catch: the round-trip gate asks the same model that invented it,
# and it reproduces its own misreading and confirms the item.
# -----------------------------------------------------------------------------

from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from common import BACK, QUIT, SKIP, UI, ask_series, bold, counts_table, dim, prop, rule

# Off by default, and deliberately so: the options are withheld here precisely so
# `tests_unit` and `answerable` cannot be anchored on the key. run_eval --show-options
# turns it on for a diagnostic re-read, and every response made that way is stamped
# options_shown=True so the report can hold those judgements apart from the blind ones.
SHOW_OPTIONS = False

STAGE = "question_generation"
TITLE = "Stage 2: question generation"

TESTS_UNIT = [
    ("h", "high:     squarely tests this unit"),
    ("m", "medium:   partially, or tests a neighbouring unit"),
    ("l", "low:      tests something else entirely"),
]
ANSWERABLE = [
    ("y", "yes:      uniquely determined by the reference alone"),
    ("p", "partly:   underdetermined; needs a judgement call"),
    ("n", "no:       needs world knowledge, or cannot be answered"),
]
WELLFORMED = [
    ("y", "yes:      natural, self-contained, does not leak its own answer"),
    ("n", "no:       leaks the answer / yes-no / ungrammatical / refers to 'the sentence'"),
]
GROUNDED_BINDING = [
    ("y", "yes:      every link the question assumes is stated by the reference"),
    ("n", "no:       it assumes a link the reference never makes"),
    ("u", "unsure:   cannot tell"),
]

GUIDELINES = f"""
{bold('  Stage 2 guidelines')}
{rule()}
{bold('  Does the question assume a link the reference never makes?')}
  A question usually has to say what it is asking about, and it may borrow words from
  the sentence to do so. The test is whether the SENTENCE ITSELF puts those words
  together with the unit being asked about.

  reference: "morgen wieder schwacher im norden mäßiger wind an der nordsee starke böen"
  unit:      "starke böen"
    "Wie sind die Böen an der Nordsee?"      -> y. The sentence does tie the gusts to
                                                the North Sea.
    "Wie stark ist der Wind an der Nordsee?" -> n. The sentence ties the MODERATE WIND
                                                to the north, not to the North Sea. The
                                                question invents that link, so its
                                                answer is not something the sentence
                                                settles, and a translation is then
                                                marked wrong for content that was never
                                                there.

  This is not about whether the question is answerable in the abstract: an invented
  binding often has a perfectly plausible-looking answer. Ask only whether the
  sentence licenses the connection the question takes for granted.
{rule()}
"""


def annotate(item: Dict, ui: UI) -> object:
    ui.header()
    # Gloss BESIDE the original, never instead of it. A gloss that quietly repairs a
    # misreading hides the very thing `grounded_binding` is asked to find: a reference
    # reading `im südosten` and a question reading `im Süden und Osten` both come out as
    # "in the southeast", so an invented binding looks grounded.
    ui.block("Reference", item["reference"], item.get("reference_en"))
    ui.block("Source unit", item["unit"], item.get("unit_en"))
    ui.block("Generated question", item["question"], item.get("question_en"))
    if item.get("question_en") or item.get("reference_en"):
        ui.note("English lines are literal glosses written by a model, as a reading aid. "
                "Decide the binding question on the ORIGINAL: a gloss can smooth over "
                "exactly the mismatch you are looking for.")

    shown = bool(SHOW_OPTIONS and item.get("options"))
    if shown:
        ui.options(item["options"], mark=item.get("gold_index"), mark_label="key",
                   gloss=item.get("options_en"))
        ui.note("Options revealed (--show-options). This judgement is ANCHORED on the key "
                "and is recorded as such: it is not comparable with the blind judgements "
                "that make up the reported usable rate.")

    res = ask_series(ui, [
        ("tests_unit", lambda u, a: u.choice("Does the question test THIS unit?", TESTS_UNIT)),
        ("answerable", lambda u, a: u.choice("Is it answerable from the reference alone?", ANSWERABLE)),
        ("grounded_binding",
         lambda u, a: u.choice("Does it assume only links the reference states?",
                               GROUNDED_BINDING)),
        ("wellformed", lambda u, a: u.choice("Is the question well formed?", WELLFORMED)),
    ])
    if res in (BACK, SKIP, QUIT):
        return res
    return {**res, "options_shown": shown} if shown else res


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def summarize(items: List[Dict], responses: Dict[str, Dict]) -> Tuple[Dict, List[str]]:
    by_id = {it["item_id"]: it for it in items}
    tf, an, gb, wf = Counter(), Counter(), Counter(), Counter()
    usable = usable_and_tests_unit = anchored = 0
    by_type: Dict[str, List[int]] = defaultdict(list)
    # Per-unit volume, not the unit string: with generation uncapped the interesting
    # question is whether the 4th question about a unit is as good as the 1st, and a
    # round-robin sample over units cannot see that.
    by_volume: Dict[int, List[int]] = defaultdict(list)
    n = 0
    for item_id, r in responses.items():
        if item_id not in by_id or not r.get("tests_unit"):
            continue
        it = by_id[item_id]
        n += 1
        tf[r["tests_unit"]] += 1
        an[r["answerable"]] += 1
        gb[r.get("grounded_binding", "u")] += 1
        wf[r["wellformed"]] += 1
        anchored += bool(r.get("options_shown"))
        # USABILITY excludes tests_unit deliberately. That code asks whether the question
        # probes the unit it was ANCHORED on, which is a property of the anchor rather than
        # of the question: handed a span that carries no content, a generator that asks
        # something real must test a neighbouring unit, and penalising the question for
        # that double-counts a failure the excess rate already reports. The anchor codes
        # are reported separately below.
        ok = (r["answerable"] == "y" and r["wellformed"] == "y"
              and r.get("grounded_binding") == "y")
        usable += ok
        usable_and_tests_unit += ok and r["tests_unit"] == "h"
        by_type[str(it.get("unit", "?"))].append(1 if ok else 0)
        by_volume[int(it.get("unit_item_count") or 0)].append(1 if ok else 0)

    out = {"n": n, "tests_unit": dict(tf), "answerable": dict(an),
           "grounded_binding": dict(gb), "wellformed": dict(wf),
           "usable": usable, "usable_rate": 100 * usable / n if n else None,
           "usable_and_tests_unit": usable_and_tests_unit, "anchored_judgements": anchored}
    lines = [f"  {n} questions judged"
             + (f"  ({anchored} with the options revealed: anchored on the key, not "
                f"comparable with the rest)" if anchored else ""), "", "  Tests the source unit"]
    lines += counts_table(tf, TESTS_UNIT, n)
    lines += ["", "  Answerable from the reference alone"]
    lines += counts_table(an, ANSWERABLE, n)
    lines += ["", "  Assumes only links the reference states"]
    lines += counts_table(gb, GROUNDED_BINDING, n)
    lines += ["", "  Well formed"]
    lines += counts_table(wf, WELLFORMED, n)
    lines += ["", f"  USABLE (answerable + grounded binding + well formed)  {prop(usable, n)}",
              dim("    tests_unit is NOT part of this: it judges the anchor, not the"),
              dim("    question, and the excess rate already counts a bad anchor."),
              f"    also squarely tests its unit                      {prop(usable_and_tests_unit, n)}"]
    if len(by_volume) > 1:
        lines += ["", "  Usable rate by how many items the source unit carries"]
        for k in sorted(v for v in by_volume if v):
            lines.append(f"    unit carries {k} admitted item(s){'':<19} "
                         f"{prop(sum(by_volume[k]), len(by_volume[k]))}")
    if by_type:
        lines += ["", "  Usable rate by source unit"]
        for t in sorted(by_type, key=lambda t: -len(by_type[t])):
            v = by_type[t]
            lines.append(f"    {t:<48} {prop(sum(v), len(v))}")
    return out, lines
