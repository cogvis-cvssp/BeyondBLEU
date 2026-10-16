from __future__ import annotations

# -----------------------------------------------------------------------------
# human_eval_unit_extraction.py: STAGE 1. Does content-unit extraction recover the
# content of a reference, and is what it emits actually in the reference?
#
# One reference is one item, and the annotator marks three things, each against its
# own denominator, which is what makes the results reportable rates rather than a score:
#
#   1. MISSED      of the reference words no span carries, which were content?
#                  -> COVERAGE = TP/(TP+FN) over reference content words, where TP (a
#                  span demonstrably carries the word) is COMPUTED, not judged. So the
#                  annotator rules on a handful of words and the rate still rests on a
#                  large denominator. The same marks also give OMISSION PURITY, the share
#                  of the extractor's omissions that were justified (a useful diagnostic
#                  with a much smaller denominator, and NOT coverage: three misses out of
#                  18 omissions reads as 83% while the same three out of 177 content
#                  words is 98.3% coverage).
#   2. UNGROUNDED  which spans are not in the reference at all?
#                  -> GROUNDEDNESS over all extracted spans.
#   3. NON-CONTENT which of the REMAINING spans carry no content (a bare article or
#                  copula, a fragment that cannot be probed)?
#                  -> CONTENTFULNESS over GROUNDED spans, and SPAN PRECISION (grounded
#                  AND content) over all spans.
#
# Question 3 is asked only of spans that survived question 2. A span that is not in the
# sentence cannot be judged for what it carries, and asking both would penalise one bad
# span twice and enter it in two failure rates.
#
# The rates are deliberately kept apart and never combined into an F-score: they count
# different things, words on one side and spans on the other. A summary RATING (-1 per
# mark) is derived from the marks rather than typed, so it can never disagree with its
# own parts, but it counts missed WORDS and therefore grows with reference length, so
# the rates are the comparable numbers.
#
# Every judgement is anchored in the reference itself, so no annotator has to invent a
# gold inventory first, and the denominator is the same for every annotator.
#
# Two limitations. COVERAGE IS SURFACE BOUNDED: content the reference expresses without
# a word carrying it cannot be counted as missed. And the micro rate treats words as
# independent when words within a reference are not, so the macro mean over references
# is reported beside it.
#
# Groundedness is worth asking because `locate_unit` falls back to a four-character
# prefix match on a span's first word, so a span the extractor did not copy verbatim can
# still be placed and admitted.
#
# REDUNDANCY IS NOT ASKED, by any of the three: a span naming content another span
# already names is grounded and is content. Nothing else measures it either
# (`dedup_unit` judges repetition only WITHIN a unit), and 41% of the admitted-item pairs
# sharing a gold answer inside one reference come from different units.
# -----------------------------------------------------------------------------

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from common import (
    BACK, NA, QUIT, SKIP, UI, ask_series, bold, counts_table, dim, prop, rule,
    yellow,
)

STAGE = "unit_extraction"
TITLE = "Stage 1: content-unit extraction"

# Trailing/leading marks that are not part of a word for matching purposes.
_PUNCT = ".,;:!?()[]{}\"'„“”»«›‹…-–\u2014" + "。，、？！；：（）「」『』《》〈〉～·"

# A copy of unit_pipeline.CLOSED_CLASS, the pipeline's own "can never be an answer" set,
# so the annotation CLIs need neither the LLM nor the pipeline modules.
# prepare_samples.py imports both and warns if the two drift.
CLOSED_CLASS = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen",
    "es", "sich", "man", "ist", "sind", "war", "waren", "wird", "werden", "sein",
    "hat", "haben", "und", "oder", "dass",
    "the", "a", "an", "it", "is", "are", "was", "were", "be", "and", "or", "that",
}

SEGMENTATION = [
    ("a", "about right: carved at sensible widths"),
    ("o", "over-segmented: a phrase that belongs together is only there in pieces"),
    ("u", "under-segmented: one span lumps content that can be lost separately"),
    ("b", "both: some phrases split, others lumped"),
]

GUIDELINES = f"""
{bold('  Stage 1 guidelines')}
{rule()}
{bold('  1. Which left-out words were MISSED?')}
  The words listed are the ones no extracted span carries. Mark the numbers of those
  that are CONTENT: something a mistranslation could get wrong and a reader would
  notice: an entity, an action, a time, a place, a quantity, a negation, a modifier,
  a relation.
  Two kinds of word are already gone from the list, so you never rule on them: a word
  some span carries at any width ('norden' is not listed once 'im norden' was
  extracted), and a closed-class word the pipeline itself refuses as an answer ('der',
  'ist', 'und', 'es'), printed dim underneath and counted as rightly left out.
  What is left is genuinely open, so read it on its merits. DO mark a preposition or
  adverb that carries a real relation ('neben', 'über', 'bis', 'noch', 'teils'): it is
  content, and losing it changes the sentence, which is exactly why the closed class
  does not contain it.
  Empty line = nothing was missed.

{bold('  2. Which spans are NOT GROUNDED?')}
  A span is grounded if it is IN the reference: the same words, in that order, allowing
  inflection and case. Mark a span that is not: a word the sentence does not contain, a
  normalisation the extractor invented ('schwacher' -> 'schwächer'), a paraphrase, or a
  span whose words are present but not together.
  This is not a judgement about whether the span is worth a question; that is the next
  one. Empty line = all of them are grounded.

{bold('  3. Which of the remaining spans are NOT CONTENT UNITS?')}
  Asked only of the spans you did NOT call ungrounded: a span that is not in the
  sentence cannot be judged for what it carries, and marking it twice would penalise
  one bad span twice.
  Mark a span that is really there and still cannot be probed: a bare article or copula
  ('der', 'wird'), a fragment carrying nothing on its own. A trivial but real piece of
  content does NOT count; this is for spans that carry no content at all.
  Empty line = all of them carry content.

{bold('  4. Is the sentence carved at the right widths?')}
  One judgement for the whole reference, about the SET of spans rather than any one of
  them.
  o over-segmented: a phrase that belongs together appears ONLY in pieces: 'zähen' and
    'nebelfeldern' as two spans with no 'zähen nebelfeldern' anywhere.
  u under-segmented: one span lumps content a translation could lose separately:
    'sonne und wolken' as a single span, when a translation can keep the sun and drop
    the clouds.
  A phrase AND a word inside it both being extracted is NOT over-segmentation: that is
  intended, since the two probe different things ('im osten und südosten' alongside
  'südosten'). Over-segmentation is when the WHOLE is missing, not when a part is also
  present.

{bold('  What none of the first three asks about')}
  A span that repeats content another span already names ('südlichen bergland' beside
  'im südlichen bergland'). It is grounded and it is content, so it costs nothing.
  A span narrower or wider than you would have chosen, as long as it is content.
{rule()}
"""


# ---------------------------------------------------------------------------
# coverage: which reference words does the span list carry?
# ---------------------------------------------------------------------------

def _norm(tok: str) -> str:
    return tok.casefold().strip(_PUNCT)


# Languages written without spaces between words. Their references tokenise to ONE
# whitespace token, so coverage over "words" would compare the whole sentence against
# each span and find nothing carried: 0% coverage by construction, and the annotator
# asked whether the entire sentence is a missed content word. The extractor already
# works in characters for these (`locate_unit` returns character offsets), so the
# harness does too.
_CJK = {"zh", "ja"}


def _cjk(lang: Optional[str]) -> bool:
    return (lang or "de") in _CJK


def words(reference: str, lang: Optional[str] = None) -> List[str]:
    """Reference tokens, punctuation-only ones dropped (there is nothing to miss).

    Whitespace tokens, except in a language written without spaces, where the token is
    the character."""
    if _cjk(lang):
        return [ch for ch in reference if _norm(ch)]
    return [t for t in reference.split() if _norm(t)]


def _coverage_cjk(reference: str, spans: List[str]) -> Tuple[List[str], List[bool]]:
    """Character-level coverage: a character is carried if some span's text covers it.

    Every occurrence of a span is credited, which is the same deliberate generosity as
    the Latin path's subspan fallback; it can only make coverage look better, and the
    spans it comes from are what the grounding question catches."""
    keep = [i for i, ch in enumerate(reference) if _norm(ch)]
    at = {orig: k for k, orig in enumerate(keep)}
    covered = [False] * len(keep)
    for span in spans:
        s = (span or "").strip()
        if not s:
            continue
        start = 0
        while True:
            j = reference.find(s, start)
            if j < 0:
                break
            for o in range(j, j + len(s)):
                if o in at:
                    covered[at[o]] = True
            start = j + 1
    return [reference[i] for i in keep], covered


def coverage(reference: str, spans: List[str], lang: Optional[str] = None) -> Tuple[List[str], List[bool]]:
    """Mark which reference words some extracted span carries.

    A word is covered if it is a span or a word INSIDE one ('norden' is covered by
    'im norden'). The whole-span window is preferred so a word occurring twice is
    consumed at the occurrence the span actually names; a span that sits nowhere in
    the sentence as a window still covers whichever of its words are there, which is
    the "or a subspan" case and deliberately generous: it can only make recall look
    better, and the spans it comes from are the ones the precision question catches.
    """
    if _cjk(lang):
        return _coverage_cjk(reference, spans)
    toks = words(reference)
    low = [_norm(t) for t in toks]
    covered = [False] * len(toks)
    for span in spans:
        want = [w for w in (_norm(w) for w in span.split()) if w]
        if not want:
            continue
        windows = [i for i in range(len(low) - len(want) + 1) if low[i:i + len(want)] == want]
        fresh = [i for i in windows if not all(covered[i:i + len(want)])]
        if windows:
            i = (fresh or windows)[0]
            for j in range(i, i + len(want)):
                covered[j] = True
        else:
            for j, t in enumerate(low):
                if t in set(want):
                    covered[j] = True
    return toks, covered


def left_out(item: Dict) -> List[Tuple[int, str]]:
    """(position, word) for every reference word no extracted span carries."""
    toks, covered = coverage(item["reference"], [u["unit"] for u in item.get("units", [])],
                             item.get("lang"))
    return [(i, t) for i, (t, c) in enumerate(zip(toks, covered)) if not c]


def progress(items: List[Dict], responses: Dict[str, Dict]) -> str:
    """Running totals in the units this stage's rates are computed over.

    The item count is references, but groundedness and excess are rates over SPANS and
    coverage is a rate over WORDS, so a reference count does not say how much evidence
    has accumulated. A 190-reference pack can pass 250 spans a third of the way in."""
    by_id = {it["item_id"]: it for it in items}
    spans = words = 0
    for item_id, r in responses.items():
        if item_id not in by_id or r.get("rating") is None:
            continue
        spans += r.get("n_spans", 0)
        words += r.get("n_words", 0)
    total = sum(len(it.get("units", [])) for it in items)
    return f"{spans}/{total} spans, {words} words judged"


def marked_reference(item: Dict) -> Tuple[str, int]:
    """The reference with [[ ]] around every extracted span, and how many spans could not
    be shown that way.

    Flat markers cannot express a span sitting inside another, so at each starting point
    the WIDEST span is bracketed and narrower ones are skipped, remaining in the numbered
    list. That ordering matters: it keeps the invariant an annotator reads off this line:
    an unbracketed word is one no span carries, which is exactly what question 1 rules on.
    Positions index `reference.split()`, or characters in a language written without
    spaces, matching what the extractor located them against.
    """
    ref, lang = item["reference"], item.get("lang")
    units = item.get("units", [])
    if _cjk(lang):
        # `locate_unit` reports CHARACTER offsets for a language written without spaces,
        # so the span's extent is len(unit) characters rather than its token count.
        spans = sorted({(u["position"], u["position"] + len(u["unit"]))
                        for u in units if u.get("position") is not None},
                       key=lambda ab: (ab[0], -ab[1]))
        out, cursor, shown = [], 0, 0
        for a, b in spans:
            if a < cursor or b > len(ref):
                continue
            out.append(ref[cursor:a])
            out.append("[[" + ref[a:b] + "]]")
            cursor, shown = b, shown + 1
        out.append(ref[cursor:])
        return "".join(out), len(units) - shown
    toks = ref.split()
    spans = sorted({(u["position"], u["position"] + len(u["unit"].split()))
                    for u in units if u.get("position") is not None},
                   key=lambda ab: (ab[0], -ab[1]))
    out, cursor, shown = [], 0, 0
    for a, b in spans:
        if a < cursor or b > len(toks):
            continue
        out += toks[cursor:a]
        out.append("[[" + " ".join(toks[a:b]) + "]]")
        cursor, shown = b, shown + 1
    out += toks[cursor:]
    return " ".join(out), len(units) - shown


def split_left_out(item: Dict) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
    """Left-out words as (ask the human, decided by the pipeline's own rule).

    The pipeline already refuses a closed-class word as an answer (`screen` drops any
    question whose answer is entirely CLOSED_CLASS), so a human ruling on 'und', 'die'
    or 'ist' costs annotator time to reproduce a decision the code has already made and
    would be held to anyway. Those words are counted as correctly left out (TN) and
    printed, so the call stays visible and auditable, but they are not asked about.

    Everything else IS asked, including every preposition and adverb: CLOSED_CLASS is
    narrow by design ('über', 'bis', 'noch', 'teils' are absent from it because they
    are content a translation must carry), and those are exactly the words where the
    extractor's misses are worth finding.
    """
    rest = left_out(item)
    return ([(i, w) for i, w in rest if _norm(w) not in CLOSED_CLASS],
            [(i, w) for i, w in rest if _norm(w) in CLOSED_CLASS])


# ---------------------------------------------------------------------------
# annotation
# ---------------------------------------------------------------------------

def _show(ui: UI, item: Dict, missing: List[Tuple[int, str]],
          closed: List[Tuple[int, str]]) -> None:
    """Redraw the whole item: both numbered lists stay on screen for both questions."""
    ui.header()
    # The label names the reference language, since packs cover several languages.
    _LANGNAME = {"de": "German", "en": "English", "fi": "Finnish", "fr": "French",
                 "ru": "Russian", "sv": "Swedish", "es": "Spanish", "zh": "Chinese",
                 "ja": "Japanese", "ko": "Korean"}
    _lang = _LANGNAME.get(item.get("lang", "de"), item.get("lang", "de"))
    ui.block(f"Reference (gold {_lang})", item["reference"], item.get("reference_en"))

    # The reference again with every extractable span bracketed. The marked lines make
    # coverage readable at a glance (an unbracketed word is a word no span carries, which
    # is what question 1 rules on), and the marked gloss is produced by glossing the
    # MARKED source, so the brackets are placed by the model that read the sentence rather
    # than by string matching, which aligns only ~78% of span glosses to a freely written
    # reference gloss.
    marked, hidden = marked_reference(item)
    if item.get("units"):
        ui.block("Spans marked in place", marked, item.get("reference_marked_en"))
        if hidden:
            ui.note(f"{hidden} span(s) sit inside or across another and cannot be "
                    f"bracketed inline; they are in the numbered list below.")

    # Each span carries its own gloss, in a column, so a reader who does not read
    # German judges groundedness on the same evidence a German reader does. The
    # glosses come from the pack (prepare_samples --gloss), and every fragment there
    # was glossed INSIDE this reference; a bare span glossed alone comes back junk.
    spans = item.get("units", [])
    print(f"\n{dim('Extracted spans:')}")
    pad = min(34, max((len(u["unit"]) for u in spans), default=0))
    for n, u in enumerate(spans, 1):
        gloss = u.get("unit_en")
        print(f"  {bold(str(n) + ')')} {u['unit']:<{pad if gloss else 0}}"
              + (f"   {dim('▸ ' + gloss)}" if gloss else ""))
    if not spans:
        print(dim("  (none: the extractor returned nothing for this reference)"))

    # Covered words are dim, closed-class leftovers are dim too (already decided), and
    # only the words the annotator actually has to rule on are lit and numbered.
    print(f"\n{dim('Reference words no span carries:')}")
    pos = {i: n for n, (i, _) in enumerate(missing, 1)}
    toks = words(item["reference"], item.get("lang"))
    sep = "" if _cjk(item.get("lang")) else " "
    print("  " + sep.join(f"{yellow(t)}{dim(f'[{pos[i]}]')}" if i in pos else dim(t)
                          for i, t in enumerate(toks)))
    # Each left-out word carries its own gloss, for the same reason the spans do: whether
    # a word is content depends on what it MEANS, and a bare German function word is
    # exactly where a reader without the language is stuck. 'wieder' -> "again" is
    # content; 'denn' -> "for" is a connector. Glossed in this reference's context at
    # pack build time; older packs have no glosses and simply print the words.
    if missing:
        gl = item.get("left_out_en") or {}
        if any(gl.get(w) for _, w in missing):
            pad = min(24, max(len(w) for _, w in missing))
            for n, (_, w) in enumerate(missing, 1):
                g = gl.get(w)
                print(f"  {bold(str(n) + ')')} {w:<{pad if g else 0}}"
                      + (f"   {dim('▸ ' + g)}" if g else ""))
        else:
            print("  " + "  ".join(f"{bold(str(n) + ')')} {w}"
                                   for n, (_, w) in enumerate(missing, 1)))
    elif closed:
        print(dim("  (nothing to rule on: every left-out word is closed class)"))
    else:
        print(dim("  (none: every word of the reference is carried by some span)"))
    if closed:
        print(dim(f"  counted as correctly left out, not asked (closed class):"
                  f"  {', '.join(w for _, w in closed)}"))


def annotate(item: Dict, ui: UI) -> object:
    spans = item.get("units", [])
    missing, closed = split_left_out(item)

    def ask_missed(u: UI, a: Dict) -> object:
        if not missing:
            return NA
        _show(u, item, missing, closed)
        return u.select("Which of the left-out words are CONTENT the pipeline should "
                        "have extracted?", len(missing),
                        "numbers of the MISSED content words; empty = none were missed; "
                        "':g' for what counts as content")

    def ask_ungrounded(u: UI, a: Dict) -> object:
        if not spans:
            return NA
        _show(u, item, missing, closed)
        return u.select("Which extracted spans are NOT GROUNDED in the reference?",
                        len(spans), "numbers of the UNGROUNDED spans; empty = all are "
                                    "grounded; 'a' = none of them is grounded")

    def ask_noncontent(u: UI, a: Dict) -> object:
        ung = set(a.get("ungrounded") or [])
        # Only grounded spans are eligible: a span that is not in the sentence cannot be
        # judged for whether it carries content, and asking both would deduct twice for
        # one bad span and put it in two failure rates.
        eligible = [i for i in range(len(spans)) if i not in ung]
        if not eligible:
            return NA
        _show(u, item, missing, closed)
        if ung:
            u.note(f"Spans you marked ungrounded are not in question here: "
                   f"{', '.join(str(i + 1) for i in sorted(ung))}.")
        return u.select("Of the remaining spans, which are NOT CONTENT UNITS (a bare "
                        "article or copula, a fragment carrying nothing)?", len(spans),
                        "numbers of the NON-CONTENT spans; empty = all carry content; "
                        "':g' for the rule")

    def ask_segmentation(u: UI, a: Dict) -> object:
        if not spans:
            return NA
        _show(u, item, missing, closed)
        return u.choice("Is the sentence carved at the right widths?", SEGMENTATION)

    res = ask_series(ui, [("missed", ask_missed), ("ungrounded", ask_ungrounded),
                          ("noncontent", ask_noncontent),
                          ("segmentation", ask_segmentation)])
    if res in (BACK, SKIP, QUIT):
        return res

    miss_idx = res.get("missed") or []
    ung_idx = sorted(set(res.get("ungrounded") or []))
    # An ungrounded span marked here too is counted once, as ungrounded.
    non_idx = sorted(set(res.get("noncontent") or []) - set(ung_idx))
    return {
        # Everything the report needs to rebuild every rate without re-deriving coverage:
        # the computed context, then the three marks.
        "n_words": len(words(item["reference"], item.get("lang"))),
        "n_spans": len(spans),
        "left_out": [w for _, w in left_out(item)],
        "judged": [w for _, w in missing],
        "closed_class": [w for _, w in closed],
        "missed": [missing[i][1] for i in miss_idx],
        "ungrounded": [spans[i]["unit_id"] for i in ung_idx],
        "noncontent": [spans[i]["unit_id"] for i in non_idx],
        # The penalty rating, DERIVED so it cannot disagree with its own parts. Note it
        # counts missed WORDS, so it grows with reference length; the three rates are the
        # length-independent numbers and are what belongs in the paper.
        "rating": -(len(miss_idx) + len(ung_idx) + len(non_idx)),
        # A judgement about the SET of spans, not about any one of them, so it is not a
        # deduction: a sentence can be carved oddly and still be fully grounded, fully
        # covered and free of empty spans.
        "segmentation": res.get("segmentation"),
    }


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

# Reference-length bins for the segmentation breakdown. Fixed rather than data-driven
# terciles so the rows mean the same thing across datasets and runs.
_LEN_BINS = ((6, "<=6 words"), (10, "7-10"), (14, "11-14"))


def _len_bin(n_words: int) -> str:
    for hi, label in _LEN_BINS:
        if n_words <= hi:
            return label
    return ">=15"


def summarize(items: List[Dict], responses: Dict[str, Dict]) -> Tuple[Dict, List[str]]:
    by_id = {it["item_id"]: it for it in items}
    c = Counter()
    n_refs = 0
    per_ref: List[float] = []
    ratings: List[int] = []
    seg: Counter = Counter()
    seg_by_len: Dict[str, Counter] = defaultdict(Counter)
    n_by_len: Counter = Counter()
    dens: Dict[str, List[float]] = defaultdict(list)

    for item_id, r in responses.items():
        if item_id not in by_id or r.get("rating") is None:
            continue
        n_refs += 1
        n_words = r.get("n_words", 0)
        n_left = len(r.get("left_out") or [])
        n_asked = len(r.get("judged") or [])
        fn = len(r.get("missed") or [])
        fp = len(r.get("ungrounded") or [])
        junk = len(r.get("noncontent") or [])
        c["words"] += n_words
        c["carried"] += n_words - n_left            # TP, computed not judged
        c["fn"] += fn
        c["asked"] += n_asked
        c["auto_tn"] += len(r.get("closed_class") or [])
        c["spans"] += r.get("n_spans", 0)
        c["ungrounded"] += fp
        c["noncontent"] += junk
        ratings.append(int(r["rating"]))
        if r.get("segmentation"):
            seg[r["segmentation"]] += 1
            seg_by_len[_len_bin(n_words)][r["segmentation"]] += 1
            n_by_len[_len_bin(n_words)] += 1
            if n_words:
                dens[r["segmentation"]].append(r.get("n_spans", 0) / n_words)
        denom = (n_words - n_left) + fn             # per-reference coverage
        if denom:
            per_ref.append(((n_words - n_left)) / denom)

    tp_w, fn = c["carried"], c["fn"]
    spans, ung, junk = c["spans"], c["ungrounded"], c["noncontent"]
    grounded = spans - ung
    good = grounded - junk                          # grounded AND a content unit
    macro = 100 * sum(per_ref) / len(per_ref) if per_ref else None
    mean_rating = sum(ratings) / len(ratings) if ratings else None

    out = {"n_references": n_refs, "n_words": c["words"], "n_spans": spans,
           "tp_words": tp_w, "fn_words": fn, "n_left_out_asked": c["asked"],
           "tn_closed_class": c["auto_tn"],
           "grounded_spans": grounded, "ungrounded_spans": ung,
           "content_spans": good, "noncontent_spans": junk,
           "groundedness": 100 * grounded / spans if spans else None,
           "contentfulness": 100 * good / grounded if grounded else None,
           "span_precision": 100 * good / spans if spans else None,
           "coverage_micro": 100 * tp_w / (tp_w + fn) if (tp_w + fn) else None,
           "coverage_macro": macro,
           "omission_purity": (100 * (c["asked"] - fn) / c["asked"]) if c["asked"] else None,
           "segmentation": dict(seg),
           "segmentation_by_length": {b: dict(v) for b, v in seg_by_len.items()},
           "spans_per_word_by_segmentation": {k: (sum(v) / len(v)) for k, v in dens.items() if v},
           "mean_rating": mean_rating,
           "clean_references": sum(1 for v in ratings if v == 0)}

    lines = [f"  {n_refs} references, {c['words']} reference words, {spans} extracted spans",
             "",
             "  GROUNDEDNESS: over extracted SPANS: is it really in the reference?",
             f"    grounded                                         {prop(grounded, spans)}",
             "",
             "  CONTENT: over GROUNDED spans: is it a unit worth probing?",
             f"    carries content                                  {prop(good, grounded)}",
             dim("    (asked only of grounded spans, so one bad span is never counted twice)"),
             "",
             "  SPAN PRECISION: grounded AND a content unit, over all spans",
             f"    usable spans                                     {prop(good, spans)}",
             "",
             "  COVERAGE: over reference CONTENT WORDS: did a span carry it?",
             f"    TP  carried by some span (computed, not judged)   {tp_w:>5}",
             f"    FN  left out, and it was content                  {fn:>5}",
             f"    coverage  TP/(TP+FN)                             {prop(tp_w, tp_w + fn)}"]
    if macro is not None:
        lines += [f"    mean over references                              {macro:5.1f}%",
                  dim("    (the macro mean; the micro rate above treats words as"),
                  dim("     independent, and words within a reference are not)")]
    lines += ["",
              dim("  Secondary, same marks, different denominator: the share of the"),
              dim("  extractor's OMISSIONS that were justified. Not coverage:"),
              f"    omission purity                                  "
              f"{prop(c['asked'] - fn, c['asked'])}",
              dim(f"    ({c['auto_tn']} further uncarried words were closed class and"),
              dim("     counted as rightly omitted without asking a human)")]
    if seg:
        n_seg = sum(seg.values())
        lines += ["", "  SEGMENTATION: over the whole reference, not a deduction"]
        lines += counts_table(seg, SEGMENTATION, n_seg)
        order = [lbl for _hi, lbl in _LEN_BINS] + [">=15"]
        rows = [(b, n_by_len[b]) for b in order if n_by_len[b]]
        if len(rows) > 1:
            lines += ["", "  By reference length"]
            lines.append("    " + f"{'words':<12}{'n':>4}"
                         + "".join(f"{k:>10}" for k, _ in SEGMENTATION))
            for b, n_b in rows:
                lines.append(f"    {b:<12}{n_b:>4}"
                             + "".join(f"{100 * seg_by_len[b].get(k, 0) / n_b:9.0f}%"
                                       for k, _ in SEGMENTATION))
        if dens:
            lines += ["", dim("  Spans per reference word, by label, a deterministic check"),
                      dim("  on the label: over-segmentation should show a HIGHER density"),
                      dim("  than 'about right', under-segmentation a lower one.")]
            for k, label in SEGMENTATION:
                v = dens.get(k) or []
                if v:
                    lines.append(f"    {label.split(':')[0].strip():<28}"
                                 f"{sum(v) / len(v):5.2f}   (n={len(v)})")
    if mean_rating is not None:
        lines += ["", "  Summary rating (derived from the marks above, not typed)",
                  f"    mean per reference                                {mean_rating:6.2f}",
                  f"    clean (rated 0)                                  "
                  f"{prop(out['clean_references'], n_refs)}",
                  dim("    -1 per ungrounded span, per non-content span and per missed"),
                  dim("     WORD, so it grows with reference length: the rates above are"),
                  dim("     the length-independent numbers and the comparable ones.")]
    return out, lines
