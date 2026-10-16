from __future__ import annotations

# -----------------------------------------------------------------------------
# unit_pipeline.py: question generation from CONTENT UNITS.
#
# The scheme separates FINDING content from SAYING something about it, because doing
# both in one call fails two ways on telegraphic source text. Asked to decompose a
# sentence into self-contained propositions, the LLM degenerates to bare noun phrases
# ("im norden") that do not say what they are ABOUT, and the question generator then
# invents the missing binding, which the round-trip gate cannot catch since the same
# model reproduces the same misreading. And a single call carrying the question rules
# AND the four distractor constraints returns nothing at all on short formulaic
# sentences, rather than risk violating one.
#
#   A   extract_units      surface spans, verbatim, found by a category checklist but
#                          reported as a flat list in reading order (plus a verb pass
#                          and a participant pass, unioned in)
#   A   gen_qa_from_unit   each span is marked IN PLACE and the LLM asks what the
#                          sentence answers about THAT occurrence -> question + answer,
#                          over two temperature passes
#   A2  dedup_repeats      per UNIT, keep the probes that differ, drop rewordings
#   A1  screen             metalinguistic, closed-class, polar, answer-in-question (no LLM)
#   S   subsample          cap + round-robin diversity, only when a cap is asked for (no LLM)
#   B   gen_distractors    four distractors, for survivors only
#   B1  assemble + gates   round-trip, world-knowledge probe, ambiguity
#
# Repetition is removed by A2, which sees a unit's candidates together and can tell a
# reworded question from a different aspect of the same content. It deliberately does not
# judge across units: probing one fact at several granularities is wanted, and so are two
# items sharing an answer, which is how a translation that preserves part of a conjunction
# earns partial credit.
#
# Emits the same bank records as qa_generation.build_question_bank, so nothing
# downstream (answering, scoring, the human-evaluation harness) changes.
# -----------------------------------------------------------------------------

import json
import re
from typing import Dict, List, Optional, Tuple

import teacher_primitives as B  # type: ignore[import-not-found]
from teacher_primitives import (  # type: ignore[import-not-found]
    build_answer_input, norm, parse_choice, sha256_text, shuffle_content, stable_seed,
    valid_distractors,
)
from teacher_primitives import (  # type: ignore[import-not-found]
    extract_json, strip_code_fences,
)

# Two question-generation passes per unit: greedy, then a sampled recall pass at 0.9.
# 0.9 surfaces about 10% more candidates than 0.7, and the repetition pass prunes the
# larger pool, so it costs nothing in bank quality.
QPF_TEMPS = [0.0, 0.9]


def parse_json(raw) -> Optional[object]:
    """Best-effort JSON extraction that tolerates a None or empty LLM response
    (a failed or empty generation) instead of raising."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    return extract_json(strip_code_fences(raw))


def options_ambiguous(cache, model: str, reference: str, question: str,
                      content_opts: List[str], ambiguity_prompt: str) -> bool:
    payload = json.dumps({"passage": reference, "question": question, "answers": content_opts},
                         ensure_ascii=False)
    obj = parse_json(
        cache.call("wmt_qc_ambiguity", model, ambiguity_prompt, payload, max_tokens=512, temperature=0.0)
    )
    idxs = obj.get("correct") if isinstance(obj, dict) else (obj if isinstance(obj, list) else None)
    if not isinstance(idxs, list):
        return False
    valid = {i for i in idxs if isinstance(i, int) and 0 <= i < len(content_opts)}
    return len(valid) > 1

# Questions about WORDS AS WORDS. Deliberately does NOT match "in the sentence" /
# "mentioned": those are a framing tic on questions whose answer is real content
# ("Welcher Tag wird im Satz erwähnt? -> Samstag"), which a translation does preserve.
# Known limitation: the quoted-span alternative also matches between two ordinary
# apostrophes ("What's the man's name?"), so such English questions are screened out.
METALINGUISTIC = re.compile(
    r"\b(bedeutet|bedeutung|wort|wörter|worte|buchstabe|buchstaben|silbe|geschrieben"
    r"|welcher artikel|artikel steht"
    r"|mean|means|meaning|word|words|letter|letters|syllable|spelled|spelling)\b"
    r"|['\"„»›][^'\"“«‹]{1,20}['\"“«‹]",
    re.IGNORECASE)

# Answers that can never be content. NARROW by design: prepositions and adverbs are
# absent, because "über" (position), "noch" (still), "etwas" (somewhat), "bis" (range)
# and "teils" (partly) are all answerable content a translation must carry.
CLOSED_CLASS = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen",
    "es", "sich", "man", "ist", "sind", "war", "waren", "wird", "werden", "sein",
    "hat", "haben", "und", "oder", "dass",
    "the", "a", "an", "it", "is", "are", "was", "were", "be", "and", "or", "that",
}

# The same set for scripts without word spaces, held as MORPHEMES rather than words: an
# unsegmented answer is one whitespace token, so membership cannot be tested per word and
# is tested by tiling instead (see closed_class_only).
#
# NARROW on the same principle as the Latin set above, which admits articles, copulas,
# auxiliaries and conjunctions and deliberately excludes adverbs and prepositions because
# those carry answerable content. So, kept OUT on purpose:
#   不 / 没 / 没有   negation IS content (one of the scheme's nine categories)
#   这 / 那 / 这样    demonstratives distinguish this from that
#   就 也 还 都 很    adverbs, the analogue of the German "noch"/"teils" the Latin set spares
#   但 但是 虽然      contrastive conjunctions, which carry the concession
CLOSED_CLASS_CJK = {
    # structural particles
    "的", "地", "得", "之", "所",
    # aspect / modal particles
    "了", "着", "过", "吗", "呢", "吧", "啊", "呀",
    # copula and light verbs
    "是", "有", "在", "为",
    # coordinating conjunctions
    "和", "与", "及", "以及", "并", "并且", "或", "或者", "而", "而是", "跟",
    # structural markers (passive, disposal, comparative frame)
    "被", "把", "给",
    # Japanese particles / Korean markers, for ja and ko banks
    "は", "が", "を", "に", "で", "と", "も", "の", "へ", "や", "です", "ます",
    "은", "는", "이", "가", "을", "를", "에", "의", "와", "과", "도", "입니다",
}
_CJK_MAX = max(len(w) for w in CLOSED_CLASS_CJK)


def closed_class_only(answer: str) -> bool:
    """True when nothing in `answer` could be content a translation must carry.

    Space-delimited answers are tested per word against CLOSED_CLASS. An answer in a
    space-free script is instead TILED with CLOSED_CLASS_CJK, longest morpheme first: it
    is closed-class only if the whole string can be covered. "而是" tiles and is rejected;
    "裤子" tiles as nothing and is kept. "已经有" is NOT rejected: it needs 已经, an adverb
    the narrow policy keeps out, so only its 有 tiles and the answer survives. Tiling
    rather than membership is what makes the set usable here at all, since "而是" and
    "已经有" are each one whitespace token and would never equal a per-word entry."""
    if _SCRIPTIO_CONTINUA.search(answer):
        s = answer.strip(_PUNCT_CHARS + " ")
        if not s:
            return False
        i = 0
        while i < len(s):
            for k in range(min(_CJK_MAX, len(s) - i), 0, -1):
                if s[i:i + k] in CLOSED_CLASS_CJK:
                    i += k
                    break
            else:
                return False
        return True
    return all(w in CLOSED_CLASS for w in answer.split())


# ---------------------------------------------------------------------------
# A: units and their questions
# ---------------------------------------------------------------------------

def parse_units(raw) -> List[str]:
    """Flat inventory: {"units": ["span", ...]}, deduplicated, order preserved."""
    obj = parse_json(raw)
    d = obj.get("units") if isinstance(obj, dict) else (obj if isinstance(obj, list) else None)
    if isinstance(d, dict):                      # tolerate a category-keyed answer
        d = [s for v in d.values() if isinstance(v, list) for s in v]
    if not isinstance(d, list):
        return []
    out, seen = [], set()
    for s in d:
        if isinstance(s, str) and s.strip() and norm(s) not in seen:
            seen.add(norm(s))
            out.append(s.strip())
    return out


# Marks stripped from a unit before a tolerant retry. Includes the CJK forms, since a
# Chinese span comes back carrying "。" or "，" as often as a German one carries ".".
_PUNCT_CHARS = ".,;:!?()[]{}\"'\u201e\u201c\u201d\u00bb\u00ab\u203a\u2039\u2026-\u2013\u2014" \
               "\u3002\uff0c\u3001\uff01\uff1f\uff1b\uff1a\uff08\uff09" \
               "\u300c\u300d\u300e\u300f\u3008\u3009\u300a\u300b\u3010\u3011"

# Scripts written without word spaces. A reference in one of these is a SINGLE
# whitespace token, so word-index matching could never place a unit inside it: every
# span would come back position=None and be dropped by extract_units, silently leaving
# the reference unprobed. Such references are anchored by character offset instead
# (char_anchored, _locate_chars).
_SCRIPTIO_CONTINUA = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"      # CJK ideographs
    r"\u3040-\u309f\u30a0-\u30ff"                      # hiragana, katakana
    r"\uac00-\ud7af\u1100-\u11ff]")                    # hangul


def char_anchored(reference: str) -> bool:
    """True when a reference must be anchored by CHARACTER offset, not word index.

    Decided per reference rather than per unit so that one reference's units all live in
    the same coordinate space: `extract_units` measures its `covered` set in whatever
    space this returns, and mixing word indices with character offsets in one set would
    make containment tests meaningless. A mixed-script reference ("他去了 Berlin 。") is
    therefore character-anchored throughout, including its Latin spans.

    Space-delimited references never reach the character path, so their positions and
    marked passages (and, since `position` is part of the unit_gen_qa payload, their
    cached generations) do not depend on it."""
    return bool(_SCRIPTIO_CONTINUA.search(reference))


def _locate_chars(reference: str, unit: str) -> Tuple[Optional[int], str, str]:
    """locate_unit's character-offset path. Position is an offset in characters.

    Tolerance mirrors the word path's intent rather than its mechanism: an exact
    substring first, then the unit stripped of punctuation, then its longest prefix of at
    least two characters. Two, not four: a Chinese content word is routinely two
    characters ("四岁", "今年"), so a four-character floor would reject most of them."""
    u = unit.strip()
    if not u:
        return None, reference, unit
    for cand in (u, u.strip(_PUNCT_CHARS)):
        if cand and (i := reference.find(cand)) >= 0:
            surface = reference[i:i + len(cand)]
            return i, reference[:i] + "⟦" + surface + "⟧" + reference[i + len(cand):], surface
    stripped = u.strip(_PUNCT_CHARS)
    for k in range(len(stripped) - 1, 1, -1):          # longest prefix, floor of 2 chars
        i = reference.find(stripped[:k])
        if i >= 0:
            surface = reference[i:i + k]
            return i, reference[:i] + "⟦" + surface + "⟧" + reference[i + k:], surface
    return None, reference, unit


def locate_unit(reference: str, unit: str) -> Tuple[Optional[int], str, str]:
    """Locate `unit` in `reference`. Returns (position, marked passage, surface form).

    The surface form is taken FROM THE REFERENCE, not from the model: the extractor is
    told to copy spans verbatim and mostly does, but it still slips ('mäßiger wind' came
    back as 'mäßigiger wind'), and a misspelled span would then be shown to an annotator
    and marked at a position whose words disagree with it. Reading the span back out of
    the sentence makes 'verbatim' true by construction.

    Matching is exact on case-folded tokens, then tolerant of a mangled token (shared
    four-character prefix) so a slip is repaired rather than dropped. A span that cannot
    be aligned at all reports None and is dropped by the caller."""
    if char_anchored(reference):        # no word spaces to index: offsets in characters
        return _locate_chars(reference, unit)

    toks, want = reference.split(), unit.split()
    if not toks or not want:
        return None, reference, unit

    def n(t: str) -> str:
        return norm(t).strip(".,;:!?()\"'„“")

    lo, wl = [n(t) for t in toks], [n(w) for w in want]

    def like(a: str, b: str) -> bool:
        return a == b or (len(a) >= 4 and len(b) >= 4 and a[:4] == b[:4])

    for tolerant in (False, True):                 # exact first, then per-token tolerant
        for i in range(len(toks) - len(want) + 1):
            window = lo[i:i + len(want)]
            if window == wl or (tolerant and all(like(a, b) for a, b in zip(window, wl))):
                return i, _mark(toks, i, len(want)), " ".join(toks[i:i + len(want)])
    for i, t in enumerate(lo):                     # last resort: the first word alone
        if wl[0] and like(t, wl[0]):
            return i, _mark(toks, i, 1), toks[i]
    return None, reference, unit


def _mark(toks: List[str], i: int, n: int) -> str:
    out = list(toks)
    out[i] = "⟦" + out[i]
    out[i + n - 1] = out[i + n - 1] + "⟧"
    return " ".join(out)


# Tense-bearing verbs, dropped when the verb pass returns one alone. The pass is told
# to prefer the meaning-bearing verb, and mostly does, but on a copular clause ("in der
# südhälfte ist es teils wolkig") there IS no other verb and it returns the copula. That
# is not content (spaCy tags it AUX, and screen() would reject its questions as
# closed-class anyway), so filtering here keeps it out of the span inventory rather than letting it
# consume a subsampling slot.
COPULA_ONLY = {
    "ist", "sind", "war", "waren", "bin", "bist", "seid", "sei", "wäre",
    "wird", "werden", "wurde", "wurden", "hat", "haben", "hatte", "hatten",
    "is", "are", "was", "were", "am", "be", "been", "will", "has", "have", "had",
}


def extract_units(cache, model: str, reference: str, extract_prompt: str,
                  verb_prompt: Optional[str] = None,
                  participant_prompt: Optional[str] = None) -> List[Dict]:
    """Surface spans for one reference: a phrase pass, optionally unioned with a verb pass.

    The phrase pass reaches noun and prepositional phrases well (NOUN 95.7%, ADJ 96.7%,
    NUM/PROPN 100% over 40 Phoenix references) but drops the finite verb (52%): in
    verb-final German the verb sits outside the phrase it governs, so the rule that keeps
    a phrase together never reaches it, and the extractor fills its list with the noun
    phrases instead. Adding a verb rule to the span prompt generalises into "short words
    are units" and shatters the phrases it gets right, so the verb is asked for
    separately and merged here. A verb already inside some span is not added twice; the
    union only fills gaps.

    The participant pass does the same for pronouns. The span prompt excludes them, which
    holds for weather text and fails for dialogue: reversing "I told you" into "you told
    me" keeps every noun and loses the sentence. Lifting the ban inside the span prompt
    trades phrase integrity for pronoun reach (pronoun reach 45.6/60.0/72.2% at the cost
    of 8.3/17.5/20.8% of OpusParcus-en references losing a phrase, with mean words per
    unit falling 1.61 -> 1.48). Asked separately it costs the phrase pass nothing,
    because this union only fills gaps."""
    user = json.dumps({"passage": reference}, ensure_ascii=False)
    spans = parse_units(cache.call("unit_extract", model, extract_prompt, user,
                                   max_tokens=B.GEN_MAX_TOKENS, temperature=0.0))
    if not spans:                                     # the pipeline's tau=0.7 retry
        spans = parse_units(cache.call("unit_extract", model, extract_prompt, user,
                                       max_tokens=B.GEN_MAX_TOKENS, temperature=0.7))
    units: List[Dict] = []
    covered: set = set()
    # `covered` and the final sort must be measured in the same space locate_unit used,
    # or a character offset would be compared against a word index.
    _chars = char_anchored(reference)
    span = (lambda s: len(s)) if _chars else (lambda s: len(s.split()))
    for s in spans:
        pos, marked, surface = locate_unit(reference, s)
        if pos is None:                               # not in the sentence: unusable anchor
            continue
        units.append({"unit": surface, "position": pos, "marked": marked})
        covered |= set(range(pos, pos + span(surface)))

    if verb_prompt:
        verbs = parse_units(cache.call("verb_extract", model, verb_prompt, user,
                                       max_tokens=B.GEN_MAX_TOKENS, temperature=0.0))
        for v in verbs:
            if norm(v) in COPULA_ONLY:
                continue
            pos, marked, surface = locate_unit(reference, v)
            if pos is None or pos in covered:         # hallucinated, or already in a span
                continue
            if norm(surface) in COPULA_ONLY:          # the locator repaired it into one
                continue
            units.append({"unit": surface, "position": pos, "marked": marked})
            covered.add(pos)

    if participant_prompt:
        # Participants are added even where the phrase pass already covered them: "wait for
        # you" and "you" are both salient and probe different things (what was promised vs
        # to whom), exactly as "on the mountains"/"mountains" do. Only exact duplicates
        # are skipped here, not containment, unlike the verb pass, where a verb inside a
        # span is the same content twice.
        parts = parse_units(cache.call("participant_extract", model, participant_prompt, user,
                                       max_tokens=B.GEN_MAX_TOKENS, temperature=0.0))
        have = {(u["position"], norm(u["unit"])) for u in units}
        for p in parts:
            pos, marked, surface = locate_unit(reference, p)
            if pos is None or (pos, norm(surface)) in have:
                continue
            units.append({"unit": surface, "position": pos, "marked": marked})
            have.add((pos, norm(surface)))
    units.sort(key=lambda u: (u["position"], -span(u["unit"])))
    return units


def generate_qa(cache, model: str, reference: str, units: List[Dict],
                gen_prompt: str) -> List[Dict]:
    """Questions for every unit, pooled over the temperature passes.

    The reference-wide dedup key is (question, answer), not the question alone. Keying on
    the question text alone would STARVE units (a later unit whose only question happens
    to be worded like an earlier unit's would lose it and end up unprobed) and would
    delete a useful case: one question the passage answers more than once ("Wo regnet
    es?" over "im süden und osten"), which as two items lets a translation preserving only
    one location score 1 of 2 instead of all-or-nothing.
    """
    out, seen = [], set()
    for u in units:
        payload = json.dumps({"passage": reference, "marked_passage": u["marked"],
                              "unit": u["unit"], "position": u["position"]}, ensure_ascii=False)
        for temp in QPF_TEMPS:
            obj = parse_json(cache.call("unit_gen_qa", model, gen_prompt, payload,
                                        max_tokens=B.GEN_MAX_TOKENS, temperature=temp))
            qs = obj.get("questions") if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
            if not isinstance(qs, list):
                continue
            for q in qs:
                if not (isinstance(q, dict) and isinstance(q.get("question"), str)
                        and isinstance(q.get("correct_answer"), str)):
                    continue
                kq, ka = norm(q["question"]), norm(q["correct_answer"])
                if not kq or not ka or (kq, ka) in seen:
                    continue
                seen.add((kq, ka))
                out.append({"question": q["question"].strip(),
                            "correct_answer": q["correct_answer"].strip(),
                            "unit": u["unit"], "unit_position": u["position"]})
    return out


def dedup_repeats(cache, model: str, reference: str, qas: List[Dict],
                  prompt: str) -> List[Dict]:
    """Drop rewordings, keep distinct probes. One call per UNIT, over that unit's own
    candidates only.

    Scoped per unit deliberately. A per-reference version, given every candidate at once
    and asked for a per-item verdict, empties about 17.6% of units outright (including
    units whose candidates probe genuinely different aspects) because the bookkeeping
    swamps the judgement. Per unit the choice is small, and the contract is that at least
    one candidate survives: an empty or unparseable reply restores the greedy (t=0.0)
    candidate rather than leaving the unit unprobed.

    Cross-unit repetition is deliberately NOT judged here: two units probing the same
    content at different granularity ('schnee', 'gefrierender regen', 'schnee oder
    gefrierender regen') are wanted, and the (question, answer) key already removes exact
    duplicates.
    """
    by_unit: Dict[str, List[Dict]] = {}
    for q in qas:
        by_unit.setdefault(q["unit"], []).append(q)
    kept: List[Dict] = []
    for unit, group in by_unit.items():
        if len(group) == 1:                       # nothing to choose between
            kept.extend(group)
            continue
        payload = json.dumps({"passage": reference, "unit": unit,
                              "candidates": [{"i": i, "question": q["question"],
                                              "answer": q["correct_answer"]}
                                             for i, q in enumerate(group)]}, ensure_ascii=False)
        obj = parse_json(cache.call("unit_dedup", model, prompt, payload,
                                    max_tokens=B.GEN_MAX_TOKENS, temperature=0.0))
        idx = obj.get("keep") if isinstance(obj, dict) else None
        keep = ({i for i in idx if isinstance(i, int) and 0 <= i < len(group)}
                if isinstance(idx, list) else set())
        if not keep:
            keep = {0}
        kept.extend(group[i] for i in sorted(keep))
    return kept


# ---------------------------------------------------------------------------
# A1 / A2: screening
# ---------------------------------------------------------------------------

# Answers that make an item polar. The generation prompt forbids yes/no questions and the
# LLM sometimes writes them anyway, so the rule is enforced here.
POLAR_ANSWERS = {"ja", "nein", "doch", "yes", "no"}


def screen(qa: Dict) -> Optional[str]:
    """Deterministic screen. Returns a rejection reason, or None to keep.

    The last two checks enforce rules the generation prompt states but the LLM sometimes
    breaks: a polar answer, and an answer given away verbatim in its own question. The
    repetition pass does not cover them, since it judges repetition only.

    Known limitation: answer_in_question is a plain substring test on the normalised
    strings, so a short answer that occurs inside a longer question word also rejects.
    """
    if METALINGUISTIC.search(qa["question"]):
        return "metalinguistic"
    answer = norm(qa["correct_answer"])
    if closed_class_only(answer):
        return "closed_class_answer"
    if answer in POLAR_ANSWERS:
        return "polar_answer"
    if answer and answer in norm(qa["question"]):
        return "answer_in_question"
    return None


# ---------------------------------------------------------------------------
# S: subsampling
# ---------------------------------------------------------------------------

def _tokens(s: str) -> set:
    """Content tokens. The floor is 2 characters, not 3: the interrogatives (wo, wie,
    who, how) are the most discriminative token in a question, and a 3-character floor
    deletes them, which makes "Wo wird der Wind schwächer?" look like a paraphrase of
    "Wann wird der Wind schwächer?"."""
    return {t for t in re.findall(r"\w+", norm(s)) if len(t) > 1}


def subsample(qas: List[Dict], cap: int, sim_threshold: float = 0.7,
              answer_scope: str = "ref") -> List[Dict]:
    """Diversity-greedy selection, deterministic and LLM-free.

    Round-robins over the SOURCE UNITS in sentence order so one rich unit cannot
    dominate a reference's question set, and within a unit prefers the question whose
    answer adds content not yet covered. Drops a candidate whose answer duplicates a
    kept one, or whose question is >= sim_threshold similar to a kept one AND whose
    answer overlaps it (the paraphrase case exact-match dedup misses). Both conjuncts
    are needed: without the answer test, two questions differing only in their
    wh-word read as duplicates of each other.

    answer_scope controls how far the duplicate-answer rule reaches:
      'none'  no duplicate-answer rule at all (what generate_bank_units passes by
              default): cap and round-robin diversity only. Repetition is handled
              upstream by dedup_repeats, which can tell a reworded question from a
              different aspect; this rule cannot, and deleting every same-answer item
              removes the multi-aspect and partial-credit probes.
      'ref'   an answer may be the gold of at most one item per REFERENCE.
              Each piece of content is probed once, so no content is double-weighted
              when a candidate translation drops it.
      'unit'  the answer must be unique only among items anchored on the SAME unit.
              An adverbial unit ('wieder', 'noch') otherwise consumes the answer slot
              of the content phrase beside it, evicting the better-anchored question;
              this admits both. One reference can then carry two items with the same
              gold answer, which weights that content twice."""
    if answer_scope not in ("none", "ref", "unit"):
        raise ValueError(f"answer_scope must be 'none', 'ref' or 'unit', got {answer_scope!r}")
    by_unit: Dict[str, List[Dict]] = {}
    for q in qas:
        by_unit.setdefault(q["unit"], []).append(q)
    order = sorted(by_unit, key=lambda u: (by_unit[u][0]["unit_position"], u))

    kept: List[Dict] = []
    covered, kept_answers = set(), set()
    seen_by_unit: Dict[str, set] = {}
    kept_q: List[set] = []
    kept_a: List[set] = []
    while len(kept) < cap and any(by_unit[u] for u in order):
        for u in order:
            if len(kept) >= cap:
                break
            pool = by_unit.get(u) or []
            if not pool:
                continue
            pool.sort(key=lambda q: (-len(_tokens(q["correct_answer"]) - covered),
                                     len(q["question"])))
            cand = pool.pop(0)
            ka, qt, at = norm(cand["correct_answer"]), _tokens(cand["question"]), \
                _tokens(cand["correct_answer"])
            if answer_scope != "none":
                seen = (kept_answers if answer_scope == "ref"
                        else seen_by_unit.setdefault(u, set()))
                if ka in seen:
                    continue
            sim = asim = 0.0
            for k, a in zip(kept_q, kept_a):
                s = len(qt & k) / max(1, len(qt | k))
                if s > sim:
                    sim, asim = s, len(at & a) / max(1, len(at | a))
            if sim >= sim_threshold and asim > 0.3:
                continue
            kept.append(cand)
            kept_answers.add(ka)
            seen_by_unit.setdefault(u, set()).add(ka)
            kept_q.append(qt)
            kept_a.append(at)
            covered |= at
    return kept


# ---------------------------------------------------------------------------
# B: distractors, assembly and the gates
# ---------------------------------------------------------------------------

def generate_distractors(cache, model: str, reference: str, qa: Dict,
                         prompt: str) -> Optional[List[str]]:
    payload = json.dumps({"passage": reference, "question": qa["question"],
                          "correct_answer": qa["correct_answer"]}, ensure_ascii=False)
    obj = parse_json(cache.call("unit_distractors", model, prompt, payload,
                                max_tokens=B.GEN_MAX_TOKENS))
    ds = obj.get("distractors") if isinstance(obj, dict) else (obj if isinstance(obj, list) else None)
    if not isinstance(ds, list):
        return None
    # Known limitation: a reply with more than four distractors is truncated to the
    # first four without notice, rather than rejected.
    ds = [d.strip() for d in ds if isinstance(d, str) and d.strip()][:4]
    ok, _ = valid_distractors(qa["correct_answer"], ds)
    return ds if ok else None


def generate_bank_units(cache, model: str, seg: Dict, n_questions: int,
                        prompts: Dict[str, str], answer_prompt: str, n_options: int,
                        not_stated: str, world_knowledge_probe: bool, ambiguity_gate: bool,
                        ambiguity_prompt: str,
                        answer_scope: str = "none") -> Tuple[List[Dict], int]:
    """Run one segment through the whole scheme.

    Returns (records that passed every gate, number of questions generated)."""
    reference = seg["reference"]
    units = extract_units(cache, model, reference, prompts["extract_units"],
                          prompts["extract_verbs"], prompts["extract_participants"])
    qas = generate_qa(cache, model, reference, units, prompts["gen_qa_from_unit"])
    n_generated = len(qas)
    qas = dedup_repeats(cache, model, reference, qas, prompts["dedup_unit"])

    screened = [q for q in qas if screen(q) is None]

    # n_questions <= 0 means UNCAPPED, which is the default. Scores are aggregated over
    # items globally, so a reference contributes in proportion to the content it carries
    # and there is no correctness reason to bound it; a cap only bounds cost. When one is
    # requested, subsample still round-robins over units so a rich unit cannot crowd out
    # its neighbours, and its duplicate-answer rule is left off (answer_scope='none'):
    # repetition is dedup_repeats' job, and that rule would delete the same-answer probes
    # this scheme exists to keep.
    selected = subsample(screened, n_questions,
                         answer_scope=answer_scope) if n_questions > 0 else screened

    admitted: List[Dict] = []
    for q in selected:
        ds = generate_distractors(cache, model, reference, q, prompts["gen_distractors"])
        if not ds:
            continue
        correct = q["correct_answer"]
        seed = stable_seed(seg["seg_id"], q["question"], correct)
        shuffled5, gold_index, _ = shuffle_content(correct, ds, seed)
        options6 = shuffled5 + [not_stated]

        rt = parse_choice(cache.call("unit_qc_roundtrip", model, answer_prompt,
                                     build_answer_input(reference, q["question"], options6)),
                          n_options)
        if rt != gold_index:
            continue
        if world_knowledge_probe:
            probe = parse_choice(cache.call("unit_qc_probe", model, answer_prompt,
                                            build_answer_input("", q["question"], options6)),
                                 n_options)
            if probe == gold_index:
                continue
        if ambiguity_gate and options_ambiguous(cache, model, reference, q["question"],
                                                shuffled5, ambiguity_prompt):
            continue
        admitted.append({
            "qid": sha256_text("␟".join([seg["seg_id"], q["question"], correct]))[:16],
            "seg_id": seg["seg_id"], "set": seg["set"], "pair": seg["pair"],
            "line": seg["line"], "reference": reference, "source": seg["source"],
            "question": q["question"], "correct_answer": correct,
            "options": options6, "gold_index": gold_index,
        })
    return admitted, n_generated
