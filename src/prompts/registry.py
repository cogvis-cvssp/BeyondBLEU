from __future__ import annotations

# -----------------------------------------------------------------------------
# registry.py: language-keyed prompt management.
#
# Every QA-evaluation run needs a coherent SET of prompts in the target language: the
# unit extractor, the verb and participant passes, the unit->question generator, the
# repetition pass, the distractor writer and the MCQ answerer, plus the language's
# "not stated" sentinel. load_prompt_set(lang) resolves all of them at once, so callers
# never hand-wire individual prompt paths.
#
# The ambiguity gate is language-agnostic and loaded separately via load_aux_prompts().
# -----------------------------------------------------------------------------

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from utils_prompt import read_prompt  # type: ignore[import-not-found]

_PROMPTS_DIR = Path(__file__).resolve().parent
_AUX_DIR = _PROMPTS_DIR / "auxiliary"

# The "not stated" MCQ sentinel (option 5) per target language.
NOT_STATED = {"en": "not stated", "de": "nicht genannt", "fi": "ei mainittu",
              "fr": "non mentionné", "ru": "не указано", "sv": "inte angivet",
              "es": "no mencionado", "zh": "未提及", "ja": "言及なし",
              "ko": "언급되지 않음"}


@dataclass(frozen=True)
class PromptSet:
    """The full set of target-language prompts for one QA-evaluation run."""

    lang: str
    answerer: str          # answer an MCQ given a passage
    not_stated: str        # the option-5 sentinel string for this language
    # --- the content-unit scheme ------------------------------------------------
    # Surface spans, then one question set per span marked in place, then distractors
    # only for the questions that survive the screen.
    extract_units: str
    gen_qa_from_unit: str
    gen_distractors: str
    # A second, verb-only extraction call, unioned with extract_units. Separate rather
    # than folded in: the span prompt reaches noun and prepositional phrases well but
    # systematically drops the finite verb, and a verb rule inside it generalises into
    # "short words are units" and shatters the phrases it gets right.
    extract_verbs: str
    # A third extraction call, for the participants a phrase-oriented pass leaves out: who
    # acts and who is acted on, where the passage names them only by pronoun. Separate for
    # the same reason as the verb pass: the span prompt excludes pronouns, and lifting that
    # inside it trades phrase integrity for pronoun reach.
    extract_participants: str
    # The repetition pass: one call per unit over that unit's own candidate questions,
    # keeping the probes that differ and dropping rewordings. Scoped per unit because a
    # per-reference version has to track every candidate across all units in one verdict
    # list and empties about 17.6% of units outright.
    dedup_unit: str


def _resolve(kind: str, d: Path) -> Path:
    """The prompt file for `kind`. There is ONE prompt set, {kind}_multi.txt, used for
    every target language.

    A prompt that differs from the multi version only in the language of its worked
    examples already changes behaviour (a German-example and an English-example prompt,
    structurally identical, admitted 8.27 vs 9.70 questions per reference on the same
    60 German references), so one shared set keeps banks comparable across languages."""
    p = d / f"{kind}_multi.txt"
    if p.exists():
        return p
    raise FileNotFoundError(f"No prompt file for {kind!r}; expected {kind}_multi.txt in {d}")


def load_prompt_set(lang: str) -> PromptSet:
    """Load the prompt set for a target language.

    One set serves every language, so no language benefits from prompt tuning and banks
    are comparable across experiments. Adding a language is just registering its
    NOT_STATED sentinel."""
    if lang not in NOT_STATED:
        raise ValueError(f"No NOT_STATED sentinel registered for language {lang!r} "
                         f"(known: {sorted(NOT_STATED)}).")
    d = _PROMPTS_DIR
    return PromptSet(
        lang=lang,
        answerer=read_prompt(_resolve("answerer", d)),
        not_stated=NOT_STATED[lang],
        extract_units=read_prompt(_resolve("extract_units", d)),
        gen_qa_from_unit=read_prompt(_resolve("gen_qa_from_unit", d)),
        gen_distractors=read_prompt(_resolve("gen_distractors", d)),
        extract_verbs=read_prompt(_resolve("extract_verbs", d)),
        extract_participants=read_prompt(_resolve("extract_participants", d)),
        dedup_unit=read_prompt(_resolve("dedup_unit", d)),
    )


def unit_prompt_texts(prompts: PromptSet) -> Dict[str, str]:
    """The prompts the content-unit scheme needs, keyed by stage, as
    qa_generation.build_question_bank takes them."""
    return {"extract_units": prompts.extract_units,
            "gen_qa_from_unit": prompts.gen_qa_from_unit,
            "gen_distractors": prompts.gen_distractors,
            "extract_verbs": prompts.extract_verbs,
            "extract_participants": prompts.extract_participants,
            "dedup_unit": prompts.dedup_unit}


def load_aux_prompts() -> Dict[str, str]:
    """Load the language-agnostic QC-gate prompts (key: ambiguity)."""
    return {"ambiguity": read_prompt(_AUX_DIR / "ambiguity_prompt.txt")}
