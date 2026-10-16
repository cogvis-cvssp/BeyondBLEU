from __future__ import annotations

# -----------------------------------------------------------------------------
# train_overlap.py: primitives for measuring how close a sentence (a test reference
# or a model output) is to the TRAINING targets.
#
# Motivation. BLEU-4 credits n-gram overlap with the reference. In a low-resource,
# narrow-domain corpus a model can earn that credit by reproducing training-set
# phrasing rather than by reading the visual input. To separate the two we need to
# know, per test segment, how close its reference already is to something the model
# saw in training, and, per prediction, how close the output is.
#
#   training_likeness   max fuzz.ratio of a sentence to any training target (0-100),
#                       the measure of Alkain et al. (2026), computed exactly.
#   normalise_for_fuzz  whitespace normalisation applied before that comparison.
#   tokenize            whitespace for German; per-character for Chinese, which is
#                       written unspaced (matching the 'zh' BLEU tokenizer's unit).
# -----------------------------------------------------------------------------

import re
from dataclasses import dataclass
from typing import List, Sequence


_WS_RE = re.compile(r"\s+")


def tokenize(text: str, lang: str) -> List[str]:
    """Token units matching the BLEU tokenizer for the language."""
    if lang == "zh":
        return [c for c in text.strip() if not c.isspace()]
    return text.strip().split()


@dataclass
class Likeness:
    """Training-likeness of one sentence: its closest training target under fuzz.ratio."""

    score: float
    index: int
    text: str


def normalise_for_fuzz(text: str, lang: str) -> str:
    """Whitespace normalisation required before any CHARACTER-level string comparison.

    fuzz.ratio counts characters, so whitespace is not free: the CSL-Daily decoders emit
    space-separated characters ('他 今 年 5 岁 。') while the corpus targets are written
    unspaced ('你们好！'). Comparing the two raw understates similarity badly and, measured
    on model OUTPUTS, flipped the sign of the whole result -- raw, CSL outputs looked LESS
    training-like than the references (36.8 vs 46.7); despaced they are MORE (53.6 vs
    46.7), which is the direction the source paper reports (51.4 vs 46.7).

    Only applied for languages written without word delimiters. For German, spaces are
    real token boundaries and stripping them would be wrong, so whitespace is merely
    collapsed.
    """
    if lang in ("zh", "ja", "ko"):
        return _WS_RE.sub("", text or "")
    return _WS_RE.sub(" ", (text or "")).strip()


def training_likeness(queries: Sequence[str], pool: Sequence[str],
                      exclude_self: bool = False, chunk: int = 256,
                      workers: int = -1) -> List[Likeness]:
    """Training-likeness as defined by Alkain et al. (2026, Sec. 3.1):

        training-likeness(s) = max_{t in T} fuzz.ratio(s, t)

    i.e. the maximum normalised indel (character-level) string similarity of `s` to any
    sentence of the training set, on a 0-100 scale where 100 is an exact match. This is
    a deliberately different lens from nn_bleu: fuzz.ratio is CHARACTER-level and
    order-sensitive over the whole string, so it does not need shared 4-grams to
    register similarity, and it degrades smoothly instead of collapsing to ~0 the way
    sentence-BLEU does on short segments.

    Computed EXACTLY (no shortlist) via rapidfuzz's vectorised cdist, chunked over
    queries so the score matrix never has to be held whole.

    REPRODUCTION NOTE. Our CSL-Daily test mean is 46.7, matching the 46.7 the paper
    reports. Phoenix-2014T comes out at 72.8 against their 78.2, while the exact-match
    share agrees (5.0% here vs their "around 5%"). Being a pure corpus statistic, this
    measure involves no model, so the gap can only come from which Phoenix text is fed
    in: casing, punctuation and release differ across the circulating versions (we get
    72.8 from the corpus CSVs and 73.6 from the SLRT pickles), and no other rapidfuzz
    scorer lands on 78.2 either (token_sort 74.2, partial 83.2, WRatio 87.6). Treat the
    two as consistent in direction and magnitude, not as a reproduction, and quote our
    own number for our own corpus copy.
    """
    import numpy as np
    from rapidfuzz import fuzz, process

    pool_list = list(pool)
    out: List[Likeness] = []
    if not pool_list:
        return [Likeness(0.0, -1, "") for _ in queries]
    for start in range(0, len(queries), chunk):
        qs = list(queries[start:start + chunk])
        scores = process.cdist(qs, pool_list, scorer=fuzz.ratio,
                               workers=workers, dtype=np.float32)
        if exclude_self:
            # Only meaningful when the query set is drawn from the pool: a sentence
            # would otherwise always retrieve itself at 100.
            for r, q in enumerate(qs):
                scores[r, [j for j, p in enumerate(pool_list) if p == q]] = -1.0
        idx = scores.argmax(axis=1)
        for r, j in enumerate(idx):
            s = float(scores[r, j])
            out.append(Likeness(max(s, 0.0), int(j), pool_list[int(j)]))
    return out

