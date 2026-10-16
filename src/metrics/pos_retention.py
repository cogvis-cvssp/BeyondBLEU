from __future__ import annotations

# -----------------------------------------------------------------------------
# pos_retention.py: part-of-speech-resolved content retention under input
# distortion.
#
# For each condition we ask, per POS category, how much of the REFERENCE'S content
# of that type the decoded prediction still recovers (lemma recall). Retention =
# recall(condition)/recall(baseline). This makes the grounding story granular and
# comparable across models: content POS (NOUN/PROPN/NUM/VERB) that the visual
# signal carries should drop under distortion, while function/template POS
# (DET/ADP/AUX) that the language prior supplies should survive.
#
# Uses spaCy (German `de_dep_news_trf` by default) for lemma+POS; tagging is cached
# by sentence text so shared/identical predictions across conditions are tagged once.
# No LLM / vLLM needed. spaCy is imported lazily (it is heavy), so only the POS
# experiments pay for it.
# -----------------------------------------------------------------------------

import json
from pathlib import Path
from typing import Dict, List, Optional, Set

# Reported POS categories, grouped for the content-vs-function summary.
# PRON counts as CONTENT: a pronoun names a referent the signer must actually have
# expressed (SLT pronouns are pointing signs), so unlike the ADP/DET/AUX scaffolding
# a language prior cannot supply the right one for free. visualization/metric_attribution.py
# reuses this list for the content|function split.
CONTENT_POS = ["NOUN", "PROPN", "VERB", "ADJ", "NUM", "ADV", "PRON"]
FUNCTION_POS = ["ADP", "DET", "AUX", "CCONJ", "SCONJ", "PART"]


class PosTagger:
    """Lemma+POS tagger with an on-disk cache keyed by sentence text."""

    def __init__(self, model: str = "de_dep_news_trf", cache_path: Optional[Path] = None):
        import spacy  # lazy
        # Keep the tagger/morphologizer + lemmatizer; drop parser + NER for speed.
        self.nlp = spacy.load(model, disable=["parser", "ner"])
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: Dict[str, Dict[str, List[str]]] = {}
        if self.cache_path and self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    @staticmethod
    def _doc_tokens(doc) -> List[List[str]]:
        """Ordered [[lemma, POS], ...] for a spaCy doc (skip punct/space)."""
        return [[(t.lemma_ or t.text).lower(), t.pos_]
                for t in doc if not (t.is_space or t.is_punct)]

    def tag_tokens(self, text: str) -> List[tuple]:
        """Ordered list of (lemma, POS) for one sentence (cached)."""
        key = text.strip()
        toks = self._cache.get(key)
        if toks is None:
            toks = self._doc_tokens(self.nlp(key))
            self._cache[key] = toks
        return [(t[0], t[1]) for t in toks]

    def tag(self, text: str) -> Dict[str, Set[str]]:
        """{POS: set(lemmas)} for one sentence (derived from the ordered tokens)."""
        by_pos: Dict[str, Set[str]] = {}
        for lemma, pos in self.tag_tokens(text):
            by_pos.setdefault(pos, set()).add(lemma)
        return by_pos

    def tag_many(self, texts: List[str], batch_size: int = 64) -> None:
        """Pre-tag (and cache) any texts not already cached, using nlp.pipe."""
        todo = [t.strip() for t in texts if t.strip() and t.strip() not in self._cache]
        todo = list(dict.fromkeys(todo))  # dedupe, keep order
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            for key, doc in zip(batch, self.nlp.pipe(batch, batch_size=batch_size)):
                self._cache[key] = self._doc_tokens(doc)

    def save(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")

