from __future__ import annotations

# -----------------------------------------------------------------------------
# opusparcus.py: OPUS-Parcus (GEM) graded paraphrase pairs.
#
# Each pair carries a HUMAN annot_score in [1,4] (4 = clean paraphrase, 1 = not a
# paraphrase) from the colloquial OpenSubtitles domain, across six languages
# (en, de, fi, fr, ru, sv). For each pair: reference = sent1, candidate = sent2.
# The experiment asks whether the QA metric tracks annot_score better than BLEU-4.
# -----------------------------------------------------------------------------

import json
import random
from pathlib import Path
from typing import List, Optional

from base import BaseDataLoader, ScoredPair  # type: ignore[import-not-found]

LANGUAGES = ["en", "de", "fi", "fr", "ru", "sv"]


class OpusparcusLoader(BaseDataLoader):
    name = "opusparcus"

    def __init__(self, data_root: Path, lang: str = "en",
                 splits: Optional[List[str]] = None):
        super().__init__(data_root)
        if lang not in LANGUAGES:
            raise ValueError(f"OPUS-Parcus lang {lang!r} not in {LANGUAGES}")
        self.language = lang
        self.pair = lang
        self.label = lang
        self.splits = splits or ["validation", "test"]

    def load_pairs(self, limit: Optional[int] = None, seed: int = 42) -> List[ScoredPair]:
        rows = []
        for split in self.splits:
            fp = self.data_root / f"{self.language}.{split}.jsonl"
            rows += [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows
                if r.get("sent1", "").strip() and r.get("sent2", "").strip()]
        if limit and limit < len(rows):
            rows = random.Random(seed).sample(rows, limit)
        return [ScoredPair(pid=r["gem_id"], reference=r["sent1"].strip(),
                           candidate=r["sent2"].strip(), score=float(r["annot_score"]),
                           lang=self.language, meta={"orig_id": r.get("orig_id")})
                for r in rows]
