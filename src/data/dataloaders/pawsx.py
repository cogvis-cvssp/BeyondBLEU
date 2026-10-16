from __future__ import annotations

# -----------------------------------------------------------------------------
# pawsx.py: PAWS-X meaning-flip pairs (input word-perturbation robustness).
#
# PAWS-X pairs are adversarially constructed to hold surface overlap HIGH in both
# classes; only the MEANING differs: label=1 true paraphrases, label=0 pairs whose
# meaning was flipped by word scrambling / argument swaps ("A is a tributary of B"
# vs "B is a tributary of A"). n-gram overlap is near-useless by construction, so
# the task isolates a metric's MEANING sensitivity. reference = sentence1,
# candidate = sentence2, score = binary label. 7 languages (en/de/fr/es/zh/ja/ko).
# -----------------------------------------------------------------------------

from pathlib import Path
from typing import List, Optional

import pandas as pd

from base import BaseDataLoader, ScoredPair  # type: ignore[import-not-found]

LANGUAGES = ["en", "de", "fr", "es", "zh", "ja", "ko"]


class PawsxLoader(BaseDataLoader):
    name = "pawsx"

    def __init__(self, data_root: Path, lang: str = "de", split: str = "test"):
        # data_root is the paws-x parent; per-language pairs live at data_root/<lang>.
        super().__init__(data_root)
        if lang not in LANGUAGES:
            raise ValueError(f"PAWS-X lang {lang!r} not in {LANGUAGES}")
        self.language = lang
        self.pair = lang
        self.label = lang
        self.split = split
        self.pairs_dir = self.data_root / lang

    def load_pairs(self, limit: Optional[int] = None, seed: int = 42) -> List[ScoredPair]:
        df = pd.read_parquet(self.pairs_dir / f"{self.split}.parquet")
        df = df[(df.sentence1.astype(str).str.strip() != "")
                & (df.sentence2.astype(str).str.strip() != "")]
        rows = df.to_dict("records")
        if limit and limit < len(rows):
            import random
            rows = random.Random(seed).sample(rows, limit)
        return [ScoredPair(pid=str(r["id"]), reference=str(r["sentence1"]).strip(),
                           candidate=str(r["sentence2"]).strip(), score=float(r["label"]),
                           lang=self.language, meta={"label": int(r["label"])})
                for r in rows]
