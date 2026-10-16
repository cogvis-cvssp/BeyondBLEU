from __future__ import annotations

# -----------------------------------------------------------------------------
# wmt19_paraphrase.py: WMT19 en->de paraphrased references (Freitag et al. 2020).
#
# Six line-aligned human reference sets (ar, arp, wmtp, hqr, hqp, hqall) over the
# 1997 newstest2019 sentences. Every variant is a faithful human rendering of the
# SAME source, so CONTENT is fixed and only WORDING varies: the clean paraphrase-
# invariance test. Per sentence we dedup to the distinct renderings (typically 3-4).
# -----------------------------------------------------------------------------

from pathlib import Path
from typing import List, Optional

from base import BaseDataLoader, RenderingGroup  # type: ignore[import-not-found]

VARIANTS = ["ar", "arp", "wmtp", "hqr", "hqp", "hqall"]


def _normalize(s: str) -> str:
    """Undo CSV-style quoting seen in some .ref lines (\"...\"\"x\"\"...\")."""
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"' and '""' in s:
        s = s[1:-1].replace('""', '"')
    return s.strip()


class WMT19ParaphraseLoader(BaseDataLoader):
    name = "wmt19"
    label = "WMT19"
    language = "de"
    pair = "en-de"

    def __init__(self, data_root: Path, max_variants: int = 5, min_variants: int = 2):
        super().__init__(data_root)
        self.max_variants = max_variants
        self.min_variants = min_variants

    def load_groups(self, limit: Optional[int] = None, seed: int = 42) -> List[RenderingGroup]:
        cols = {v: (self.data_root / f"wmt19-ende-{v}.ref").read_text(encoding="utf-8").splitlines()
                for v in VARIANTS}
        n = min(len(c) for c in cols.values())
        groups: List[RenderingGroup] = []
        for i in range(n):
            variants = self.dedup_variants([_normalize(cols[v][i]) for v in VARIANTS],
                                           self.max_variants)
            if len(variants) >= self.min_variants:
                groups.append(RenderingGroup(gid=f"{self.name}:{i}", variants=variants,
                                             pair=self.pair, meta={"sid": i}))
        return self.subsample(groups, limit, seed)
