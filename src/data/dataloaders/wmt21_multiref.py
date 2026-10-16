from __future__ import annotations

# -----------------------------------------------------------------------------
# wmt21_multiref.py: WMT21 newstest2021 en->de independent references.
#
# References A/C/D are three independent human translations of each source segment;
# ref-B text is recovered from the raw MQM file where the segment was rated. Together
# they form groups of independent renderings of one source (content fixed, wording
# varies) for the paraphrase-invariance suite. Keep segments with >=3 distinct variants.
# -----------------------------------------------------------------------------

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from base import BaseDataLoader, RenderingGroup  # type: ignore[import-not-found]

_REF_FILES = {"A": "newstest2021.en-de.ref-A.de",
              "C": "newstest2021.en-de.ref-C.de",
              "D": "newstest2021.en-de.ref-D.de"}
_MQM_TSV = "human_judgments/mqm/mqm_newstest2021_ende.tsv"


def _parse_mqm_raw(path: Path) -> Dict[Tuple[str, int], str]:
    """(normalized system, seg_id) -> target text. Stitches rows broken by embedded
    newlines. Normalizes 'hyp.X' -> 'X' and 'ref.X' -> 'ref-X'."""
    lines = path.read_text(encoding="utf-8").split("\n")
    out: Dict[Tuple[str, int], str] = {}
    buf = ""
    for ln in lines[1:]:
        buf = ln if not buf else buf + " " + ln
        p = buf.split("\t")
        if len(p) == 10 and p[3].isdigit():
            system = p[0]
            if system.startswith("hyp."):
                system = system[4:]
            elif system.startswith("ref."):
                system = "ref-" + system[4:]
            out.setdefault((system, int(p[3])), " ".join(p[6].split()))
            buf = ""
        elif len(p) > 10:
            buf = ""
    return out


class WMT21MultiRefLoader(BaseDataLoader):
    name = "wmt21"
    label = "WMT21"
    language = "de"
    pair = "en-de"

    def __init__(self, data_root: Path, min_variants: int = 3):
        super().__init__(data_root)
        self.min_variants = min_variants

    def _read_ref(self, fname: str) -> List[str]:
        return (self.data_root / "references" / "en-de" / fname).read_text(
            encoding="utf-8").splitlines()

    def load_groups(self, limit: Optional[int] = None, seed: int = 42) -> List[RenderingGroup]:
        refA = self._read_ref(_REF_FILES["A"])
        refC = self._read_ref(_REF_FILES["C"])
        refD = self._read_ref(_REF_FILES["D"])
        raw = _parse_mqm_raw(self.data_root / _MQM_TSV)
        groups: List[RenderingGroup] = []
        for i in range(len(refA)):
            cand = [refA[i], refC[i], refD[i]]
            b = raw.get(("ref-B", i + 1))
            if b:
                cand.append(b)
            variants = self.dedup_variants(cand)
            if len(variants) >= self.min_variants:
                groups.append(RenderingGroup(gid=f"{self.name}:{i+1}", variants=variants,
                                             pair=self.pair, meta={"seg": i + 1}))
        return self.subsample(groups, limit, seed)
