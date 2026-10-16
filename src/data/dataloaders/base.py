from __future__ import annotations

# -----------------------------------------------------------------------------
# base.py: the base class every dataset loader inherits from.
#
# A loader turns raw dataset files into a list of RenderingGroup: a set of
# EQUIVALENT renderings (human paraphrases or independent references) of one
# source item. This is exactly the unit the paraphrase-invariance experiment
# consumes: within-group renderings are equivalent, cross-group renderings are
# the discrimination floor.
#
# Subclasses implement load_groups(); shared normalisation / dedup / deterministic
# subsampling helpers live here so every loader behaves identically.
# -----------------------------------------------------------------------------

import random
from abc import ABC
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class RenderingGroup:
    """A set of equivalent target-language renderings of one source item.

    gid       stable unique id (e.g. 'wmt19:42').
    variants  distinct renderings (deduped, non-empty), in a stable order.
    pair      language pair, e.g. 'en-de'.
    meta      optional extra fields (source text, per-variant provenance, ...).
    """

    gid: str
    variants: List[str]
    pair: str = "en-de"
    meta: Dict = field(default_factory=dict)


@dataclass
class ScoredPair:
    """A (reference, candidate) pair carrying a graded HUMAN quality score.

    pid        stable unique id.
    reference  the reference sentence (questions are generated from this).
    candidate  the candidate paraphrase/translation (questions are answered from this).
    score      human quality/adequacy score (e.g. OPUS-Parcus annot_score in [1,4]).
    lang       language code of the pair.
    meta       optional extra fields.
    """

    pid: str
    reference: str
    candidate: str
    score: float
    lang: str = "en"
    meta: Dict = field(default_factory=dict)


class BaseDataLoader(ABC):
    """Base class for all dataset loaders.

    Attributes:
      name      short dataset id used for output labels and file names ('wmt19').
      label     human-readable label for tables ('WMT19').
      language  target language code driving prompt selection ('de', 'en', ...).
      pair      default language pair for the dataset.
    """

    name: str = "base"
    label: str = "Base"
    language: str = "en"
    pair: str = "en-de"

    def __init__(self, data_root: Path):
        self.data_root = Path(data_root)

    def load_groups(self, limit: Optional[int] = None, seed: int = 42) -> List[RenderingGroup]:
        """Return the dataset's rendering groups (equivalent renderings of one source).
        Implemented by paraphrase-invariance datasets. `limit` deterministically
        subsamples groups."""
        raise NotImplementedError(f"{type(self).__name__} does not provide rendering groups.")

    def load_pairs(self, limit: Optional[int] = None, seed: int = 42) -> List[ScoredPair]:
        """Return the dataset's human-scored (reference, candidate) pairs. Implemented
        by graded-quality datasets. `limit` deterministically subsamples pairs."""
        raise NotImplementedError(f"{type(self).__name__} does not provide scored pairs.")

    # -- shared helpers -----------------------------------------------------

    @staticmethod
    def dedup_variants(variants: List[str], max_variants: Optional[int] = None) -> List[str]:
        """Strip, drop empties, and dedup case-insensitively while preserving order."""
        seen, out = set(), []
        for v in variants:
            v = (v or "").strip()
            if v and v.lower() not in seen:
                seen.add(v.lower())
                out.append(v)
        return out[:max_variants] if max_variants else out

    @staticmethod
    def subsample(groups: List[RenderingGroup], limit: Optional[int],
                  seed: int) -> List[RenderingGroup]:
        """Deterministically sample `limit` groups, preserving their original order."""
        if not limit or limit >= len(groups):
            return groups
        order = {id(g): i for i, g in enumerate(groups)}
        sample = random.Random(seed).sample(groups, limit)
        sample.sort(key=lambda g: order[id(g)])
        return sample
