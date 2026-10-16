from __future__ import annotations

# -----------------------------------------------------------------------------
# wmt_system_outputs.py: (reference, {system: hypothesis}) test sets across WMT years.
#
# The metric-agreement history needs only a reference and several system outputs per
# test set, which is why it can start in 2011 -- a decade before MQM exists. This loader
# presents BOTH halves of that history through one interface:
#
#   2011-2019  the WMT submitted-system-output archives, normalised on disk by
#              src/data/fetch/fetch_wmt_system_outputs.py (line-aligned plain text).
#   2020-2024  the MQM releases via mqm_judgments.MQMLoader. Deliberately NOT the
#              submission archives: taking the reference and hypotheses from the MQM
#              files makes reference strings byte-identical to those the error-
#              decomposition experiment uses, so the QA question bank is generated
#              ONCE and the second experiment reads it straight from cache. It also
#              sidesteps the doc-aware segment alignment the 2022+ document-structured
#              test sets would otherwise need.
#
# The two halves differ in kind, and the difference is reported rather than smoothed:
#   * pre-2020 covers ALL submitted systems (9-17 per pair); 2020+ covers only the
#     MQM-RATED subset (7-17), which is a quality-stratified sample, not the full field.
#   * pre-2020 has no human labels at all; 2020+ has typed MQM.
# `SystemTestSet.era` carries the distinction so plots can band the background.
#
# COVERAGE. en-de is the only pair present in all 14 years; en-ru joins in 2013 and the
# Chinese pairs in 2017 (en-es has a 2014-2023 gap; he-en and ja-zh are single points).
# The long series is therefore an en-de backbone with later pairs layered on.
# -----------------------------------------------------------------------------

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from base import BaseDataLoader  # type: ignore[import-not-found]
from mqm_judgments import (  # type: ignore[import-not-found]
    HUMAN_REF,
    METRIC_TUNED,
    MT,
    MQMLoader,
    datasets_for,
)

ERA_ARCHIVE = "archive"      # 2011-2019, all submitted systems, no human labels
ERA_MQM = "mqm"              # 2020-2024, MQM-rated subset, typed human labels


# --- submission-hygiene artefacts --------------------------------------------
# Some early submissions were uploaded LOWERCASED or still TOKENISED (spaces before
# punctuation, unresolved `&apos;` entities). These are detokenisation / recasing
# failures in the submission, NOT translation errors, and they matter asymmetrically:
# BLEU-4 needs 4-gram matches, so lowercasing German -- where every noun is
# capitalised -- is catastrophic (measured: 4.37 BLEU on newstest2011 cu-tamchyna-
# contrastive, 6.13 as-is vs 10.50 with both sides lowercased, a 71% relative swing),
# while an LLM reading the text for content is essentially unaffected.
#
# Left undetected this inflates the BLEU-vs-QA divergence for reasons that have nothing
# to do with either metric's construction. Affected systems are FLAGGED AND KEPT rather
# than dropped -- excluding them shrinks already-small system pools, and the measured
# effect on the agreement statistics is ~0.01 Kendall tau -- but every table reports the
# artefact-free subset alongside the full one so the reader can see it either way.

_TOKENISED = re.compile(r" (,|\.|&apos;|&quot;|&amp;|\)|;|:|!|\?)")
LOWERCASE_RATIO = 0.35       # system upper-case rate below this share of the reference's
TOKENISED_SHARE = 0.30       # share of segments showing detokenisation artefacts


def _upper_rate(texts: Sequence[str]) -> float:
    letters = [c for c in "".join(texts) if c.isalpha()]
    return sum(1 for c in letters if c.isupper()) / max(len(letters), 1)


def detect_artefacts(reference: Dict[int, str], hypotheses: Dict[int, str],
                     segments: Optional[Sequence[int]] = None) -> List[str]:
    """Submission-hygiene flags for one system: ['lowercased'], ['tokenised'], both, or [].

    Compared against THIS reference rather than an absolute threshold, so the test
    travels across target languages with different capitalisation conventions.
    """
    segs = list(segments) if segments is not None else sorted(reference)
    hyp = [hypotheses[s] for s in segs if s in hypotheses and hypotheses[s].strip()]
    if not hyp:
        return []
    ref = [reference[s] for s in segs if s in reference]
    flags: List[str] = []
    if _upper_rate(hyp) < _upper_rate(ref) * LOWERCASE_RATIO:
        flags.append("lowercased")
    if sum(1 for h in hyp if _TOKENISED.search(h)) / len(hyp) > TOKENISED_SHARE:
        flags.append("tokenised")
    return flags


@dataclass
class SystemTestSet:
    """One (test set, language pair): a reference plus several system hypotheses.

    key           stable id, e.g. 'newstest2014.en-de' or 'wmt22.zh-en'.
    reference     seg_id -> reference text (the QA question source, and BLEU's ref).
    systems       system -> {seg_id: hypothesis}. Only segments the reference covers.
    system_class  system -> 'mt' | 'human_ref' | 'metric_tuned' (archive era: all 'mt',
                  since submission archives contain no rated human references).
    era           ERA_ARCHIVE | ERA_MQM -- the two halves are not the same kind of
                  sample; see the module header.
    """

    key: str
    year: int
    pair: str
    target: str
    era: str
    reference: Dict[int, str]
    systems: Dict[str, Dict[int, str]]
    system_class: Dict[str, str] = field(default_factory=dict)
    domain: str = "news"
    meta: Dict = field(default_factory=dict)

    @property
    def n_segments(self) -> int:
        return len(self.reference)

    def artefacts(self, segments: Optional[Sequence[int]] = None) -> Dict[str, List[str]]:
        """system -> submission-hygiene flags (see detect_artefacts). Empty list = clean."""
        return {n: detect_artefacts(self.reference, hyp, segments)
                for n, hyp in self.systems.items()}


class WMTSystemOutputLoader(BaseDataLoader):
    """Loads test sets from either era through one interface."""

    name = "wmt_systems"

    def __init__(self, archive_root: Path, mqm_root: Optional[Path] = None):
        super().__init__(archive_root)
        self.mqm_root = mqm_root

    # -- 2011-2019: the normalised archive tree ------------------------------

    def _manifest(self) -> Dict:
        path = self.data_root / "MANIFEST.json"
        if not path.exists():
            return {"testsets": {}}
        return json.loads(path.read_text(encoding="utf-8"))

    def archive_testsets(self, pairs: Optional[Sequence[str]] = None,
                         years: Optional[Sequence[int]] = None) -> List[SystemTestSet]:
        want_pairs = set(pairs) if pairs else None
        want_years = set(years) if years else None
        out: List[SystemTestSet] = []
        for testset, by_pair in sorted(self._manifest().get("testsets", {}).items()):
            for pair, info in sorted(by_pair.items()):
                if want_pairs and pair not in want_pairs:
                    continue
                if want_years and info["year"] not in want_years:
                    continue
                d = self.data_root / testset / pair
                tgt = pair.split("-")[1]
                ref_path = d / f"ref.{tgt}"
                if not ref_path.exists():
                    continue
                ref_lines = ref_path.read_text(encoding="utf-8").splitlines()
                reference = {i + 1: t for i, t in enumerate(ref_lines) if t.strip()}
                systems: Dict[str, Dict[int, str]] = {}
                for f in sorted((d / "systems").glob(f"*.{tgt}")):
                    lines = f.read_text(encoding="utf-8").splitlines()
                    if len(lines) != len(ref_lines):
                        continue          # should not happen: the fetcher gates on this
                    name = f.name[: -(len(tgt) + 1)]
                    systems[name] = {i + 1: t for i, t in enumerate(lines) if t.strip()}
                if not systems:
                    continue
                out.append(SystemTestSet(
                    key=f"{testset}.{pair}", year=info["year"], pair=pair, target=tgt,
                    era=ERA_ARCHIVE, reference=reference, systems=systems,
                    system_class={s: MT for s in systems}, domain="news",
                    meta={"testset": testset, "sacrebleu_key": info.get("sacrebleu_key"),
                          "n_systems": len(systems)}))
        return out

    # -- 2020-2024: the MQM releases ----------------------------------------

    def mqm_testsets(self, pairs: Optional[Sequence[str]] = None,
                     years: Optional[Sequence[int]] = None,
                     include_human_refs: bool = True) -> List[SystemTestSet]:
        """Test sets built from the MQM annotations.

        include_human_refs keeps the OTHER rated human translations in the candidate
        pool. They are the probe for BLEU's reference-divergence penalty -- expert MQM
        rates them best while BLEU often ranks them worst -- so they are kept by
        default and separable afterwards via system_class.
        """
        if self.mqm_root is None:
            raise ValueError("mqm_root not set: pass it to load MQM-era test sets.")
        keep = (MT, HUMAN_REF) if include_human_refs else (MT,)
        out: List[SystemTestSet] = []
        for spec in datasets_for(pairs=list(pairs) if pairs else None):
            if years and spec.year not in years:
                continue
            loader = MQMLoader(self.mqm_root, spec)
            if not loader.path.exists():
                continue
            reference = loader.reference_by_segment()
            systems: Dict[str, Dict[int, str]] = {}
            klass: Dict[str, str] = {}
            for inst in loader.load_instances(include=keep + (METRIC_TUNED,)):
                if inst.seg_id not in reference or not inst.hypothesis:
                    continue
                # The DESIGNATED reference must never be a candidate: questions are
                # generated from its text and BLEU is measured against it, so scoring it
                # here yields BLEU=100 / QA=100% and silently inflates every aggregate.
                # Other rated human references DO stay in -- they are the probe for the
                # reference-divergence pathology.
                if inst.system == spec.ref_system:
                    continue
                systems.setdefault(inst.system, {})[inst.seg_id] = inst.hypothesis
                klass[inst.system] = inst.system_class
            # keep only segments some system actually covers
            covered = {s for hyp in systems.values() for s in hyp}
            reference = {s: t for s, t in reference.items() if s in covered}
            if not reference or not systems:
                continue
            out.append(SystemTestSet(
                key=spec.key, year=spec.year, pair=spec.pair, target=spec.target,
                era=ERA_MQM, reference=reference, systems=systems, system_class=klass,
                domain=spec.domain,
                meta={"campaign": spec.campaign, "ref_system": spec.ref_system,
                      "n_human_refs": spec.n_human_refs, "dialect": spec.dialect,
                      "notes": spec.notes}))
        return out

    # -- both eras ----------------------------------------------------------

    def load_testsets(self, pairs: Optional[Sequence[str]] = None,
                      years: Optional[Sequence[int]] = None,
                      eras: Sequence[str] = (ERA_ARCHIVE, ERA_MQM),
                      include_human_refs: bool = True) -> List[SystemTestSet]:
        """Every available test set, ordered by (year, pair)."""
        out: List[SystemTestSet] = []
        if ERA_ARCHIVE in eras:
            out += self.archive_testsets(pairs, years)
        if ERA_MQM in eras and self.mqm_root is not None:
            out += self.mqm_testsets(pairs, years, include_human_refs)
        return sorted(out, key=lambda t: (t.year, t.pair, t.key))
