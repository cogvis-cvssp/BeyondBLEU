from __future__ import annotations

# -----------------------------------------------------------------------------
# slt_corpus.py: loader for the SLT corpora themselves (Phoenix-2014T, CSL-Daily),
# per split, keyed by sample id.
#
# The other SLT loaders read decoded model output (slt_predictions.py) or
# precomputed scores (ablation_scores.py); the word-frequency experiment reads the
# annotations but discards the ids. The overfitting experiments need the TRAIN split
# text alongside test, and need test rows to join onto model predictions, so this
# loader keeps (id, text, gloss) triples and emits ids in the same namespace the
# prediction files use:
#   Phoenix: "<split>/<video-name>"   e.g. "test/25October_2010_Monday_tagesschau-17"
#   CSL:     "<sample>"               e.g. "S000020_P0004_T00"
#
# Sources (paths resolved through bootstrap, env-overridable):
#   Phoenix: PHOENIX-2014-T.{train,dev,test}.corpus.csv, '|'-separated; `name` is
#            the video id (no split prefix), `translation` the German sentence,
#            `orth` the gloss sequence. 7096 / 519 / 642 rows.
#   CSL:     csl2020ct_v2.pkl {"info": [{name, label_char, label_gloss, ...}]} with
#            split membership from split_1.txt ("name|split"). 18401 / 1077 / 1176.
#            Chinese is written unspaced, so text = "".join(label_char).
# -----------------------------------------------------------------------------

import csv
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import bootstrap  # type: ignore[import-not-found]

SPLITS = ("train", "dev", "test")
# Target language per dataset (selects the BLEU tokenizer downstream).
LANG = {"phoenix": "de", "csl": "zh"}


@dataclass
class Segment:
    """One corpus segment: spoken-language target text plus its gloss annotation."""

    sid: str
    text: str
    gloss: str
    split: str


def _phoenix(ann_dir: Path, split: str) -> List[Segment]:
    path = bootstrap.require(ann_dir / f"PHOENIX-2014-T.{split}.corpus.csv",
                             f"Phoenix {split} annotations")
    out: List[Segment] = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="|"):
            text = (row.get("translation") or "").strip()
            if not text:
                continue
            out.append(Segment(sid=f"{split}/{(row.get('name') or '').strip()}",
                               text=text,
                               gloss=(row.get("orth") or "").strip(),
                               split=split))
    return out


def _csl_split_map(label_dir: Path) -> Dict[str, str]:
    path = bootstrap.require(label_dir / "split_1.txt", "CSL-Daily split file")
    split_of: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        if "|" in line:
            name, sp = line.split("|")[:2]
            split_of[name.strip()] = sp.strip()
    return split_of


def _csl(label_dir: Path, split: str) -> List[Segment]:
    pkl = bootstrap.require(label_dir / "csl2020ct_v2.pkl", "CSL-Daily sentence labels")
    split_of = _csl_split_map(label_dir)
    with open(pkl, "rb") as f:
        info = pickle.load(f)["info"]
    out: List[Segment] = []
    for rec in info:
        name = rec["name"]
        if split_of.get(name) != split:
            continue
        text = "".join(rec.get("label_char") or []).strip()
        if not text:
            continue
        gloss = " ".join(rec.get("label_gloss") or []).strip()
        out.append(Segment(sid=name, text=text, gloss=gloss, split=split))
    return out


def load_split(dataset: str, split: str) -> List[Segment]:
    """Segments of one (dataset, split), in corpus order."""
    if dataset == "phoenix":
        return _phoenix(bootstrap.SLT_PHOENIX_ANNOTATIONS, split)
    if dataset == "csl":
        return _csl(bootstrap.SLT_CSLDAILY_LABELS, split)
    raise ValueError(f"unknown SLT dataset {dataset!r} (expected 'phoenix' or 'csl')")


def texts(segments: Iterable[Segment]) -> List[str]:
    return [s.text for s in segments]


def by_id(segments: Iterable[Segment]) -> Dict[str, Segment]:
    return {s.sid: s for s in segments}


def lang_of(dataset: str) -> Optional[str]:
    return LANG.get(dataset)
