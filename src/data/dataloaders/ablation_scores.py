from __future__ import annotations

# -----------------------------------------------------------------------------
# ablation_scores.py: loaders for the SLT input-ablation scores (BLEU-4 and QA).
#
# Six SLT models were each decoded on Phoenix-2014T and CSL-Daily under the paper's
# input corruptions (Gaussian noise, temporal frame shuffle, and face/hands masks in a
# segmentation and a bounding-box variant). The per-condition corpus BLEU-4 is stored
# as one file per model, results/main/ablation_bleu_scores/{model}_ablation_bleu.json,
# shaped {"phoenix": {condition: {"bleu_4": ..., ...}}, "csl": {...}}. This loader
# assembles those into a models x conditions DataFrame, the input to the retention
# heatmap. The score files hold only aggregate metrics; the decoded sentences are
# under results/main/slt_predictions/.
#
# AblationQAScoresLoader is the QA counterpart: it reads the QA-vs-BLEU experiment's
# results.json (scored on the decoded predictions) so the same retention heatmap can
# be rendered with QA instead of BLEU-4.
# -----------------------------------------------------------------------------

import fcntl
import json
import os
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from base import BaseDataLoader  # type: ignore[import-not-found]
from model_registry import DISPLAY_ORDER, PRIMARY_CONDITIONS, models_for  # type: ignore[import-not-found]

# ── Condition registry: (scores-file stem, display label, group heading) ──────
ALL_CONDITIONS: List[Tuple[str, str, str]] = [
    ("baseline",                "Baseline",        "Baseline"),
    ("gaussian_noise",          "Gaussian noise",  "G"),
    ("temporal_shuffle_frames", "Shuffle",         "Tmp"),
    ("mask_hands",              "Hands",           "Spatial"),
    ("mask_face",               "Face",            "Spatial"),
    ("mask_face_hands",         "Face+Hands",      "Spatial"),
    ("mask_hands_bbox",         "Hands",           "Spatial (bbox)"),
    ("mask_face_bbox",          "Face",            "Spatial (bbox)"),
    ("mask_face_hands_bbox",    "Face+Hands",      "Spatial (bbox)"),
]

# ── Paper figure column subsets ───────────────────────────────────────────────
_MAIN_STEMS_ORDERED = [
    "baseline", "mask_hands", "mask_face", "mask_face_hands", "temporal_shuffle_frames",
    "gaussian_noise",
]
_cond_map = {c[0]: c for c in ALL_CONDITIONS}
_MAIN_STEMS_SET = set(_MAIN_STEMS_ORDERED)

COLUMNS_MAIN: List[Tuple[str, str, str]] = [_cond_map[s] for s in _MAIN_STEMS_ORDERED]
COLUMNS_APPENDIX: List[Tuple[str, str, str]] = [
    c for c in ALL_CONDITIONS if c[0] not in _MAIN_STEMS_SET
]

# QA covers every condition (all have decoded predictions).
COLUMNS_QA_MAIN: List[Tuple[str, str, str]] = list(COLUMNS_MAIN)
COLUMNS_QA_APPENDIX: List[Tuple[str, str, str]] = list(COLUMNS_APPENDIX)

# The paper's retention table/figure: the PRIMARY conditions only (registry
# PRIMARY_CONDITIONS), scored on both datasets.
#
# Row order runs baseline -> temporal -> spatial -> Gaussian noise, i.e. the graded
# conditions first and the total-destruction reference LAST, so the rows read as
# increasing severity down to the floor.
_QA_PRIMARY_ORDER = [
    "baseline", "temporal_shuffle_frames", "mask_hands", "mask_face", "mask_face_hands",
    "gaussian_noise",
]
assert set(_QA_PRIMARY_ORDER) == set(PRIMARY_CONDITIONS), (
    "QA primary row order drifted from model_registry.PRIMARY_CONDITIONS: "
    f"{set(_QA_PRIMARY_ORDER) ^ set(PRIMARY_CONDITIONS)}")
COLUMNS_QA_PRIMARY: List[Tuple[str, str, str]] = [_cond_map[s] for s in _QA_PRIMARY_ORDER]

# Abbreviated labels for the compact merged figure.
LABEL_ABBREV: dict[str, str] = {
    "Baseline": "BS", "Gaussian noise": "Gaus.", "Shuffle": "Shuf.",
    "Hands": "H", "Face": "F", "Face+Hands": "F+H",
}


# ── Score file I/O ────────────────────────────────────────────────────────────
DATASETS: Tuple[str, ...] = ("phoenix", "csl")
_STEM_ORDER = {c[0]: i for i, c in enumerate(ALL_CONDITIONS)}


def scores_file(root: Path, model_key: str) -> Path:
    """The one BLEU-score file for a model: {root}/{model_key}_ablation_bleu.json."""
    return Path(root) / f"{model_key}_ablation_bleu.json"


def read_scores(root: Path, model_key: str) -> dict:
    """{dataset: {condition: metrics}} for one model; {} when no file exists yet."""
    path = scores_file(root, model_key)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def update_scores(root: Path, model_key: str, dataset: str, cells: dict) -> Path:
    """Replace the given {condition: metrics} cells of one model/dataset in place.

    A replaced cell loses any fields the new metrics do not carry (a re-decoded
    condition's old CIs no longer describe it). Read-modify-write runs under an
    exclusive lock on the scores directory and lands via an atomic rename, so
    concurrent decode runs cannot drop each other's cells.
    """
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dir_fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(dir_fd, fcntl.LOCK_EX)
        data = read_scores(root, model_key)
        data.setdefault(dataset, {}).update(cells)
        ordered = {
            ds: dict(sorted(data[ds].items(), key=lambda kv: (_STEM_ORDER.get(kv[0], len(_STEM_ORDER)), kv[0])))
            for ds in sorted(data, key=lambda d: DATASETS.index(d) if d in DATASETS else len(DATASETS))
        }
        path = scores_file(root, model_key)
        fd, tmp = tempfile.mkstemp(dir=root, prefix=f".{path.name}.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(ordered, indent=2) + "\n")
        os.replace(tmp, path)
        return path
    finally:
        os.close(dir_fd)   # releases the lock


class AblationScoresLoader(BaseDataLoader):
    """Loads precomputed input-ablation BLEU-4 scores into a models x conditions frame."""

    name = "ablation_scores"

    def load_scores(self, dataset: str = "phoenix") -> pd.DataFrame:
        """Return a DataFrame indexed by model display label, one column per condition
        stem, in DISPLAY_ORDER, read from each model's {model}_ablation_bleu.json."""
        registry = models_for(dataset)
        rows = []
        for model_key, model_label in registry.items():
            cells = read_scores(self.data_root, model_key).get(dataset, {})
            row: dict[str, object] = {"model": model_label}
            for stem, _label, _group in ALL_CONDITIONS:
                row[stem] = cells.get(stem, {}).get("bleu_4", float("nan"))
            rows.append(row)
        df = pd.DataFrame(rows).set_index("model")
        return _order_rows(df)


def _order_rows(df: pd.DataFrame) -> pd.DataFrame:
    ordered = [m for m in DISPLAY_ORDER if m in df.index]
    ordered += [m for m in df.index if m not in ordered]
    return df.loc[ordered]


# ── QA-on-ablation scores ─────────────────────────────────────────────────────
# Output dir of the QA-vs-BLEU experiment, per dataset (both runs are separate
# because the run dir is keyed by the question-generation LLM only, not by dataset).
QA_RUN_DIRS: dict[str, str] = {
    "phoenix": "ablation_qa_vs_bleu",
    "csl": "ablation_qa_vs_bleu_csl",
}


class AblationQAScoresLoader(BaseDataLoader):
    """Loads the QA-on-ablation results into a models x conditions frame.

    Reads ``results.json`` written by src/experiments/slt/ablation_qa_vs_bleu.py
    (QA accuracy % and the matched corpus BLEU-4, both scored on exactly the
    same question-bearing samples), so a QA retention heatmap is directly comparable
    to the BLEU-4 one. data_root is the repo's ``results/main/`` dir; the per-dataset
    subdir comes from QA_RUN_DIRS and the LLM subdir (``teacher``) is auto-detected
    when a single run is present.
    """

    name = "ablation_qa_scores"

    def run_dir(self, dataset: str = "phoenix", teacher: Optional[str] = None) -> Path:
        base = self.data_root / QA_RUN_DIRS[dataset]
        if teacher:
            return base / teacher
        cands = [d for d in sorted(base.glob("*")) if (d / "results.json").exists()]
        if not cands:
            raise FileNotFoundError(
                f"No QA run with results.json under {base}. Run "
                f"src/experiments/slt/ablation_qa_vs_bleu.py --dataset {dataset} first.")
        if len(cands) > 1:
            raise ValueError(f"Multiple LLM runs under {base} ({[d.name for d in cands]}); "
                             f"pass teacher= to pick one.")
        return cands[0]

    def load_scores(self, dataset: str = "phoenix", teacher: Optional[str] = None,
                    signal: str = "qa") -> pd.DataFrame:
        """models x conditions frame of `signal`: "qa" = the run's QA % (pooled over
        questions), "qa_macro" = mean per-instance QA %, "bleu4" = the matched corpus
        BLEU-4. Rows are display labels in DISPLAY_ORDER; conditions with no scored
        predictions come back NaN. The tracked corruption sweep (qwen2.5-32b-corruption)
        predates the pooled score: its "qa" is per-instance and it has no "qa_macro",
        so "qa_macro" falls back to "qa" there."""
        if signal not in ("qa", "qa_macro", "bleu4"):
            raise ValueError(f"signal must be 'qa', 'qa_macro' or 'bleu4', got {signal!r}")
        run = self.run_dir(dataset, teacher)
        res = json.loads((run / "results.json").read_text(encoding="utf-8"))
        meta_ds = res.get("meta", {}).get("dataset")
        if meta_ds and meta_ds != dataset:
            raise ValueError(f"{run/'results.json'} holds dataset={meta_ds!r}, not {dataset!r}; "
                             f"the two datasets must live in separate --out-dir runs.")
        labels = models_for(dataset)
        rows = []
        for entry in res.get("models", []):
            key = entry["model"]
            row: dict[str, object] = {"model": labels.get(key, key)}
            for cond in entry.get("conditions", []):
                v = cond.get(signal, cond.get("qa") if signal == "qa_macro" else None)
                row[cond["condition"]] = float("nan") if v is None else v
            rows.append(row)
        if not rows:
            raise ValueError(f"No scored models in {run/'results.json'}.")
        df = pd.DataFrame(rows).set_index("model")
        # Full condition axis so every figure column exists (NaN = not scored).
        return _order_rows(df.reindex(columns=[c[0] for c in ALL_CONDITIONS]))

    def per_sample(self, dataset: str = "phoenix", condition: str = "baseline",
                   teacher: Optional[str] = None) -> dict[str, dict[str, float]]:
        """{model_key: {sample_id: qa_acc}} for one condition.

        The aggregate loaders above collapse to a macro accuracy per (model,
        condition); the overfitting experiments need the segment-level accuracy so QA
        can be binned by a per-segment property of the reference (its proximity to the
        training targets). Keys are the raw model keys (not display labels), matching
        the prediction files under results/main/slt_predictions/<key>/. Samples with no admitted
        question are absent, so callers should intersect rather than assume 1:1 with
        the prediction file.
        """
        run = self.run_dir(dataset, teacher)
        res = json.loads((run / "results.json").read_text(encoding="utf-8"))
        out: dict[str, dict[str, float]] = {}
        for entry in res.get("models", []):
            for cond in entry.get("conditions", []):
                if cond.get("condition") != condition:
                    continue
                out[entry["model"]] = {p["sample_id"]: float(p["qa_acc"])
                                       for p in cond.get("per_sample", [])
                                       if p.get("qa_acc") is not None}
        return out
