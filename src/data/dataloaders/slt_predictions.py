from __future__ import annotations

# -----------------------------------------------------------------------------
# slt_predictions.py: loader for the decoded SLT ablation predictions.
#
# Reads the per-(model, condition) hypothesis files written by the ablation-
# prediction driver (results/main/slt_predictions/<model>/ablation_predictions/<dataset>/<cond>.json,
# each a list of {sample_id, prediction, reference}). Feeds the QA-vs-BLEU
# sensitivity experiment: the gold `reference` (identical across conditions/models
# for a given sample_id) is the QA-generation source; each condition's `prediction`
# is the candidate passage the questions are answered from.
# -----------------------------------------------------------------------------

import json
from pathlib import Path
from typing import Dict, List

from base import BaseDataLoader  # type: ignore[import-not-found]


class AblationPredictionsLoader(BaseDataLoader):
    name = "slt_ablation_predictions"

    def __init__(self, pred_root: Path, dataset: str = "phoenix"):
        super().__init__(pred_root)
        self.dataset = dataset

    def _dir(self, model: str) -> Path:
        return self.data_root / model / "ablation_predictions" / self.dataset

    def models(self) -> List[str]:
        """Models with predictions for this dataset (a baseline file present)."""
        if not self.data_root.is_dir():
            return []
        return sorted(d.name for d in self.data_root.iterdir()
                      if (self._dir(d.name) / "baseline.json").exists())

    def conditions(self, model: str) -> List[str]:
        return sorted(p.stem for p in self._dir(model).glob("*.json"))

    def load_condition(self, model: str, condition: str) -> List[Dict]:
        """Rows [{sample_id, prediction, reference}] for one (model, condition)."""
        d = json.loads((self._dir(model) / f"{condition}.json").read_text(encoding="utf-8"))
        return d.get("predictions", [])

    def predictions(self, model: str, condition: str) -> Dict[str, str]:
        return {r["sample_id"]: r["prediction"] for r in self.load_condition(model, condition)}

    def references(self, model: str) -> Dict[str, str]:
        """{sample_id: gold reference} (from baseline; identical across conditions)."""
        return {r["sample_id"]: r["reference"] for r in self.load_condition(model, "baseline")}
