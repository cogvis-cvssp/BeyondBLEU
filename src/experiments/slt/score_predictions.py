#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# score_predictions.py: BLEU-1, BLEU-4 and the BLEU-4 95% CI of stored predictions,
# the BLEU columns of Tab. combined_results, without decoding again.
#
# ablation_predictions.py records the same scores when it decodes; this rescoring
# step fills them in from predictions already on disk (CPU, seconds). Scores follow
# the original sltbaselines eval convention (metrics.slt_bleu_inputs) and the CI is
# sacrebleu's bootstrap (metrics.corpus_bleu_with_ci).
#
# INPUT:  results/main/slt_predictions/<model>/ablation_predictions/<dataset>/<condition>.json
#         (not released; decode them with ablation_predictions.py)
# OUTPUT: results/main/ablation_bleu_scores/<model>_ablation_bleu.json, merged into
#         the existing cell, so fields it does not compute (e.g. ROUGE-L) are kept.
#
# USAGE:
#   python src/experiments/slt/score_predictions.py                      # every model, baseline
#   python src/experiments/slt/score_predictions.py --models singlestream --conditions baseline
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

from ablation_scores import read_scores, update_scores  # noqa: E402  # type: ignore[import-not-found]
from metrics import corpus_bleu_with_ci, slt_bleu_inputs  # noqa: E402  # type: ignore[import-not-found]
from model_registry import ALL_FAMILIES, FAMILY_TO_KEY  # noqa: E402  # type: ignore[import-not-found]


def main() -> None:
    p = argparse.ArgumentParser(description="BLEU-1/BLEU-4 + CI of stored SLT predictions.")
    p.add_argument("--models", nargs="+", default=[FAMILY_TO_KEY[f] for f in ALL_FAMILIES])
    p.add_argument("--datasets", nargs="+", default=["phoenix", "csl"], choices=["phoenix", "csl"])
    p.add_argument("--conditions", nargs="+", default=["baseline"])
    p.add_argument("--pred-root", type=Path, default=bootstrap.SLT_PREDICTIONS_DIR)
    p.add_argument("--scores-dir", type=Path, default=bootstrap.ABLATION_SCORES_DIR)
    args = p.parse_args()

    missing = 0
    for model in args.models:
        for ds in args.datasets:
            existing = read_scores(args.scores_dir, model).get(ds, {})
            for cond in args.conditions:
                f = args.pred_root / model / "ablation_predictions" / ds / f"{cond}.json"
                if not f.exists():
                    print(f"  {model}/{ds}/{cond}: no predictions at {f}", flush=True)
                    missing += 1
                    continue
                rows = json.loads(f.read_text(encoding="utf-8"))["predictions"]
                s = corpus_bleu_with_ci(*slt_bleu_inputs(
                    ds, [r["prediction"] for r in rows], [r["reference"] for r in rows]))
                s = {k: round(v, 4) for k, v in s.items()}
                update_scores(args.scores_dir, model, ds, {cond: {**existing.get(cond, {}), **s}})
                print(f"  {model:13s} {ds:8s} {cond:24s} BLEU-1 {s['bleu_1']:6.2f}  "
                      f"BLEU-4 {s['bleu_4']:6.2f}  CI [{s['bleu_4_ci_low']:.2f}, {s['bleu_4_ci_high']:.2f}]",
                      flush=True)
    if missing:
        sys.exit(f"{missing} prediction file(s) missing; decode them with "
                 "src/experiments/slt/ablation_predictions.py.")


if __name__ == "__main__":
    main()
