#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# combined_loss_vs_reshuffle.py: Fig. structdiff, Phoenix-2014T (a) over CSL-Daily (b)
# coverage-vs-ordering panels, sized for one column.
#
# Reads the aggregated summaries that ablation_loss_vs_reshuffle.py already wrote
# (results/main/ablation_loss_vs_reshuffle[_csl]/loss_vs_reshuffle_summary.csv), so this
# script is cheap: no spaCy tagging, no prediction files, no GPU. Re-run the
# per-dataset experiment first if the numbers changed.
#
# OUTPUT: results/main/ablation_loss_vs_reshuffle_combined/loss_vs_reshuffle_combined.png
#
# USAGE:
#   python src/experiments/slt/combined_loss_vs_reshuffle.py
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from loss_vs_reshuffle_combined import plot_loss_vs_reshuffle_panels  # noqa: E402  # type: ignore[import-not-found]

OUT_DIR = bootstrap.REPO / "results" / "main" / "ablation_loss_vs_reshuffle_combined"

# Panel order = figure order; the last field is the output dir whose
# loss_vs_reshuffle_summary.csv ablation_loss_vs_reshuffle.py wrote for that dataset.
_PANELS = [
    ("a", "phoenix", "Phoenix-2014T", "ablation_loss_vs_reshuffle"),
    ("b", "csl", "CSL-Daily", "ablation_loss_vs_reshuffle_csl"),
]

# Spelled-out condition names for the numbered key. Order here also fixes the numbers
# (1..n), so both panels use the same digit for the same condition.
_LONG_LABEL = {
    "temporal_shuffle_frames": "temporal shuffle frames",
    "mask_hands": "mask hands",
    "mask_face": "mask face",
    "mask_face_hands": "mask face + hands",
    "gaussian_noise": "Gaussian noise",
}
_KEY_ORDER = list(_LONG_LABEL)

_FLOATS = ("x_mean", "x_std", "content_mean", "content_std",
           "function_mean", "function_std")


def _read_summary(path: Path) -> list[dict]:
    """Parse loss_vs_reshuffle_summary.csv into plot rows (floats + condition number).

    Conditions are emitted in _KEY_ORDER so the digit drawn for, say, `mask_face` is
    the same in every panel even if a dataset is missing a condition.
    """
    if not path.exists():
        raise SystemExit(f"missing summary: {path}\n"
                         "Run src/experiments/slt/ablation_loss_vs_reshuffle.py first.")
    with open(path, newline="") as f:
        raw = {r["condition"]: r for r in csv.DictReader(f)}

    rows = []
    for cond in ["baseline"] + _KEY_ORDER:
        r = raw.get(cond)
        if r is None:
            continue
        row = {k: float(r[k]) for k in _FLOATS}
        row.update(condition=cond, label=r["label"], n_models=int(r["n_models"]),
                   is_baseline=cond == "baseline")
        if cond != "baseline":
            row["key"] = _KEY_ORDER.index(cond) + 1
            row["long_label"] = _LONG_LABEL[cond]
        rows.append(row)
    unknown = set(raw) - {"baseline"} - set(_KEY_ORDER)
    if unknown:
        print(f"  [warn] {path.name}: dropping condition(s) not in the key: "
              f"{sorted(unknown)}")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(
        description="Fig. structdiff: stacked (a)/(b) coverage-vs-ordering panels.")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--width", type=float, default=3.15,
                   help="Figure width in inches (one column).")
    p.add_argument("--panel-height", type=float, default=1.45,
                   help="Height of ONE panel in inches.")
    args = p.parse_args()

    panels = []
    for letter, _dataset, pretty, out_name in _PANELS:
        rows = _read_summary(bootstrap.REPO / "results" / "main" / out_name
                             / "loss_vs_reshuffle_summary.csv")
        panels.append({"title": f"({letter}) {pretty}", "rows": rows})

    out = args.out_dir / "loss_vs_reshuffle_combined.png"
    plot_loss_vs_reshuffle_panels(panels, out_path=out, width=args.width,
                                  panel_height=args.panel_height)
    plt.close("all")


if __name__ == "__main__":
    main()
