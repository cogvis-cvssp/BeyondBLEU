#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# ablation_qa_retention_heatmap.py: merged input-corruption retention heatmap scored
# with the QA content metric instead of BLEU-4 (Fig. qaretheat with segmentation masks;
# the QA half of Fig. maskvariantsretentions with bounding-box masks).
#
# Same layout as ablation_retention_heatmap.py (Phoenix-2014T blue | CSL-Daily orange,
# one column per model, one row per input modification, each cell = % of that model's
# baseline retained), but each cell is QA accuracy retention: how much of the model's
# answerable CONTENT survives the corruption, not how much of its surface n-gram overlap.
# Under each panel a bar gives the content|function split of that dataset's baseline QA
# credit, read from metric_attribution.py's attribution.json.
#
# QA needs the decoded sentences, so only conditions decoded by ablation_predictions.py
# can appear (no mouth / body / hands+body / face+body rows).
#
# INPUTS:
#   results/main/ablation_qa_vs_bleu{,_csl}/<llm>/results.json   (ablation_qa_vs_bleu.py)
#   results/main/metric_attribution{,_csl}/attribution.json        (metric_attribution.py)
#
# OUTPUTS (results/appendix/ablation_qa_retention_heatmap/, overwritten each run):
#   ablation_heatmap_merged_qa_retention_main.png   the retention figure
#   qa_retention_table.txt                          the plotted numbers
#
# USAGE (no GPU, runs in seconds):
#   python src/experiments/slt/ablation_qa_retention_heatmap.py      # segmentation masks
#   python src/experiments/slt/ablation_qa_retention_heatmap.py --columns baseline \
#       mask_hands_bbox mask_face_bbox mask_face_hands_bbox temporal_shuffle_frames \
#       gaussian_noise                                              # bounding-box masks
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "bootstrap.py").exists())))  # locate src/ (robust to repo layout)
import bootstrap  # noqa: E402  (sets sys.path + data paths; must import first)

import matplotlib  # noqa: E402
matplotlib.use("Agg")  # headless: render straight to PNG
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ablation_scores import ALL_CONDITIONS, AblationQAScoresLoader  # noqa: E402  # type: ignore[import-not-found]
from ablation_heatmap import plot_heatmap_merged  # noqa: E402  # type: ignore[import-not-found]
from metric_attribution import cross_model_cf_bars  # noqa: E402  # type: ignore[import-not-found]
from metrics import retention_table  # noqa: E402  # type: ignore[import-not-found]

OUT_DIR = bootstrap.REPO / "results" / "appendix" / "ablation_qa_retention_heatmap"

TITLE = "QA Retention under Corruption\nPhoenix-2014T (blue) | CSL-Daily (orange)"
# The rows of Fig. qaretheat (segmentation masks), in the paper's order.
DEFAULT_COLUMNS = ["baseline", "mask_hands", "mask_face", "mask_face_hands",
                   "temporal_shuffle_frames", "gaussian_noise"]
# The LLM run that scored every corruption condition (the paper's run).
DEFAULT_TEACHER = "qwen2.5-32b-corruption"


def _render_table(df_phoenix, df_csl, columns) -> str:
    """Text dump of exactly what the figure shows (one block per dataset)."""
    stems = [c[0] for c in columns]
    labels = {c[0]: c[1] for c in columns}
    blocks = ["Merged ablation heatmap: QA accuracy, retention (% of baseline)",
              "=" * 88]
    for name, df in (("Phoenix-2014T", df_phoenix), ("CSL-Daily", df_csl)):
        tbl = df.reindex(columns=stems).T
        tbl.index = [labels[s] for s in stems]
        blocks += [f"\n{name}", tbl.to_string(float_format=lambda v: f"{v:6.1f}"), ""]
    return "\n".join(blocks)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Merged SLT input-corruption retention heatmap scored with the QA metric.")
    p.add_argument("--outputs-root", type=Path, default=bootstrap.REPO / "results" / "main",
                   help="Root holding the ablation_qa_vs_bleu[_csl] run dirs.")
    p.add_argument("--teacher", default=DEFAULT_TEACHER,
                   help=f"LLM run subdir (default: {DEFAULT_TEACHER}).")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--columns", nargs="+", default=DEFAULT_COLUMNS, metavar="STEM",
                   help="Condition stems to show, in order (default: the segmentation-mask "
                        "rows of Fig. qaretheat).")
    p.add_argument("--attribution-json", type=Path,
                   default=bootstrap.REPO / "results" / "main" / "metric_attribution" / "attribution.json",
                   help="Phoenix per-model content/function rows driving the left bar.")
    p.add_argument("--attribution-json-csl", type=Path,
                   default=bootstrap.REPO / "results" / "main" / "metric_attribution_csl" / "attribution.json",
                   help="CSL-Daily per-model content/function rows driving the right bar "
                        "(regenerate with metric_attribution.py --dataset csl).")
    p.add_argument("--signal", choices=["qa_macro", "qa"], default="qa_macro",
                   help="QA score whose retention is plotted: mean per-instance accuracy "
                        "(qa_macro, the paper's figures) or the pooled score (qa).")
    p.add_argument("--no-cf-bar", action="store_true",
                   help="Omit the content-vs-function bars.")
    args = p.parse_args()

    loader = AblationQAScoresLoader(args.outputs_root)
    df_phoenix = loader.load_scores(dataset="phoenix", teacher=args.teacher, signal=args.signal)
    try:
        df_csl = loader.load_scores(dataset="csl", teacher=args.teacher, signal=args.signal)
    except FileNotFoundError as e:
        # Keep the panel geometry (a 0-column axis makes the heatmap transform singular):
        # same model rows, every cell NaN, so the figure renders with a blank CSL block.
        print(f"WARNING: no CSL QA run found, rendering a BLANK CSL panel.\n  {e}")
        df_csl = pd.DataFrame(float("nan"), index=df_phoenix.index,
                              columns=df_phoenix.columns)
    print(f"Phoenix models: {list(df_phoenix.index)}")
    print(f"CSL models:     {list(df_csl.index)}")
    for name, df in (("phoenix", df_phoenix), ("csl", df_csl)):
        scored = [c for c in df.columns if df[c].notna().any()]
        print(f"  {name}: {len(scored)} scored conditions -> {scored}")

    cond_map = {c[0]: c for c in ALL_CONDITIONS}
    unknown = [s for s in args.columns if s not in cond_map]
    if unknown:
        p.error(f"unknown condition stem(s): {unknown}. Choose from: "
                f"{', '.join(c[0] for c in ALL_CONDITIONS)}")
    cols = [cond_map[s] for s in args.columns]

    # One QA content|function bar per dataset, each pinned under its own panel. Only the
    # QA section is read: the bars decompose the metric this figure plots.
    cf = {"phoenix": None, "csl": None}
    if not args.no_cf_bar:
        qa_only = [("QA attribution", "QA")]
        for name, path in (("phoenix", args.attribution_json),
                           ("csl", args.attribution_json_csl)):
            bars = cross_model_cf_bars(path, sections=qa_only)
            if bars:
                b = bars[0]
                print(f"  {name} QA content|function: {b['content']:.1f}%C / "
                      f"{100 - b['content']:.1f}%F  ±{b['content_std']:.1f} (n={b['n']})")
                cf[name] = b
            else:
                print(f"  WARNING: no QA attribution rows in {path}; {name} bar omitted. "
                      f"Regenerate with src/experiments/slt/metric_attribution.py "
                      f"--dataset {name}.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "ablation_heatmap_merged_qa_retention_main.png"
    plot_heatmap_merged(df_phoenix, df_csl, columns=cols, title=TITLE, out=out,
                        cf_phoenix=cf["phoenix"], cf_csl=cf["csl"], style="darkgrid",
                        row_label_rotation=0, col_label_rotation=45)
    plt.close("all")
    print(f"  wrote {out.name} ({len(cols)} columns)")
    # Same transform the plotter applies, so the dump matches the cells.
    tbl_path = args.out_dir / "qa_retention_table.txt"
    tbl_path.write_text(_render_table(retention_table(df_phoenix), retention_table(df_csl),
                                      cols) + "\n", encoding="utf-8")
    print(f"\n-> {out.name} + {tbl_path.name} in {args.out_dir}")


if __name__ == "__main__":
    main()
