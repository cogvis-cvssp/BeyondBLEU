from __future__ import annotations

# -----------------------------------------------------------------------------
# opusparcus_data.py: data access for the OPUS-Parcus paraphrase-quality figures
# (Figs. oprank and opsim).
#
# Both figures read the per-LLM results.json written by
#   src/experiments/qa/opusparcus_quality.py  ->  results/main/opusparcus_quality/<slug>/
# and stop with an error if it is missing.
#
# Normalized per-language record (what the figures consume):
#   {n, mean_qa, mean_bleu,
#    bleu: {pearson, spearman, kendall}, qa: {pearson, spearman, kendall},
#    qa_bins: {Q1..Q4},               bleu_bins: {Q1..Q4}}
# -----------------------------------------------------------------------------

import json
from pathlib import Path

import bootstrap  # type: ignore[import-not-found]
from compute_report import model_slug  # type: ignore[import-not-found]

OUT_DIR = bootstrap.REPO / "results" / "main" / "opusparcus_quality"

# Preferred display order (matches the reported tables).
LANG_ORDER = ["en", "de", "fr", "fi", "ru", "sv"]
# The three correlation coefficients, in row order for the ranks figure.
CORR_KEYS = [("pearson", "Pearson $r$"),
             ("spearman", r"Spearman $\rho$"),
             ("kendall", r"Kendall $\tau$")]
BIN_KEYS = ["Q1", "Q2", "Q3", "Q4"]
BIN_LABELS = {"Q1": "Q1\n(bad)", "Q2": "Q2\n(quite bad)",
              "Q3": "Q3\n(quite good)", "Q4": "Q4\n(good)"}

# Raw human score levels. annot_score is the MEAN of two annotators' 1-4 ratings,
# so it takes seven half-integer values. These are only recoverable when the
# per-instance rows are stored in results.json.
SCORE_LEVELS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]


def _level_means(pairs: list, key: str, scale: float) -> dict:
    """Mean of pairs[key]*scale at each raw annot_score level (levels with data only).
    Mirrors metrics.quality_bin_means but per exact score instead of per bin."""
    out = {}
    for lv in SCORE_LEVELS:
        vals = [r[key] for r in pairs
                if r.get(key) is not None and abs(float(r["score"]) - lv) < 1e-9]
        if vals:
            out[lv] = round(sum(vals) / len(vals) * scale, 4)
            out[f"{lv}_n"] = len(vals)
    return out


def _normalize_from_results(results: dict) -> dict:
    """Map an experiment results.json into the normalized per-language shape.
    When per-instance rows are present, also derive per-raw-score-level means so the
    alignment figure can plot the seven annot_score levels, not just the four bins."""
    langs = {}
    for d in results.get("datasets", []):
        s = d["stats"]
        rec = {
            "n": s.get("n"),
            "mean_qa": s.get("mean_qa"),
            "mean_bleu": s.get("mean_bleu"),
            "bleu": {k: s["bleu"].get(k) for k in ("pearson", "spearman", "kendall")},
            "qa": {k: s["qa"].get(k) for k in ("pearson", "spearman", "kendall")},
            "qa_bins": {b: s["qa_bins"].get(b) for b in BIN_KEYS},
            "bleu_bins": {b: s["bleu_bins"].get(b) for b in BIN_KEYS},
        }
        pairs = d.get("pairs")
        if pairs:  # per-instance rows available -> raw score levels are recoverable
            rec["qa_levels"] = _level_means(pairs, "qa", 100.0)
            rec["bleu_levels"] = _level_means(pairs, "bleu4", 1.0)
        langs[d["lang"]] = rec
    return langs


def model_run_dir(model: str, out_dir: Path | str = OUT_DIR) -> Path:
    """The per-LLM results/main/ dir (also where figures are written)."""
    return Path(out_dir) / model_slug(model)


def load_model_stats(model: str, out_dir: Path | str = OUT_DIR) -> dict:
    """Load normalized per-language stats for `model` from its run's results.json.
    Returns {"model", "source", "langs": {...}}."""
    results_path = model_run_dir(model, out_dir) / "results.json"
    if not results_path.exists():
        raise SystemExit(
            f"No results.json under {results_path.parent}. Run "
            f"src/experiments/qa/opusparcus_quality.py --model {model} first "
            f"(or --report-only to rebuild from a stored run).")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    return {"model": model, "source": "results.json",
            "langs": _normalize_from_results(results)}


def ordered_langs(stats: dict) -> list[str]:
    """Languages present in `stats`, in canonical display order (extras appended)."""
    present = stats["langs"]
    ordered = [l for l in LANG_ORDER if l in present]
    ordered += [l for l in present if l not in LANG_ORDER]
    return ordered
