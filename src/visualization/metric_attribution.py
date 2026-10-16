from __future__ import annotations

# -----------------------------------------------------------------------------
# metric_attribution.py: the content-vs-function split shared by the attribution
# figures.
#
# A score (or a token count) is split into the share earned by CONTENT words vs
# FUNCTION words. The split is computed for the raw gloss/text word distributions, for
# each model's BLEU-4 and for each model's QA (src/experiments/slt/metric_attribution.py
# writes them to attribution.json), and drawn as the C|F strip in Fig. bleuretention and
# the bars under Figs. qaretheat / maskvariantsretentions.
# -----------------------------------------------------------------------------

from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Content POS (pos_retention.CONTENT_POS, which counts PRON as content); every other
# tag counts as "function" for the two-way split.
from pos_retention import CONTENT_POS as _CONTENT_POS_ORDERED  # noqa: E402  # type: ignore[import-not-found]
CONTENT_POS = frozenset(_CONTENT_POS_ORDERED)

# Deep purple / light violet; see plot_style for the palette rationale.
from plot_style import CONTENT_COLOR as _C_COLOR, FUNCTION_COLOR as _F_COLOR  # noqa: E402


def content_function_split(counts_by_pos: Dict[str, float]) -> Tuple[float, float]:
    """(content%, function%) of a per-POS count/weight dict (sums to 100, or 0,0)."""
    c = sum(v for p, v in counts_by_pos.items() if p in CONTENT_POS and v)
    f = sum(v for p, v in counts_by_pos.items() if p not in CONTENT_POS and v)
    tot = c + f
    return (c / tot * 100.0, f / tot * 100.0) if tot else (0.0, 0.0)


def answer_category(pos_tags: List[str]) -> str:
    """A question is 'content' if its answer contains any content-POS token, else
    'function'. (Answers are short salient spans; a noun/num/verb -> content.)"""
    return "content" if any(p in CONTENT_POS for p in pos_tags) else "function"


# Section keys in attribution.json, in the order the metric bars should read.
METRIC_SECTIONS: List[Tuple[str, str]] = [
    ("BLEU-4 attribution", "BLEU-4"),
    ("QA attribution", "QA"),
]


def cross_model_cf_bars(attribution_json: Path | str,
                        sections: Optional[List[Tuple[str, str]]] = None) -> List[Dict]:
    """Collapse attribution.json's PER-MODEL content/function rows into one bar per
    metric: {label, content (mean %), content_std (std across models), n}.

    Sections with no rows are skipped, so a missing QA pass yields a BLEU-4-only bar
    rather than an error. These are BASELINE attributions: a property of the metric,
    not of any one corruption condition.
    """
    import json

    import numpy as np

    p = Path(attribution_json)
    if not p.exists():
        return []
    rows = json.loads(p.read_text(encoding="utf-8"))
    bars = []
    for key, label in (sections or METRIC_SECTIONS):
        contents = [float(r["content"]) for r in rows if r.get("section") == key]
        if not contents:
            continue
        bars.append({"label": label, "content": float(np.mean(contents)),
                     "content_std": float(np.std(contents)), "n": len(contents)})
    return bars
