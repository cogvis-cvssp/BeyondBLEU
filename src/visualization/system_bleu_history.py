#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# system_bleu_history.py: the per-campaign LEVEL of a metric across WMT 2011-2024, for
# the BLEU-4 strip under the concordance bars of Fig. wmt (human_concordance_lowbleu.py).
#
# collect() pools the per-system mean scores over every system in every language pair a
# campaign covers, and keeps the per-pair means alongside. Test sets, language pairs and
# system populations change from campaign to campaign, so this is a level per campaign,
# not a time series of "MT progress".
# -----------------------------------------------------------------------------

from collections import OrderedDict
from typing import List

import numpy as np

from human_concordance_history import CAMPAIGN_NAMES, campaign_of  # type: ignore[import-not-found]


def collect(rows: List[dict], metric: str, scale: float) -> List[dict]:
    """One record per campaign: every system's mean score, and the per-pair means."""
    groups: "OrderedDict[str, List[dict]]" = OrderedDict()
    for r in rows:
        groups.setdefault(campaign_of(r["key"]), []).append(r)

    out: List[dict] = []
    for campaign, rs in groups.items():
        per_pair: List[dict] = []
        allsys: List[float] = []
        for r in sorted(rs, key=lambda r: r["pair"]):
            means = ((r.get("system") or {}).get(metric) or {}).get("metric_means") or {}
            vals = [scale * v for v in means.values() if v is not None]
            if not vals:
                continue
            per_pair.append({"pair": r["pair"], "mean": float(np.mean(vals)),
                             "n_systems": len(vals)})
            allsys.extend(vals)
        if not allsys:
            continue
        year = min(r["year"] for r in rs)
        out.append({
            "campaign": campaign,
            "label": CAMPAIGN_NAMES.get(campaign, campaign),
            "year": year,
            "regime": rs[0]["regime"],
            "mean": float(np.mean(allsys)),
            "sd": float(np.std(allsys, ddof=1)) if len(allsys) > 1 else 0.0,
            "n_systems": len(allsys),
            "n_pairs": len(per_pair),
            "per_pair": per_pair,
        })
    return out
