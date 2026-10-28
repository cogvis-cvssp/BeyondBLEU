#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# build_pos_bleu_attribution.py: the inputs of Fig. bleuretention (and of the BLEU-4
# rows of metric_attribution.py): POS distributions of gloss input, reference text and
# system output, and each system's corpus BLEU-4 attributed to POS categories
# (Appendix "BLEU-4 attribution").
#
# Attribution, per system: every hypothesis n-gram (n = 1..4) matched against its
# reference under clipped counting gives 1/n to each of its n tokens; credit is pooled
# by the token's POS, and each POS receives credit / total credit of the system's
# corpus BLEU-4, so the per-POS points sum to that BLEU-4. Matching runs on spaCy
# word tokens, lowercased; the BLEU-4 being split is the table's corpus BLEU-4
# (metrics.slt_bleu_inputs).
#
# Gloss POS, which the gloss annotation does not carry:
#   csl      a gloss takes the POS of the identical reference word in its sentence;
#            glosses without one are left untagged (the paper's 4,551 of 9,002 tokens).
#   phoenix  glosses are upper-case German citation forms. A gloss takes the POS of
#            the reference word or lemma it spells (AE/OE/UE read as ä/ö/ü); the
#            rest take spaCy's tag in the gloss line, and IX (pointing) is PRON.
#            The paper's Phoenix gloss row came from a gloss-text alignment outside
#            this repository; this rule reproduces it approximately (4,121 tagged
#            tokens against 4,144; function-word rows within a few tokens).
#
# Kept as in the paper's run: on CSL-Daily, punctuation tokens take part in the
# matching and carry their own PUNCT credit (the Phoenix references have none).
#
# INPUT:  results/main/slt_predictions/<model>/ablation_predictions/<dataset>/baseline.json
#         (not released; decode with ablation_predictions.py), the gloss annotation
#         (BEYONDBLEU_SLT_PHOENIX_ANNOTATIONS / BEYONDBLEU_SLT_CSLDAILY_LABELS), and
#         spaCy de_dep_news_trf / zh_core_web_trf.
# OUTPUT: results/main/pos_bleu_attribution/{pos_distributions,bleu_attribution}.csv
#         (Phoenix-2014T; CSL-Daily under csl/)
#
# USAGE:
#   python src/experiments/slt/build_pos_bleu_attribution.py --dataset phoenix
#   python src/experiments/slt/build_pos_bleu_attribution.py --dataset csl
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

import pandas as pd  # noqa: E402

import slt_corpus as sc  # noqa: E402  # type: ignore[import-not-found]
from metrics import corpus_bleu, slt_bleu_inputs  # noqa: E402  # type: ignore[import-not-found]

SPACY_MODEL = {"phoenix": "de_dep_news_trf", "csl": "zh_core_web_trf"}
# bleu_attribution.csv / pos_distributions.csv labels, as pos_bleu_attribution.MODEL_SHORT
# reads them (they name the checkpoints of the paper's run).
LABELS = {
    "phoenix": {"c2rl": "C2RL/s0", "fla_llm": "FlaLLM 1.8/s0", "gfslt_vlp": "GFSLT 3.1",
                "cico": "GFSLT-Cico 4.2/s0", "signcl": "SignCL 3.1/s0", "singlestream": "SingleStream"},
    "csl": {"c2rl": "C2RL", "fla_llm": "FlaLLM 4.6", "gfslt_vlp": "GFSLT-VLP",
            "cico": "CiCo", "signcl": "SignCL", "singlestream": "SingleStream"},
}
# Tokens dropped before matching: SPACE always, PUNCT on Phoenix (see header).
DROP = {"phoenix": {"SPACE", "PUNCT"}, "csl": {"SPACE"}}
# Tags left out of the POS distributions.
EXCLUDE_DIST = {"PUNCT", "X", "SPACE"}

Tok = Tuple[str, str, str]   # (text, lemma, pos)


def tag_all(nlp, texts: List[str], drop: set) -> Dict[str, List[Tok]]:
    uniq = sorted({t for t in texts if t})
    out = {}
    for text, doc in zip(uniq, nlp.pipe(uniq, batch_size=64)):
        out[text] = [(t.text, t.lemma_, t.pos_) for t in doc if t.pos_ not in drop]
    return out


def _umlaut(g: str) -> str:
    g = g.lower()
    for a, b in (("ae", "ä"), ("oe", "ö"), ("ue", "ü")):
        g = g.replace(a, b)
    return g


def gloss_pos(dataset: str, nlp, glosses: List[str], ref_toks: List[List[Tok]]) -> Counter:
    counts: Counter = Counter()
    if dataset == "csl":
        for gl, rt in zip(glosses, ref_toks):
            w2p: Dict[str, str] = {}
            for text, _, pos in rt:
                w2p.setdefault(text, pos)
            for g in gl.split():
                if g in w2p:
                    counts[w2p[g]] += 1
        return counts
    lines = [_umlaut(g) for g in glosses]
    for gl, line_doc, rt in zip(glosses, nlp.pipe(lines, batch_size=64), ref_toks):
        w2p, l2p = {}, {}
        for text, lemma, pos in rt:
            w2p.setdefault(text, pos)
            l2p.setdefault(lemma.lower(), pos)
        toks = gl.split()
        line_tags = [t.pos_ for t in line_doc] if len(line_doc) == len(toks) else None
        for i, g in enumerate(toks):
            if g.startswith("IX"):
                counts["PRON"] += 1
                continue
            n = _umlaut(g)
            pos = w2p.get(n) or l2p.get(n)
            if pos is None:
                pos = line_tags[i] if line_tags else nlp(n)[0].pos_
            counts[pos] += 1
    return counts


def _ngrams(toks: List[Tok], n: int):
    ws = [t[0].lower() for t in toks]
    return [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]


def attribute(label: str, bleu: float, pairs: List[Tuple[List[Tok], List[Tok]]]) -> List[Dict]:
    credit: Dict[str, float] = defaultdict(float)
    tokens: Dict[str, int] = defaultdict(int)
    hit: Dict[str, int] = defaultdict(int)
    for hyp, ref in pairs:
        if not hyp or not ref:
            continue
        matched = [False] * len(hyp)
        for t in hyp:
            tokens[t[2]] += 1
        for n in (1, 2, 3, 4):
            remaining = Counter(_ngrams(ref, n))
            for i, g in enumerate(_ngrams(hyp, n)):
                if remaining.get(g, 0) > 0:
                    remaining[g] -= 1
                    for j in range(n):
                        credit[hyp[i + j][2]] += 1.0 / n
                        matched[i + j] = True
        for t, m in zip(hyp, matched):
            hit[t[2]] += m
    total = sum(credit.values()) or 1.0
    return [{"model": label, "bleu": round(bleu, 4), "pos": pos, "tokens": tokens[pos],
             "mean_attr": round(credit.get(pos, 0.0) / tokens[pos], 6),
             "total_attr": round(credit.get(pos, 0.0), 4),
             "bleu_pts": round(bleu * credit.get(pos, 0.0) / total, 4),
             # share of the POS's tokens inside at least one matched n-gram
             "match_rate": round(hit[pos] / tokens[pos], 6)}
            for pos in sorted(tokens) if tokens[pos]]


def _dist_rows(source: str, counts: Counter) -> List[Dict]:
    counts = Counter({p: c for p, c in counts.items() if p not in EXCLUDE_DIST})
    total = sum(counts.values()) or 1
    return [{"source": source, "pos": p, "count": c, "proportion": c / total}
            for p, c in counts.most_common()]


def main() -> None:
    p = argparse.ArgumentParser(description="POS distributions + BLEU-4 attribution (Fig. bleuretention inputs).")
    p.add_argument("--dataset", choices=["phoenix", "csl"], default="phoenix")
    p.add_argument("--pred-root", type=Path, default=bootstrap.SLT_PREDICTIONS_DIR)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    ds = args.dataset
    out_dir = args.out_dir or (bootstrap.POS_BLEU_DIR / ("csl" if ds == "csl" else ""))

    preds: Dict[str, Dict[str, Dict]] = {}
    for model in LABELS[ds]:
        f = args.pred_root / model / "ablation_predictions" / ds / "baseline.json"
        bootstrap.require(f, f"{model} {ds} baseline predictions")
        preds[model] = {r["sample_id"]: r for r in json.loads(f.read_text(encoding="utf-8"))["predictions"]}

    import spacy
    nlp = spacy.load(SPACY_MODEL[ds], disable=["parser", "ner"])
    # CSL hypotheses are emitted character-spaced; tag them as written Chinese.
    hyp_text = (lambda s: "".join(s.split())) if ds == "csl" else (lambda s: s)
    texts = [r["reference"] for rows in preds.values() for r in rows.values()]
    texts += [hyp_text(r["prediction"]) for rows in preds.values() for r in rows.values()]
    print(f"[{ds}] tagging {len(set(texts))} strings with {SPACY_MODEL[ds]} ...", flush=True)
    tags = tag_all(nlp, texts, DROP[ds])

    test = sc.load_split(ds, "test")
    ref_by_id = next(iter(preds.values()))
    ref_toks = [tags.get(ref_by_id[s.sid]["reference"], []) if s.sid in ref_by_id else [] for s in test]

    dist: List[Dict] = []
    ref_counts = Counter(t[2] for s in test if s.sid in ref_by_id
                         for t in tags.get(ref_by_id[s.sid]["reference"], []))
    dist += _dist_rows("Reference", ref_counts)
    dist += _dist_rows("Gloss", gloss_pos(ds, nlp, [s.gloss for s in test], ref_toks))

    attr: List[Dict] = []
    for model, label in LABELS[ds].items():
        rows = list(preds[model].values())
        bleu = corpus_bleu(*slt_bleu_inputs(ds, [r["prediction"] for r in rows], [r["reference"] for r in rows]))
        pairs = [(tags.get(hyp_text(r["prediction"]), []), tags.get(r["reference"], [])) for r in rows]
        dist += _dist_rows(label, Counter(t[2] for h, _ in pairs for t in h))
        attr += attribute(label, bleu, pairs)
        print(f"  {label:18s} BLEU-4 {bleu:6.2f}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dist).to_csv(out_dir / "pos_distributions.csv", index=False)
    pd.DataFrame(attr).to_csv(out_dir / "bleu_attribution.csv", index=False)
    print(f"-> {out_dir / 'pos_distributions.csv'}\n-> {out_dir / 'bleu_attribution.csv'}")


if __name__ == "__main__":
    main()
