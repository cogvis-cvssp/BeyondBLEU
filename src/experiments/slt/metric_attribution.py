#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# metric_attribution.py: content vs function attribution of the gloss/text words, of
# BLEU-4 and of QA, per model.
#
# Rows (each split content | function):
#   Word distribution : GLOSS (sign input) and TEXT (spoken output) token fractions.
#   BLEU-4            : per model, share of BLEU-4 points from content vs function POS.
#   QA                : per model, share of correctly-answered baseline questions whose
#                       answer is content vs function POS.
# The QA rows drive the content|function bars under Figs. qaretheat and
# maskvariantsretentions (ablation_qa_retention_heatmap.py).
#
# Inputs: results/main/pos_bleu_attribution/{pos_distributions,bleu_attribution}.csv,
#         results/main/ablation_qa_vs_bleu/<llm>/{results.json,questions.jsonl,cache.jsonl}.
# QA attribution replays the baseline answers from the CACHE (no server needed if the
# baseline was already answered). Needs spaCy (de / zh) -> run in the SLT env (PY_SLT).
#
# OUTPUT: results/main/metric_attribution{,_csl}/attribution.json
#
# USAGE:
#   python src/experiments/slt/metric_attribution.py
#   python src/experiments/slt/metric_attribution.py --dataset csl
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

import pandas as pd  # noqa: E402

from metric_attribution import answer_category, content_function_split  # noqa: E402  # type: ignore[import-not-found]
from pos_bleu_attribution import MODEL_SHORT  # noqa: E402  # type: ignore[import-not-found]
from pos_retention import PosTagger  # noqa: E402  # type: ignore[import-not-found]
from slt_predictions import AblationPredictionsLoader  # noqa: E402  # type: ignore[import-not-found]

OUT_DIR = bootstrap.REPO / "results" / "main" / "metric_attribution"
POS_BLEU = bootstrap.POS_BLEU_DIR
# QA model key -> the same system name pos_bleu_attribution.MODEL_SHORT gives the
# BLEU-4 rows, so the two sections align.
QA_SHORT = {"gfslt_vlp": "GFSLT", "signcl": "SignCL", "cico": "CiCo",
            "fla_llm": "Fla-LLM", "c2rl": "C2RL", "singlestream": "SingleStream"}
# Display order of the BLEU-4 rows.
_ORDER = list(dict.fromkeys(MODEL_SHORT.values()))
# The LLM run whose baseline answers are replayed (the corruption run scores the same
# baseline again; reading both would double every QA row).
DEFAULT_TEACHER = "qwen2.5-32b"


def _word_rows(pos_dist_csv):
    df = pd.read_csv(pos_dist_csv)
    rows = []
    for src, label in [("Gloss", "Gloss (input)"), ("Reference", "Text (output)")]:
        counts = df[df["source"] == src].set_index("pos")["count"].to_dict()
        c, f = content_function_split({str(k): float(v) for k, v in counts.items()})
        rows.append({"label": label, "content": c, "function": f, "section": "Word distribution"})
    return rows


def _bleu_rows(bleu_csv):
    df = pd.read_csv(bleu_csv)
    rows = []
    for label, grp in df.groupby("model"):
        counts = {str(r["pos"]): float(r["bleu_pts"]) for _, r in grp.iterrows()}
        c, f = content_function_split(counts)
        rows.append({"label": MODEL_SHORT.get(label, label), "content": c, "function": f,
                     "section": "BLEU-4 attribution"})
    rows.sort(key=lambda r: _ORDER.index(r["label"]) if r["label"] in _ORDER else 99)
    return rows


def _qa_rows(qa_dir, pred_root, dataset, tagger):
    """Per-model QA attribution by replaying the baseline answers from the cache of the
    single LLM run in qa_dir."""
    import teacher_primitives as B  # type: ignore
    from teacher_primitives import LLMCache, VLLM_BASE_URL  # type: ignore
    from answer_generation import answer_bank  # type: ignore
    from registry import load_prompt_set  # type: ignore
    from bank_io import bind_bank, read_bank  # type: ignore

    loader = AblationPredictionsLoader(pred_root, dataset=dataset)
    rows = []
    run = Path(qa_dir) / "results.json"
    rd = run.parent
    meta = json.loads(run.read_text()).get("meta", {})
    model = meta.get("model")
    prompts = load_prompt_set(meta.get("lang", "de"))
    B.VLLM_REASONING_EFFORT = meta.get("effort", "low")
    qpath = rd / "questions.jsonl"         # written by a rerun; else the released copy
    if qpath.is_file():
        bank = read_bank(qpath)
    else:                                  # the main bank in data/, others beside their run
        released = rd / "qa_bank.jsonl.gz" if (rd / "qa_bank.jsonl.gz").is_file() \
            else bootstrap.QA_BANKS_DIR / f"{dataset}.jsonl.gz"
        bank, _ = bind_bank(read_bank(released), loader.references(loader.models()[0]))
    # Batch through nlp.pipe FIRST: tag_tokens() alone would run one transformer
    # forward pass per answer, which on a 6k-question bank costs tens of minutes.
    tagger.tag_many([q["correct_answer"] for q in bank])
    cats = {q["qid"]: answer_category([p for _, p in tagger.tag_tokens(q["correct_answer"])])
            for q in bank}
    for res_model in json.loads(run.read_text())["models"]:
        mdl = res_model["model"]
        base = loader.predictions(mdl, "baseline")
        seg = {q["seg_id"]: {"cand": base[q["seg_id"]]} for q in bank if q["seg_id"] in base}
        bank_c = [q for q in bank if q["seg_id"] in seg]
        cache = LLMCache(rd / "cache.jsonl", VLLM_BASE_URL, backend=meta.get("backend", "vllm"))
        ans = answer_bank(cache, model, prompts.answerer, 6, bank_c, seg, ["cand"], 48,
                          desc=f"QA-attr {mdl}")
        cache.close()
        pts = {"content": 0, "function": 0}
        missing = 0
        for q in bank_c:
            chosen = ans.get((q["qid"], "cand"))
            if chosen is None:
                missing += 1
            elif chosen == q["gold_index"]:            # correctly answered on baseline
                pts[cats[q["qid"]]] += 1
        tot = pts["content"] + pts["function"]
        if tot:
            rows.append({"label": QA_SHORT.get(mdl, mdl),
                         "content": pts["content"] / tot * 100,
                         "function": pts["function"] / tot * 100,
                         "section": "QA attribution"})
        if missing:
            print(f"  [QA-attr {mdl}] {missing}/{len(bank_c)} answers not in cache "
                  f"(server was needed), excluded.", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Content-vs-function attribution: words, BLEU-4, QA.")
    p.add_argument("--dataset", choices=["phoenix", "csl"], default="phoenix")
    # Every per-dataset default below follows --dataset.
    p.add_argument("--pos-dist-csv", type=Path, default=None, help="default: per --dataset")
    p.add_argument("--bleu-csv", type=Path, default=None, help="default: per --dataset")
    p.add_argument("--qa-dir", type=Path, default=None,
                   help="QA run dir holding results.json (default: "
                        "results/main/ablation_qa_vs_bleu[_csl]/<--teacher>).")
    p.add_argument("--teacher", default=DEFAULT_TEACHER,
                   help=f"LLM run subdir (default: {DEFAULT_TEACHER}).")
    p.add_argument("--pred-root", type=Path, default=bootstrap.SLT_PREDICTIONS_DIR)
    p.add_argument("--spacy-model", default=None,
                   help="Tagger for the ANSWER spans; must match the dataset's target "
                        "language (phoenix: de_dep_news_trf, csl: zh_core_web_trf).")
    p.add_argument("--pos-cache", type=Path, default=None,
                   help="Tagger cache path (default: results/pos_tok_cache[_<dataset>].json). "
                        "Keep one per language: the cache is keyed by sentence text only, so "
                        "sharing it across taggers would serve German tags for Chinese.")
    p.add_argument("--no-qa", action="store_true", help="Skip the QA rows (words + BLEU only).")
    p.add_argument("--out-dir", type=Path, default=None, help="default: per --dataset")
    args = p.parse_args()
    csl = args.dataset == "csl"
    res_dir = POS_BLEU / "csl" if csl else POS_BLEU
    args.pos_dist_csv = args.pos_dist_csv or res_dir / "pos_distributions.csv"
    args.bleu_csv = args.bleu_csv or res_dir / "bleu_attribution.csv"
    args.qa_dir = args.qa_dir or bootstrap.REPO / "results" / "main" / (
        "ablation_qa_vs_bleu_csl" if csl else "ablation_qa_vs_bleu") / args.teacher
    args.spacy_model = args.spacy_model or ("zh_core_web_trf" if csl else "de_dep_news_trf")
    args.out_dir = args.out_dir or (OUT_DIR.parent / "metric_attribution_csl" if csl else OUT_DIR)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pos_cache = args.pos_cache or (bootstrap.REPO / "results" / (
        "pos_tok_cache.json" if args.dataset == "phoenix"
        else f"pos_tok_cache_{args.dataset}.json"))

    rows = _word_rows(args.pos_dist_csv) + _bleu_rows(args.bleu_csv)
    if not args.no_qa and (args.qa_dir / "results.json").exists():
        tagger = PosTagger(args.spacy_model, cache_path=pos_cache)
        rows += _qa_rows(args.qa_dir, args.pred_root, args.dataset, tagger)
        tagger.save()

    elif not args.no_qa:
        print(f"  [warn] no {args.qa_dir / 'results.json'}; QA rows skipped.")
    out = args.out_dir / "attribution.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
