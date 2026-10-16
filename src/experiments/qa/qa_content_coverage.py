#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# qa_content_coverage.py: how much of a reference's CONTENT does the question
# bank actually interrogate? (Tab. questiongeneration; per-POS rows: Tab. qaposcov)
#
# The QA metric can only penalise a candidate for content its questions probe.
# This measures that reach directly, reusing the POS tagger of the SLT analyses: for each
# reference we take its CONTENT lemmas (pos_retention.CONTENT_POS, which counts PRON
# as content: a pronoun names a referent the signer had to express)
# and ask what fraction of them appear in the QA items generated from it (the
# question text together with its gold answer, lemmatised and pooled over POS, so a
# reference lemma counts as probed however the question happens to tag it).
#
#     coverage(s) = |content_lemmas(s) INTERSECT probe_lemmas(Q_s)| / |content_lemmas(s)|
#
# The FUNCTION-word counterpart is reported alongside as a contrast: the metric
# is designed to interrogate content and to leave the spoken-language function
# scaffolding (the part BLEU-4 over-rewards) largely unprobed.
#
# Distractors are deliberately EXCLUDED from the probe set: a distractor is a
# wrong reading, so its tokens are not content the question establishes.
#
# INPUT: one or more QC-admitted question banks (questions.jsonl), each line
#   {seg_id, reference, question, correct_answer, ...}, as written by
#   ablation_qa_vs_bleu.py and by the --dump-bank flag on the QA experiments.
# Needs spaCy + the language's model -> run in the `beyondbleu` env.
#
# OUTPUT (results/main/qa_content_coverage/):
#   coverage.json   per-bank aggregates + per-POS breakdown + per-reference rows
#   table.txt       the summary table (text + LaTeX)
#
# USAGE (the two SLT banks of Tab. questiongeneration):
#   python src/experiments/qa/qa_content_coverage.py \
#       --bank PHOENIX14T:de:results/main/ablation_qa_vs_bleu/qwen2.5-32b/questions.jsonl \
#       --bank CSL-Daily:zh:results/main/ablation_qa_vs_bleu_csl/qwen2.5-32b/questions.jsonl
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402  (sets sys.path + data paths; must import first)

from pos_retention import CONTENT_POS, FUNCTION_POS, PosTagger  # noqa: E402  # type: ignore[import-not-found]

OUT_DIR = bootstrap.REPO / "results" / "main" / "qa_content_coverage"
TAG_CACHE = bootstrap.REPO / "results" / "pos_tok_cache.json"   # shared with the POS experiments

# spaCy model per language: the LARGE pipeline everywhere, except German, which keeps
# the transformer model used by the SLT POS analyses (Figs. bleuretention, structdiff) so
# the numbers are directly comparable with them. Korean has no installed pipeline, so PAWS-X ko is out of scope.
# The model actually used is recorded per bank in coverage.json.
SPACY_MODEL = {"de": "de_dep_news_trf", "en": "en_core_web_lg", "zh": "zh_core_web_lg",
               "fr": "fr_core_news_lg", "es": "es_core_news_lg", "fi": "fi_core_news_lg",
               "ru": "ru_core_news_lg", "sv": "sv_core_news_lg", "ja": "ja_core_news_lg"}


def tag_cache_for(lang: str) -> Path:
    """The PosTagger cache is keyed by sentence text ALONE, so a single file must never
    mix taggers. German reuses the SLT POS cache (same model); every other language gets
    its own file."""
    return TAG_CACHE if lang == "de" else (OUT_DIR / f"pos_tok_cache_{lang}.json")


def load_bank(path: Path) -> Dict[str, Dict]:
    """questions.jsonl -> {seg_id: {reference, items: [{question, correct_answer}]}}."""
    by_seg: Dict[str, Dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        if "reference" not in q:
            raise SystemExit(f"{path} is a released bank (ref_sha256, no reference text); "
                             "coverage needs the references. Pass the bank a --rerun wrote "
                             "under results/.")
        seg = by_seg.setdefault(q["seg_id"], {"reference": q["reference"], "items": []})
        seg["items"].append({"question": q["question"], "correct_answer": q["correct_answer"]})
    return by_seg


def lemmas_by_pos(tagger: PosTagger, text: str) -> Dict[str, Set[str]]:
    by_pos: Dict[str, Set[str]] = {}
    for lemma, pos in tagger.tag_tokens(text):
        by_pos.setdefault(pos, set()).add(lemma)
    return by_pos


def pooled_lemmas(tagger: PosTagger, texts: List[str]) -> Set[str]:
    """All lemmas over a set of texts, pooled across POS: a reference token counts
    as probed however the question happens to tag it."""
    out: Set[str] = set()
    for t in texts:
        out.update(lemma for lemma, _ in tagger.tag_tokens(t))
    return out


def coverage_one(ref_by_pos: Dict[str, Set[str]], probe: Set[str],
                 pos_list) -> Tuple[Optional[float], Dict[str, Optional[float]]]:
    """(overall coverage over pos_list, per-POS coverage). None where the reference
    has no token of that POS."""
    per_pos: Dict[str, Optional[float]] = {}
    hit = tot = 0
    for pos in pos_list:
        rp = ref_by_pos.get(pos, set())
        per_pos[pos] = (len(rp & probe) / len(rp)) if rp else None
        hit += len(rp & probe)
        tot += len(rp)
    return (hit / tot if tot else None), per_pos


def score_bank(name: str, lang: str, path: Path, tagger: PosTagger) -> Dict:
    by_seg = load_bank(path)
    # Pre-tag everything in one batched pass (spaCy transformer models are slow
    # one sentence at a time).
    texts: List[str] = []
    for seg in by_seg.values():
        texts.append(seg["reference"])
        for it in seg["items"]:
            texts += [it["question"], it["correct_answer"]]
    tagger.tag_many(texts)

    # Two probe sets per reference:
    #   item = the question text together with its gold answer (the content the item
    #          engages at all);
    #   ans  = the gold answer alone (the content the metric actually SCORES; a
    #          candidate is only penalised through what an answer asserts).
    # Function-word coverage is only interpretable under `ans`: questions are natural
    # sentences and unavoidably reuse the target language's function scaffolding, so
    # the `item` function figure is inflated by question phrasing, not by probing.
    rows: List[Dict] = []
    vals: Dict[str, List[float]] = {k: [] for k in
                                    ("item_content", "item_function", "ans_content", "ans_function")}
    per_pos_acc: Dict[str, Dict[str, List[float]]] = {"item": {}, "ans": {}}
    for seg_id, seg in by_seg.items():
        ref_by_pos = lemmas_by_pos(tagger, seg["reference"])
        probes = {
            "item": pooled_lemmas(tagger, [t for it in seg["items"]
                                           for t in (it["question"], it["correct_answer"])]),
            "ans": pooled_lemmas(tagger, [it["correct_answer"] for it in seg["items"]]),
        }
        row = {"seg_id": seg_id, "n_q": len(seg["items"]),
               "n_content": sum(len(ref_by_pos.get(p, set())) for p in CONTENT_POS)}
        for pk, probe in probes.items():
            for group, pos_list in (("content", CONTENT_POS), ("function", FUNCTION_POS)):
                v, per_pos = coverage_one(ref_by_pos, probe, pos_list)
                if v is not None:
                    vals[f"{pk}_{group}"].append(v)
                row[f"{pk}_{group}_cov"] = round(v, 4) if v is not None else None
                for pos, pv in per_pos.items():
                    if pv is not None:
                        per_pos_acc[pk].setdefault(pos, []).append(pv)
        rows.append(row)

    def agg(vs):
        return {"mean": round(statistics.mean(vs), 4),
                "sd": round(statistics.pstdev(vs), 4),
                "n": len(vs)} if vs else None

    return {
        "name": name, "lang": lang, "bank": bootstrap.portable(path),
        "n_refs": len(by_seg), "n_questions": sum(len(s["items"]) for s in by_seg.values()),
        "content": agg(vals["item_content"]), "function": agg(vals["item_function"]),
        "ans_content": agg(vals["ans_content"]), "ans_function": agg(vals["ans_function"]),
        "per_pos": {p: (round(statistics.mean(v), 4) if v else None)
                    for p, v in sorted(per_pos_acc["item"].items())},
        "per_pos_ans": {p: (round(statistics.mean(v), 4) if v else None)
                        for p, v in sorted(per_pos_acc["ans"].items())},
        "rows": rows,
    }


def render_text(results: List[Dict]) -> str:
    w = max(len(r["name"]) for r in results) + 2

    def cell(a):
        return "{:.1f}% ± {:.1f}".format(a["mean"] * 100, a["sd"] * 100) if a else "-"

    lines = ["Coverage of the reference's lemmas by the questions generated from it.",
             "  item = question text + gold answer      ans = gold answer only",
             "",
             f"{'Bank':<{w}}{'Lang':<6}{'Refs':>7}{'Quest.':>8}"
             f"{'item/content':>15}{'item/function':>16}{'ans/content':>15}{'ans/function':>15}"]
    lines.insert(3, "-" * len(lines[-1]))
    for r in results:
        lines.append(
            f"{r['name']:<{w}}{r['lang']:<6}{r['n_refs']:>7}{r['n_questions']:>8}"
            f"{cell(r['content']):>15}{cell(r['function']):>16}"
            f"{cell(r['ans_content']):>15}{cell(r['ans_function']):>15}")
    for key, title in (("per_pos", "item = question + gold answer"),
                       ("per_pos_ans", "ans = gold answer only")):
        poss = [p for p in CONTENT_POS + FUNCTION_POS
                if any(r[key].get(p) is not None for r in results)]
        lines += ["", f"Per-POS coverage, {title} (mean over references containing that POS)",
                  f"{'Bank':<{w}}" + "".join(f"{p:>8}" for p in poss)]
        for r in results:
            lines.append(f"{r['name']:<{w}}" + "".join(
                (f"{r[key][p]*100:>7.1f}%" if r[key].get(p) is not None else f"{'-':>8}")
                for p in poss))
    return "\n".join(lines)


def render_latex(results: List[Dict]) -> str:
    out = [r"\begin{tabular}{llrrrrr}", r"\toprule",
           r" & & & & \multicolumn{2}{c}{\textbf{Content cov.}} & \textbf{Function}\\",
           r"\cmidrule(lr){5-6}",
           r"\textbf{Benchmark} & \textbf{Lang} & $N_{\text{ref}}$ & $|Q|$ "
           r"& item & answer & answer\\", r"\midrule"]

    def cell(a):
        return f"${a['mean']*100:.1f}\\pm{a['sd']*100:.1f}$" if a else "---"

    for r in results:
        out.append(f"{r['name']} & {r['lang']} & {r['n_refs']:,} & {r['n_questions']:,} "
                   f"& {cell(r['content'])} & {cell(r['ans_content'])} "
                   f"& {cell(r['ans_function'])} \\\\".replace(",", "{,}"))
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Content-word coverage of QA question banks (POS-based).")
    p.add_argument("--bank", action="append", required=True, metavar="NAME:LANG:PATH",
                   help="A question bank to score, e.g. "
                        "'PHOENIX14T:de:results/main/ablation_qa_vs_bleu/qwen2.5-32b/questions.jsonl'. "
                        "Repeatable.")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    specs = []
    for spec in args.bank:
        name, lang, path = spec.split(":", 2)
        if lang not in SPACY_MODEL:
            raise SystemExit(f"No spaCy model registered for {lang!r} "
                             f"(have: {sorted(SPACY_MODEL)}).")
        specs.append((name, lang, Path(path)))

    results = []
    # One tagger per language (loading a transformer model is expensive).
    for lang in dict.fromkeys(l for _, l, _ in specs):
        args.out_dir.mkdir(parents=True, exist_ok=True)
        tagger = PosTagger(SPACY_MODEL[lang], cache_path=tag_cache_for(lang))
        for name, l, path in specs:
            if l != lang:
                continue
            print(f"[{name}/{lang}] scoring {path} ({SPACY_MODEL[lang]}) ...", flush=True)
            res = score_bank(name, lang, path, tagger)
            res["spacy_model"] = SPACY_MODEL[lang]
            results.append(res)
        tagger.save()

    text, latex = render_text(results), render_latex(results)
    (args.out_dir / "table.txt").write_text(text + "\n\n" + latex + "\n", encoding="utf-8")
    (args.out_dir / "coverage.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + text)
    print(f"\n-> {args.out_dir/'table.txt'}\n-> {args.out_dir/'coverage.json'}")


if __name__ == "__main__":
    main()
