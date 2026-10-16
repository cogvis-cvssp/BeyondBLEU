#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# build_pack_opusparcus.py: a STAGE-1-ONLY annotation pack from a finished
# OpusParcus run.
#
# prepare_samples.py is Phoenix-only by construction: its pools B and C need SLT
# system hypotheses (stage 5) and a traced run (stages 2/2b/4), neither of which
# OpusParcus has. Unit extraction needs neither. So this builds just the stage-1
# items, replaying the shipped extract_units against a COPY of the run's cache:
# no LLM calls, and no interleaved writes with a run still in flight.
#
# References are drawn from results.json, not from the bank, so a reference that
# yielded NO units can be sampled. Those are the extraction failures, and sampling
# only the bank would define them out of the measurement.
#
#   python src/experiments/human_eval/build_pack_opusparcus.py --lang en --n 10
# -----------------------------------------------------------------------------

import argparse, json, random, shutil, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
import bootstrap  # noqa: F401,E402

from teacher_primitives import LLMCache, VLLM_BASE_URL        # noqa: E402
from registry import load_prompt_set, unit_prompt_texts       # noqa: E402
from unit_pipeline import extract_units                       # noqa: E402

HERE = Path(__file__).resolve().parent
PACKS = bootstrap.REPO / "evaluation" / "human_eval" / "packs"
RUN = REPO / "results" / "main" / "opusparcus_quality" / "qwen2.5-32b"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-dir", type=Path, default=RUN)
    ap.add_argument("--model", default="qwen2.5-32b")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    res = json.loads((a.run_dir / "results.json").read_text(encoding="utf-8"))
    ds = [d for d in res["datasets"] if d.get("lang") == a.lang]
    if not ds:
        raise SystemExit(f"language {a.lang!r} not finalized in {a.run_dir/'results.json'} "
                         f"(have: {[d.get('lang') for d in res['datasets']]})")
    pairs = ds[0]["pairs"]

    seen, refs = set(), []
    for p in pairs:                       # one entry per reference, order preserved
        if p["reference"] not in seen:
            seen.add(p["reference"])
            refs.append((p["pid"], p["reference"], int(p.get("n_questions", 0) or 0)))
    picked = random.Random(a.seed).sample(refs, min(a.n, len(refs)))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    name = a.name or f"opusparcus_{a.lang}_{stamp}"
    out = PACKS / name
    out.mkdir(parents=True, exist_ok=True)

    work = out / "cache_snapshot.jsonl"   # copy: the run may still be appending
    shutil.copy2(a.run_dir / "cache.jsonl", work)
    cache = LLMCache(work, url=VLLM_BASE_URL)
    prompts = unit_prompt_texts(load_prompt_set(a.lang))
    before = cache.misses

    items = []
    for i, (pid, ref, nq) in enumerate(picked, 1):
        units = extract_units(cache, a.model, ref, prompts["extract_units"],
                              prompts.get("extract_verbs"), prompts.get("extract_participants"))
        items.append({
            "item_id": f"P{i:04d}", "seg_id": pid, "reference": ref, "lang": a.lang,
            "units": [{"unit_id": f"{pid}#u{j}", "unit": u["unit"], "position": u["position"]}
                      for j, u in enumerate(units, 1)],
            "n_admitted": nq,
        })
    misses = cache.misses - before

    meta = {"pack_id": f"{name}", "mode": "stage1-only", "dataset": "opusparcus",
            "lang": a.lang, "teacher": a.model, "built": stamp,
            "source_run": str(a.run_dir), "seed": a.seed,
            "prompt_set": sorted(prompts), "teacher_calls_issued": misses}
    stages = {"unit_extraction": items, "question_generation": [], "repetition": [],
              "answer_options": [], "gating": [], "answer_quality": []}
    (out / "pack.json").write_text(json.dumps({"meta": meta, "stages": stages},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
    nu = sum(len(x["units"]) for x in items)
    lines = [f"pack {name}  (stage1-only, opusparcus/{a.lang})", "",
             f"  unit_extraction        {len(items):>5} items",
             f"  spans to judge         {nu:>5}",
             f"  mean units/reference   {nu/len(items):>5.2f}",
             f"  references with 0 units{sum(1 for x in items if not x['units']):>5}",
             f"  LLM calls issued       {misses:>5}"]
    (out / "pack_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out/'pack.json'}")


if __name__ == "__main__":
    main()
