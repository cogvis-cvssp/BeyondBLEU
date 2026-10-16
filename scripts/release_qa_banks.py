#!/usr/bin/env python3
"""Release the experiments' question banks without reference text.

The experiments write their banks next to their results, with the reference sentence
each question was generated from. Those sentences belong to the benchmarks (Phoenix-
2014T, CSL-Daily, WMT, OpusParcus, PAWS-X) and are not redistributed. The released
copy replaces `reference` with `ref_sha256`, the SHA-256 of the exact UTF-8 reference
string, so a user holding the benchmark can verify that their reference is the one a
question was generated from (`ablation_qa_vs_bleu.py --bank` does this). Everything
else (question, options, gold index, ids) is kept as written.

    python scripts/release_qa_banks.py     # data/qa_banks/*.jsonl.gz + results/**/qa_bank.jsonl.gz

Run it after a --rerun that regenerated a bank. Missing sources are reported and skipped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "qa_evaluation" / "pipeline"))
from bank_io import ref_sha256, write_bank  # noqa: E402
RES = REPO / "results" / "main"
OUT = REPO / "data" / "qa_banks"
TEACHER = "qwen2.5-32b"


def release_row(q: dict) -> dict:
    out = {}
    for k, v in q.items():
        if k == "reference":
            out["ref_sha256"] = ref_sha256(v)
        elif k == "source":          # always empty in these banks; never ship source text
            continue
        else:
            out[k] = v
    return out


# One bank per dataset in data/qa_banks/ (several source files merge into one; each
# row's `set` names its language or test set). The sweep and stability banks are
# experiment by-products: their hashed copies sit next to their results as
# qa_bank.jsonl.gz. Everything is gzipped (GitHub caps files at 100 MB).
def data_banks():
    """(released file, [source files]) for the one bank per dataset."""
    yield "phoenix.jsonl.gz", [RES / "ablation_qa_vs_bleu" / TEACHER / "questions.jsonl"]
    yield "csl.jsonl.gz", [RES / "ablation_qa_vs_bleu_csl" / TEACHER / "questions.jsonl"]
    yield "opusparcus.jsonl.gz", sorted((RES / "opusparcus_quality" / TEACHER).glob("questions_*.jsonl"))
    yield "pawsx.jsonl.gz", sorted((RES / "pawsx_meaning_flip" / TEACHER).glob("questions_*.jsonl"))
    yield "wmt.jsonl.gz", sorted((RES / "metric_agreement_history" / TEACHER / "banks").glob("questions_*.jsonl"))


def result_banks():
    """Run directories whose bank is released next to its results."""
    for run in ("ablation_qa_vs_bleu", "ablation_qa_vs_bleu_csl"):
        yield RES / run / f"{TEACHER}-corruption"
    for r in sorted((RES / "qa_stability").glob("run*")):
        for ds in ("phoenix", "csl"):
            yield r / ds / TEACHER


def _read(src: Path):
    return [release_row(json.loads(l)) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    missing = []
    for name, srcs in data_banks():
        rows = [r for src in srcs if src.is_file() for r in _read(src)]
        if not rows:
            missing.append(name)
            continue
        write_bank(OUT / name, rows)
        print(f"  {OUT.relative_to(REPO) / name}: {len(rows):,} questions from {len(srcs)} file(s)")
    for rd in result_banks():
        src = rd / "questions.jsonl"
        if not src.is_file():
            missing.append(str(src.relative_to(REPO)))
            continue
        write_bank(rd / "qa_bank.jsonl.gz", _read(src))
    if missing:
        print(f"skipped {len(missing)} missing source(s), e.g. {missing[0]}", file=sys.stderr)


if __name__ == "__main__":
    main()
