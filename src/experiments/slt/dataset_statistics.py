#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# dataset_statistics.py: the corpus statistics of Appendix "Sign language benchmarks".
#
# Phoenix-2014T is counted in whitespace tokens of the lowercased references,
# CSL-Daily in characters (Chinese is written unspaced); glosses are whitespace
# tokens of the gloss annotation. OOV is the share of test tokens (characters) whose
# type never occurs in the training references. Segments with an empty target are
# dropped by the corpus loader (one CSL-Daily training row).
#
# INPUT:  the benchmarks' annotation files (BEYONDBLEU_SLT_PHOENIX_ANNOTATIONS,
#         BEYONDBLEU_SLT_CSLDAILY_LABELS), read by src/data/dataloaders/slt_corpus.py
# OUTPUT: results/appendix/dataset_statistics/statistics.txt
#
# USAGE:
#   python src/experiments/slt/dataset_statistics.py
# -----------------------------------------------------------------------------

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents
                            if (p / "src" / "bootstrap.py").exists())))  # locate src/
import bootstrap  # noqa: E402

import slt_corpus as sc  # noqa: E402  # type: ignore[import-not-found]

OUT = bootstrap.REPO / "results" / "appendix" / "dataset_statistics" / "statistics.txt"
SPLITS = ("train", "dev", "test")


def units(dataset: str, text: str):
    """Phoenix: lowercased whitespace tokens; CSL-Daily: characters."""
    if dataset == "csl":
        return [c for c in text if not c.isspace()]
    return text.strip().removesuffix(" .").lower().split()


def stats(dataset: str):
    seg = {s: sc.load_split(dataset, s) for s in SPLITS}
    unit = "characters" if dataset == "csl" else "tokens"
    test = [units(dataset, s.text) for s in seg["test"]]
    train_types = {u for s in seg["train"] for u in units(dataset, s.text)}
    tc = Counter(u for x in test for u in x)
    oov_tokens = sum(c for u, c in tc.items() if u not in train_types)
    gl_test = Counter(g for s in seg["test"] for g in s.gloss.split())
    gl_train = {g for s in seg["train"] for g in s.gloss.split()}
    n = len(test)
    return [
        f"segments            {sum(len(v) for v in seg.values()):,}  "
        f"({' / '.join(f'{len(seg[s]):,}' for s in SPLITS)} train/dev/test)",
        f"test {unit:11s}    {sum(tc.values()):,} over {len(tc):,} types, {sum(tc.values()) / n:.1f} per sentence",
        f"test glosses        {sum(gl_test.values()):,} over {len(gl_test):,} types "
        f"(training gloss vocabulary {len(gl_train):,})",
        f"training types      {len(train_types):,}; test types unseen in training "
        f"{sum(1 for u in tc if u not in train_types)}",
        f"OOV rate            {100 * oov_tokens / sum(tc.values()):.2f}% of test {unit}",
        f"distinct references {len({''.join(x) if dataset == 'csl' else ' '.join(x) for x in test}):,} of {n:,}",
    ]


def main() -> None:
    lines = []
    for ds, name in (("phoenix", "Phoenix-2014T"), ("csl", "CSL-Daily")):
        lines += [name] + ["  " + line for line in stats(ds)] + [""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines) + f"-> {OUT}")


if __name__ == "__main__":
    main()
