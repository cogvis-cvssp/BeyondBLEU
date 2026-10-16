from __future__ import annotations

# -----------------------------------------------------------------------------
# bank_io.py: reading question banks with or without their reference text.
#
# The experiments write banks with the reference sentence each question was generated
# from. The released banks (data/qa_banks/) replace it with `ref_sha256`, since the
# sentences belong to the benchmarks. A bank row is valid only for the exact reference
# it came from, so both forms are checked against the caller's own reference string.
# -----------------------------------------------------------------------------

import gzip
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple


def ref_sha256(text: str) -> str:
    """SHA-256 of the exact UTF-8 reference string, as stored in a released bank."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_bank(path: Path) -> List[Dict]:
    """Rows of a bank, .jsonl or .jsonl.gz (the released banks are gzipped)."""
    path = Path(path)
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]


def write_bank(path: Path, rows: List[Dict]) -> None:
    """Write a bank; a .gz path is gzipped with a fixed header, so reruns are byte-stable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def matches(q: Dict, reference: str) -> bool:
    if "reference" in q:
        return q["reference"] == reference
    return q.get("ref_sha256") == ref_sha256(reference)


def bind_bank(rows: List[Dict], refs: Dict[str, str]) -> Tuple[List[Dict], set]:
    """Keep the rows whose reference matches `refs` ({seg_id: reference}), with the
    caller's reference attached, so downstream code sees the usual `reference` field.
    Returns (bound rows, seg_ids present in `refs` whose reference differs)."""
    bound, differ = [], set()
    for q in rows:
        ref = refs.get(q["seg_id"])
        if ref is None:
            continue
        if matches(q, ref):
            row = {k: v for k, v in q.items() if k != "ref_sha256"}
            row["reference"] = ref
            bound.append(row)
        else:
            differ.add(q["seg_id"])
    return bound, differ
