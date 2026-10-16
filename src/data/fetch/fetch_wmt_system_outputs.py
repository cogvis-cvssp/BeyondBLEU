#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# fetch_wmt_system_outputs.py: (re)build the WMT 2011-2019 system-output corpus.
#
# WHY. The metric-agreement history (BLEU-4 vs QA per test set, per pair) needs no
# human judgments at all -- only a reference and several system outputs. That is what
# lets it run from 2011, a decade before MQM exists. This script assembles the
# pre-MQM half; 2020-2024 come from the MQM releases instead (see mqm_judgments.py),
# so that the history and the error-decomposition experiments share byte-identical
# reference strings and therefore one QA question-bank cache.
#
# COVERAGE (target pairs, verified from sacrebleu metadata):
#   en-de  2011-2024  <- the only pair with full coverage; the backbone series
#   en-ru  2013-2024
#   en-zh  2017-2024
#   zh-en  2017-2023
#   en-es  2011-2013, then 2024   (a 10-year gap -- not a usable series)
#   de-en  2011-2019 (9 yrs)   cs-en  2011-2018 (8)   ru-en  2013-2019 (7)
#   he-en  2023 only    ja-zh  2024 only   (single points, mechanism-only)
# So the long history is an en-de series with en-ru joining in 2013 and the Chinese
# pairs in 2017; there is no uniform 14-year multi-pair series.
#
# LAYOUT DISCOVERY. Every archive from 2011 on ships a `system-outputs` directory
#   <root>/{txt,plain,sgm}/system-outputs/<testset>/<pair>/<testset>.<system>.<id>.<pair>
# but the root name, the text subdir and the filename decorations all vary by year, so
# members are matched by PATTERN rather than by a hardcoded per-year path. Plain-text
# variants are preferred over SGM; SGM is parsed only when no plain variant exists.
#
# References come from sacrebleu, NOT from the archives: one canonical, consistently
# detokenised reference per (testset, pair) across every year, which matters because
# BLEU is computed against it.
#
# OUTPUT (idempotent; safe to re-run, skips what already exists):
#   <dest>/MANIFEST.json
#   <dest>/<testset>/<pair>/ref.<tgt>
#   <dest>/<testset>/<pair>/systems/<system>.<tgt>
#
# USAGE
#   python src/data/fetch/fetch_wmt_system_outputs.py                 # all years+pairs
#   python src/data/fetch/fetch_wmt_system_outputs.py --years 2017 2018
#   python src/data/fetch/fetch_wmt_system_outputs.py --pairs en-de --dry-run
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Archive per year. Sizes are approximate, for the --dry-run budget report.
ARCHIVES: Dict[int, Tuple[str, str, int]] = {
    2011: ("wmt11", "http://www.statmt.org/wmt11/wmt11-data.tar.gz", 135),
    2012: ("wmt12", "http://www.statmt.org/wmt12/wmt12-data.tar.gz", 37),
    2013: ("wmt13", "http://www.statmt.org/wmt13/wmt13-data.tar.gz", 58),
    2014: ("wmt14", "http://www.statmt.org/wmt14/submissions.tgz", 40),
    2015: ("wmt15", "http://www.statmt.org/wmt15/wmt15-submitted-data.tgz", 60),
    2016: ("wmt16", "http://data.statmt.org/wmt16/translation-task/"
                    "wmt16-submitted-data-v2.tgz", 46),
    2017: ("wmt17", "http://data.statmt.org/wmt17/translation-task/"
                    "wmt17-submitted-data-v1.0.tgz", 48),
    2018: ("wmt18", "http://data.statmt.org/wmt18/translation-task/"
                    "wmt18-submitted-data-v1.0.1.tgz", 221),
    2019: ("wmt19", "http://data.statmt.org/wmt19/translation-task/"
                    "wmt19-submitted-data-v3.tgz", 187),
}

# 2020+ deliberately absent: those outputs come from the MQM releases so the QA cache
# is shared with the decomposition experiment. WMT08-2010 are 404 at every known URL.

# Pairs whose TARGET language is registered in the prompt registry, so no new prompt
# work is needed. de-en / cs-en / ru-en are archive-era only (no MQM release covers
# them) but they roughly double the metric-agreement history, and de-en is a second 9-year
# backbone alongside en-de -- which matters because the agreement-vs-C:S regression
# is limited by the NUMBER OF DATASETS, not by segments per dataset.
DEFAULT_PAIRS = ['en-de', 'zh-en', 'en-zh', 'en-ru', 'en-es', 'de-en', 'cs-en', 'ru-en']
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # src/, for bootstrap
import bootstrap  # noqa: E402
DEFAULT_DEST = bootstrap.DATA_ROOT / "external" / "wmt" / "wmt-system-outputs"

# .../system-outputs/<testset>/<pair>/<filename>   (also accepts system_outputs)
_MEMBER = re.compile(
    r"(?P<flavour>txt|plain|sgm)/system[-_]outputs/(?P<testset>[^/]+)/"
    r"(?P<pair>[a-z]{2}-[a-z]{2})/(?P<fname>[^/]+)$")
_SEG = re.compile(r"<seg[^>]*>(.*?)</seg>", re.S | re.I)
_TRAILING_ID = re.compile(r"\.\d+$")
_FLAVOUR_RANK = {"txt": 0, "plain": 1, "sgm": 2}      # lower = preferred


def system_name(fname: str, testset: str, pair: str) -> str:
    """`newstest2017.online-B.0.en-tr` -> `online-B`.

    Strips the leading testset, the trailing language pair, any `.sgm` suffix and the
    trailing numeric submission id. The id is dropped so the same system keeps one
    name across years (WMT re-issues ids annually)."""
    n = fname
    for suffix in (".sgm", ".txt"):
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    for prefix in (f"{testset}.", f"{testset}-"):
        if n.startswith(prefix):
            n = n[len(prefix):]
    # The pair appears BEFORE the system name in 2011-2013 and AFTER it from 2014 on
    # (`newstest2011.en-de.copenhagen` vs `newstest2017.online-B.0.en-tr`), so strip
    # it from either end.
    for prefix in (f"{pair}.", f"{pair}-"):
        if n.startswith(prefix):
            n = n[len(prefix):]
    for suffix in (f".{pair}", f"-{pair}"):
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    n = _TRAILING_ID.sub("", n)
    return n or fname


def decode_lines(raw: bytes, is_sgm: bool) -> List[str]:
    """Segment lines from a member payload. SGM is parsed for <seg> content in document
    order; plain text is split on newlines."""
    text = raw.decode("utf-8", errors="replace")
    if is_sgm:
        return [" ".join(m.group(1).split()) for m in _SEG.finditer(text)]
    return [" ".join(l.split()) for l in text.split("\n") if l.strip() != ""]


def references(testset_key: str, pair: str) -> Optional[List[str]]:
    """Canonical reference for (sacrebleu testset key, pair), or None if absent."""
    try:
        from sacrebleu import dataset as D
    except ImportError:
        sys.exit("sacrebleu is required for references: pip install sacrebleu")
    ds = D.DATASETS.get(testset_key)
    if ds is None or pair not in ds.langpairs:
        return None
    try:
        refs = [tuple(x) if isinstance(x, (list, tuple)) else (x,)
                for x in ds.references(pair)]
    except Exception:                                   # noqa: BLE001
        return None
    return [" ".join(r[0].split()) for r in refs]


def download(url: str, dest: Path) -> Path:
    """Download `url` to `dest` unless already present (idempotent)."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"    cached: {dest.name} ({dest.stat().st_size // 1_000_000} MB)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"    downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:  # noqa: S310
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)
    print(f"    got {dest.stat().st_size // 1_000_000} MB")
    return dest


def harvest(archive: Path, pairs: List[str]) -> Dict[Tuple[str, str], Dict[str, List[str]]]:
    """Stream the archive once, returning {(testset, pair): {system: lines}}.

    Only members matching _MEMBER for a wanted pair are read, so the 221 MB archives
    do not need unpacking. Where a system appears in several flavours, the preferred
    one wins (txt > plain > sgm)."""
    want = set(pairs)
    best: Dict[Tuple[str, str, str], Tuple[int, List[str]]] = {}
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            m = _MEMBER.search(member.name)
            if not m or m.group("pair") not in want:
                continue
            testset, pair, fname = m.group("testset"), m.group("pair"), m.group("fname")
            flavour = m.group("flavour")
            if fname.startswith("."):                   # ._ AppleDouble junk
                continue
            sysname = system_name(fname, testset, pair)
            if not sysname or sysname.lower().startswith("ref"):
                continue                                # references come from sacrebleu
            key = (testset, pair, sysname)
            rank = _FLAVOUR_RANK[flavour]
            if key in best and best[key][0] <= rank:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            lines = decode_lines(fh.read(), is_sgm=(flavour == "sgm"))
            if lines:
                best[key] = (rank, lines)
    out: Dict[Tuple[str, str], Dict[str, List[str]]] = defaultdict(dict)
    for (testset, pair, sysname), (_, lines) in best.items():
        out[(testset, pair)][sysname] = lines
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description="Assemble WMT 2011-2019 system outputs + canonical references.")
    p.add_argument("--years", nargs="+", type=int, default=sorted(ARCHIVES),
                   choices=sorted(ARCHIVES))
    p.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS)
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                   help="Output root (default: the benchmarks datasets tree).")
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="Where archives are kept (default: <dest>/_archives).")
    p.add_argument("--keep-archives", action="store_true",
                   help="Keep the downloaded tarballs (default: delete after harvest).")
    p.add_argument("--dry-run", action="store_true",
                   help="Report the download budget and exit without fetching.")
    args = p.parse_args()

    cache = args.cache_dir or (args.dest / "_archives")
    if args.dry_run:
        total = sum(ARCHIVES[y][2] for y in args.years)
        print(f"Would fetch {len(args.years)} archives (~{total} MB) for pairs "
              f"{args.pairs}\n  dest: {args.dest}\n  cache: {cache}")
        for y in args.years:
            key, url, mb = ARCHIVES[y]
            print(f"    {y}  ~{mb:>4} MB  {url}")
        return

    args.dest.mkdir(parents=True, exist_ok=True)
    manifest_path = args.dest / "MANIFEST.json"
    manifest: Dict = {"source": "WMT translation-task submitted system outputs",
                      "reference_source": "sacrebleu canonical references",
                      "note": "2020+ outputs come from the MQM releases, not here.",
                      "testsets": {}}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.setdefault("testsets", {})
        except Exception:                               # noqa: BLE001
            pass

    skipped: List[str] = []
    for year in args.years:
        sb_key, url, _ = ARCHIVES[year]
        print(f"\n=== {year} ({sb_key}) ===")
        archive = download(url, cache / Path(url).name)
        try:
            groups = harvest(archive, args.pairs)
        except tarfile.TarError as e:
            print(f"    ARCHIVE UNREADABLE ({e}); skipped")
            skipped.append(f"{year}: unreadable archive")
            continue
        if not groups:
            print(f"    no system outputs matched pairs {args.pairs}")
        for (testset, pair), systems in sorted(groups.items()):
            ref = references(sb_key, pair)
            if ref is None:
                print(f"    {testset}/{pair}: no sacrebleu reference; skipped")
                skipped.append(f"{testset}/{pair}: no reference")
                continue
            # Length agreement is the correctness gate: a system file that does not
            # line up with the reference line-for-line cannot be scored per segment.
            good = {s: lines for s, lines in systems.items() if len(lines) == len(ref)}
            bad = {s: len(l) for s, l in systems.items() if len(l) != len(ref)}
            if not good:
                print(f"    {testset}/{pair}: 0/{len(systems)} systems align with "
                      f"{len(ref)}-line reference; skipped  (saw {sorted(set(bad.values()))})")
                skipped.append(f"{testset}/{pair}: no aligned systems")
                continue
            tgt = pair.split("-")[1]
            out_dir = args.dest / testset / pair
            (out_dir / "systems").mkdir(parents=True, exist_ok=True)
            (out_dir / f"ref.{tgt}").write_text("\n".join(ref) + "\n", encoding="utf-8")
            for sysname, lines in sorted(good.items()):
                safe = sysname.replace("/", "_")
                (out_dir / "systems" / f"{safe}.{tgt}").write_text(
                    "\n".join(lines) + "\n", encoding="utf-8")
            manifest["testsets"].setdefault(testset, {})[pair] = {
                "year": year, "sacrebleu_key": sb_key, "n_segments": len(ref),
                "n_systems": len(good), "systems": sorted(good),
                "dropped_misaligned": bad,
            }
            note = f"  ({len(bad)} misaligned dropped)" if bad else ""
            print(f"    {testset}/{pair}: {len(good)} systems x {len(ref)} segs{note}")
        if not args.keep_archives:
            archive.unlink(missing_ok=True)
            print(f"    removed {archive.name} (pass --keep-archives to retain)")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    n_groups = sum(len(v) for v in manifest["testsets"].values())
    n_sys = sum(g["n_systems"] for v in manifest["testsets"].values() for g in v.values())
    print(f"\n{n_groups} (testset, pair) groups, {n_sys} system outputs total")
    if skipped:
        print(f"{len(skipped)} skipped:")
        for s in skipped:
            print(f"  - {s}")
    print(f"-> {manifest_path}")


if __name__ == "__main__":
    main()
