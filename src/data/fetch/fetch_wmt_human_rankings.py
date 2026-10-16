#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# fetch_wmt_human_rankings.py: the PRE-MQM human judgments, 2011-2019.
#
# WHY. The metric-agreement history runs from 2011, but MQM only exists from 2020, so
# the 2011-2019 half of that table had NO human anchor at all: its statistics were
# metric-vs-metric (BLEU-4 vs QA) and could not say which metric tracked people better.
# This script supplies the missing anchor by assembling every WMT human judgment that
# predates MQM into ONE normalised table of pairwise preferences.
#
# TWO PROTOCOLS, both reduced to the same primitive (a preference `better > worse` on
# one segment), which is the only form they share:
#
#   RR    2011-2016  RELATIVE RANKING. An annotator saw a source segment and up to 5
#                    competing outputs and ranked them (ties allowed). 2011-2014 ship
#                    the raw 5-way rankings; 2015-2016 ship them already collapsed to
#                    pairs. Every ordered pair with distinct ranks becomes one
#                    preference. There is NO absolute score anywhere in this era.
#   daRR  2017-2019  DIRECT ASSESSMENT, converted. Crowd workers scored single outputs
#                    0-100; WMT standardised per annotator and emitted a preference for
#                    every same-segment system pair whose scores differed by >= 25
#                    points (their `DA2RR/seglevel-ken-rr.py`). We consume the shipped
#                    RR-seglevel.csv rather than redoing that conversion.
#
# CONSEQUENCE FOR STATISTICS, and the reason this loader returns preferences and not
# scores: neither era gives a per-segment scalar that Pearson or Spearman could use.
# The only coefficient defined on this data is the WMT "Kendall's tau-like" concordance
#     tau = (concordant - discordant) / (concordant + discordant)
# over the human preference set. Anything reporting r or rho for 2011-2019 segment
# level is reporting something the source data cannot support.
#
# WHAT IS DELIBERATELY DROPPED
#   * HYBRID submissions ('A+B', '*hybrid*'). WMT synthesised these by splicing two
#     systems' segments; they are not a system we hold outputs for.
#   * The reference ('_ref', 'ref', 'HUMAN'). Kept out so the preference set describes
#     MT-vs-MT ranking only, matching the MQM-era grids.
#   * 2017 en-ru / en-zh / zh-en. WMT17 split its segment-level gold: RR-seglevel.csv
#     covers only the language pairs that lacked repeat DA judgments (en-cs, en-de,
#     en-fi, en-lv, en-tr), and the DA-seglevel.csv covering the rest averages ~1.1
#     rated systems per segment, so no within-segment pair can be formed from it.
#     2017 therefore contributes en-de only, and that is a property of the release.
#
# SYSTEM NAMES. Five naming conventions across nine years, all decorated with the test
# set, the language pair and a submission id, in inconsistent ORDER:
#     newstest2013.cs-en.cu-zeman.2710        (2013: pair before system)
#     newstest2014.IIIT-Hyderabad.3257.hi-en  (2014: pair last)
#     newstest2015.ExEx.4124.en-de.txt        (2015: + .txt)
#     newstest2016.online-A.0.en-de           (2016)
#     LIUM-FNMT.4852                          (2017-2019: id only)
# They are normalised by DELETING recognised decoration tokens rather than by matching
# a per-year template, because system names themselves contain dots ('MSRA.MADL') and
# a positional rule mis-splits them. 2011/2012 ship bare names already.
#
# OUTPUT (idempotent; --force to re-download)
#   <dest>/preferences.jsonl   {"year","pair","seg","better","worse","regime"}
#   <dest>/MANIFEST.json       per-source row counts + the drops, for auditing
#
# USAGE
#   python src/data/fetch/fetch_wmt_human_rankings.py
#   python src/data/fetch/fetch_wmt_human_rankings.py --years 2018 2019
#   python src/data/fetch/fetch_wmt_human_rankings.py --dry-run
# -----------------------------------------------------------------------------

import argparse
import csv
import gzip
import io
import json
import re
import sys
import tarfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
import bootstrap  # noqa: E402

REGIME_RR = "RR"        # 2011-2016 relative ranking (ordinal, no scale)
REGIME_DARR = "daRR"    # 2017-2019 DA converted to preferences at a >=25pt margin

# Per-year source. `kind` selects the parser; sizes are for the --dry-run budget.
#   rr5    raw 5-way rankings, csv with system{1..5}Id / system{1..5}rank
#   rr2    collapsed pairwise, csv with system{1,2}Id / system{1,2}rank
#   darr   RR-seglevel.csv inside a metrics-task package (LP DATA SID BETTER WORSE)
SOURCES: Dict[int, Tuple[str, str, str, int]] = {
    2011: ("rr5", "https://www.statmt.org/wmt11/manual-eval-judgments.zip",
           REGIME_RR, 1),
    2012: ("rr5", "https://www.statmt.org/wmt12/manual-eval-judgments-2012.tgz",
           REGIME_RR, 1),
    2013: ("rr5", "https://www.statmt.org/wmt13/wmt13-manual-evaluation.tgz",
           REGIME_RR, 2),
    2014: ("rr5", "https://www.statmt.org/wmt14/wmt14-manual-evaluation.tgz",
           REGIME_RR, 1),
    2015: ("rr2", "https://www.statmt.org/wmt15/translation-judgements.zip",
           REGIME_RR, 5),
    2016: ("rr2", "http://data.statmt.org/wmt16/translation-task/"
                  "wmt16-translation-judgements.zip", REGIME_RR, 7),
    2017: ("darr", "http://ufallab.ms.mff.cuni.cz/~bojar/"
                   "wmt17-metrics-task-package.tgz", REGIME_DARR, 528),
    2018: ("darr", "http://ufallab.ms.mff.cuni.cz/~bojar/"
                   "wmt18-metrics-task-package.tgz", REGIME_DARR, 224),
    2019: ("darr", "http://ufallab.ms.mff.cuni.cz/~bojar/"
                   "wmt19-metrics-task-package.tgz", REGIME_DARR, 414),
}

DEST = bootstrap.DATA_ROOT / "external" / "wmt" / "wmt-human-rankings"

# --- language coding --------------------------------------------------------
# 2011/2012/2014 write language NAMES, 2013 writes names, 2015/2016 write ISO-639-2,
# 2017+ writes the pair already. All reduced to 2-letter codes.
_LANG3 = {"eng": "en", "deu": "de", "ger": "de", "spa": "es", "rus": "ru",
          "zho": "zh", "chi": "zh", "ces": "cs", "cze": "cs", "fra": "fr",
          "fre": "fr", "fin": "fi", "est": "et", "tur": "tr", "lav": "lv",
          "hin": "hi", "ron": "ro", "rum": "ro", "pol": "pl", "jpn": "ja",
          "kaz": "kk", "guj": "gu", "lit": "lt"}
_LANGNAME = {"english": "en", "german": "de", "spanish": "es", "russian": "ru",
             "chinese": "zh", "czech": "cs", "french": "fr", "finnish": "fi",
             "estonian": "et", "turkish": "tr", "latvian": "lv", "hindi": "hi",
             "romanian": "ro", "polish": "pl", "japanese": "ja", "kazakh": "kk",
             "gujarati": "gu", "lithuanian": "lt"}

_PAIRTOK = re.compile(r"^[a-z]{2}-[a-z]{2}$")
_NUMTOK = re.compile(r"^\d+$")
_TESTSETTOK = re.compile(r"^newstest\d{4}$", re.I)

# Not a system we hold outputs for: spliced hybrids and the reference itself.
_DROP_SYSTEM = re.compile(r"^(_?ref|ref[-.].*|human)$", re.I)


def _lang(x: str) -> str:
    x = (x or "").strip().lower()
    return _LANGNAME.get(x) or _LANG3.get(x) or x


def normalise_system(raw: str) -> str:
    """Strip WMT's per-year decoration down to the bare system name.

    Deletes recognised decoration TOKENS (test set, language pair, submission id,
    .txt/.sgm) and rejoins the rest, so system names containing dots survive:
    `newstest2019.MSRA.MADL.6926.en-de` -> `MSRA.MADL`.
    """
    s = (raw or "").strip()
    if not s:
        return ""
    s = re.sub(r"\.(txt|sgm)$", "", s, flags=re.I)
    keep = [t for t in s.split(".")
            if not _TESTSETTOK.match(t) and not _PAIRTOK.match(t)
            and not _NUMTOK.match(t)]
    return ".".join(keep) if keep else s


def is_droppable(raw: str) -> bool:
    """Hybrid splice, reference, or the WMT tuning-task pseudo-systems."""
    r = (raw or "").strip()
    if not r or "+" in r or "hybrid" in r.lower() or "tuning-task" in r.lower():
        return True
    return bool(_DROP_SYSTEM.match(normalise_system(r)))


# --- parsers ----------------------------------------------------------------

def parse_rr5(text: str, year: int) -> List[dict]:
    """Raw 5-way rankings -> every ordered pair with DISTINCT ranks.

    LOWER rank number = BETTER (WMT convention). Ranks of -1 mean 'not shown to this
    annotator' and are skipped. Equal ranks are a genuine human TIE and emit nothing:
    a tie is not a preference, and inventing one in either direction would fabricate
    signal the annotator declined to give.
    """
    out: List[dict] = []
    for row in csv.DictReader(io.StringIO(text)):
        try:
            pair = f"{_lang(row['srclang'])}-{_lang(row['trglang'])}"
            seg = int(row["srcIndex"])
        except (KeyError, TypeError, ValueError):
            continue
        ranked: List[Tuple[str, int]] = []
        for i in range(1, 6):
            sysid = (row.get(f"system{i}Id") or "").strip()
            rank = (row.get(f"system{i}rank") or "").strip()
            if not sysid or not rank or is_droppable(sysid):
                continue
            try:
                r = int(rank)
            except ValueError:
                continue
            if r < 0:
                continue
            ranked.append((normalise_system(sysid), r))
        for a, (sa, ra) in enumerate(ranked):
            for b, (sb, rb) in enumerate(ranked):
                if a == b or sa == sb or ra == rb:
                    continue
                if ra < rb:
                    out.append({"year": year, "pair": pair, "seg": seg,
                                "better": sa, "worse": sb, "regime": REGIME_RR})
    return out


def parse_rr2(text: str, year: int) -> List[dict]:
    """Already-collapsed pairwise rankings (2015, 2016)."""
    out: List[dict] = []
    for row in csv.DictReader(io.StringIO(text)):
        try:
            pair = f"{_lang(row['srclang'])}-{_lang(row['trglang'])}"
            seg = int(row["srcIndex"])
            r1, r2 = int(row["system1rank"]), int(row["system2rank"])
        except (KeyError, TypeError, ValueError):
            continue
        s1raw, s2raw = row.get("system1Id", ""), row.get("system2Id", "")
        if is_droppable(s1raw) or is_droppable(s2raw) or r1 == r2:
            continue
        s1, s2 = normalise_system(s1raw), normalise_system(s2raw)
        if not s1 or not s2 or s1 == s2:
            continue
        better, worse = (s1, s2) if r1 < r2 else (s2, s1)
        out.append({"year": year, "pair": pair, "seg": seg,
                    "better": better, "worse": worse, "regime": REGIME_RR})
    return out


def parse_darr(text: str, year: int) -> List[dict]:
    """RR-seglevel.csv: whitespace-separated `LP DATA SID BETTER WORSE`."""
    out: List[dict] = []
    for i, line in enumerate(text.splitlines()):
        if i == 0 or not line.strip():
            continue
        c = line.split()
        if len(c) < 5:
            continue
        pair, _data, seg, better, worse = c[0], c[1], c[2], c[3], c[4]
        if is_droppable(better) or is_droppable(worse):
            continue
        try:
            seg = int(seg)
        except ValueError:
            continue
        b, w = normalise_system(better), normalise_system(worse)
        if not b or not w or b == w:
            continue
        out.append({"year": year, "pair": pair, "seg": seg,
                    "better": b, "worse": w, "regime": REGIME_DARR})
    return out


# --- archive walking --------------------------------------------------------

def _members(path: Path) -> Iterable[Tuple[str, bytes]]:
    """(member name, bytes) for every file in a .zip / .tgz, transparently."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if not n.endswith("/"):
                    yield n, z.read(n)
        return
    with tarfile.open(path) as t:
        for m in t.getmembers():
            if m.isfile():
                fh = t.extractfile(m)
                if fh is not None:
                    yield m.name, fh.read()


def _wanted(name: str, kind: str) -> bool:
    """Which member of the archive carries the judgments for this source kind."""
    base = name.rsplit("/", 1)[-1]
    if kind == "rr5":
        # 2011 also ships tunable-metric and system-combination sub-campaigns; those
        # rank different objects (metric tunings / spliced combos), not submissions.
        if "tunable" in base or "combo" in base:
            return False
        return base.endswith(("RNK_results.csv", "judgments.csv",
                              "judgments-anonymized.csv"))
    if kind == "rr2":
        # 2015/2016 ship the SAME judgments twice: `data/<pair>.csv` (raw) and
        # `data/collapsed/<pair>.csv`. Reading both double counts, and the collapsed
        # copy is the wrong one to keep anyway -- it merges systems that produced
        # BYTE-IDENTICAL output into one `A+B` pseudo-system (18-24% of its rows),
        # which is neither a system we hold outputs for nor droppable without losing
        # a fifth of the era's judgments. The raw copy names single systems only
        # (measured: 0% `+`) and expresses those same identical-output cases as a
        # normal human TIE, which parse_rr2 already discards. So: raw only.
        if "/collapsed/" in name:
            return False
        return (re.fullmatch(r"wmt1[56]\.[a-z]{3}-[a-z]{3}\.csv", base) is not None)
    if kind == "darr":
        return base == "RR-seglevel.csv"
    return False


def fetch_year(year: int, cache: Path, force: bool = False) -> Tuple[List[dict], dict]:
    kind, url, regime, _mb = SOURCES[year]
    cache.mkdir(parents=True, exist_ok=True)
    local = cache / f"{year}-{url.rsplit('/', 1)[-1]}"
    if force or not local.exists():
        print(f"  [{year}] downloading {url}")
        urllib.request.urlretrieve(url, local)
    else:
        print(f"  [{year}] cached {local.name}")

    parser = {"rr5": parse_rr5, "rr2": parse_rr2, "darr": parse_darr}[kind]
    rows: List[dict] = []
    seen_members: List[str] = []
    for name, blob in _members(local):
        if not _wanted(name, kind):
            continue
        if name.endswith(".gz"):
            blob = gzip.decompress(blob)
        seen_members.append(name)
        rows += parser(blob.decode("utf-8", "replace"), year)

    pairs = Counter(r["pair"] for r in rows)
    info = {"year": year, "kind": kind, "regime": regime, "url": url,
            "archive": local.name, "members": seen_members,
            "n_preferences": len(rows),
            "pairs": dict(sorted(pairs.items(), key=lambda kv: -kv[1]))}
    print(f"  [{year}] {len(rows)} preferences over {len(pairs)} language pairs "
          f"from {len(seen_members)} file(s)")
    return rows, info


def main() -> int:
    p = argparse.ArgumentParser(
        description="Fetch WMT 2011-2019 human judgments (RR + daRR) as pairwise "
                    "preferences.")
    p.add_argument("--years", type=int, nargs="*", default=sorted(SOURCES),
                   help="Campaign years to fetch (default: all 2011-2019).")
    p.add_argument("--dest", type=Path, default=DEST,
                   help=f"Output dir (default: {DEST}).")
    p.add_argument("--cache", type=Path, default=None,
                   help="Where to keep the downloaded archives (default: <dest>/_archives).")
    p.add_argument("--force", action="store_true", help="Re-download archives.")
    p.add_argument("--dry-run", action="store_true",
                   help="Report the download budget and exit.")
    args = p.parse_args()

    years = [y for y in args.years if y in SOURCES]
    if args.dry_run:
        total = sum(SOURCES[y][3] for y in years)
        print(f"Would fetch {len(years)} years, ~{total} MB:")
        for y in years:
            kind, url, regime, mb = SOURCES[y]
            print(f"  {y}  {regime:<5} {kind:<5} ~{mb:>4} MB  {url}")
        print("\nNOTE the 2017-2019 metrics-task packages are large (they bundle every\n"
              "submitted metric's scores); only manual-evaluation/RR-seglevel.csv is read.")
        return 0

    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    cache = args.cache or (dest / "_archives")

    all_rows: List[dict] = []
    manifest = {"source": "WMT manual evaluation, 2011-2019",
                "regimes": {REGIME_RR: "2011-2016 relative ranking (ordinal)",
                            REGIME_DARR: "2017-2019 DA converted to preferences "
                                         "at a >=25 point margin"},
                "dropped": ["hybrid splices ('A+B', *hybrid*)",
                            "reference systems (_ref / ref / HUMAN)",
                            "WMT tuning-task pseudo-systems",
                            "human TIES (equal ranks emit no preference)"],
                "years": []}
    for y in years:
        try:
            rows, info = fetch_year(y, cache, force=args.force)
        except Exception as exc:                       # noqa: BLE001
            print(f"  [{y}] FAILED: {exc}", file=sys.stderr)
            manifest["years"].append({"year": y, "error": str(exc)})
            continue
        all_rows += rows
        manifest["years"].append(info)

    out = dest / "preferences.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r) + "\n")
    manifest["n_preferences"] = len(all_rows)
    (dest / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"\nWrote {len(all_rows)} preferences -> {out}")
    print(f"      manifest              -> {dest / 'MANIFEST.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
