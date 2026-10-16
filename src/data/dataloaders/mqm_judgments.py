from __future__ import annotations

# -----------------------------------------------------------------------------
# mqm_judgments.py: the Google MQM human-judgment releases (2020-2024).
#
# MQM (Multidimensional Quality Metrics, Freitag et al. 2021) is the expert human
# gold standard for MT meta-evaluation: professional translators mark ERROR SPANS in
# a hypothesis, each tagged with a hierarchical CATEGORY and a SEVERITY. The segment
# score is the negated mean over raters of the summed severity weights (0 = flawless).
#
# Unlike a scalar judgment, MQM is a TYPED error inventory, so it can be decomposed
# into the error kinds a metric may or may not be sensitive to. That decomposition is
# the point: the QA metric is built to detect CONTENT loss (mistranslation, omission),
# BLEU-4 responds to SURFACE form (punctuation, grammar, style). Splitting MQM lets
# each metric be scored against the error type it claims to measure.
#
# This loader handles the three taxonomy dialects and four header layouts the release
# accumulated over five years, and exposes, per (system, segment):
#   * the hypothesis text                (raw `target`, span markers stripped)
#   * the official total MQM score       (WEIGHTS_OFFICIAL; reproduces the shipped
#                                         *.avg_seg_scores.tsv exactly)
#   * per-LEAF and per-BUCKET sub-scores (WEIGHTS_FLAT by default, see below)
#
# TWO WEIGHT SCHEMES, deliberately both available:
#   WEIGHTS_OFFICIAL  major=5, minor=1, EXCEPT Fluency/Punctuation minor=0.1 and
#                     Non-translation=25. This is what Google's avg_seg_scores files
#                     use (verified: 14180/14180 exact on newstest2020 en-de).
#   WEIGHTS_FLAT      major=5, minor=1, no exceptions.
# The sub-scores must use ONE scheme consistently or they do not sum to their total.
# WEIGHTS_FLAT is the default for sub-scores because the punctuation exception
# otherwise silently down-weights the single largest surface category by 10x, which
# is exactly the quantity the QA-vs-BLEU surface claim rests on. `mqm_official` is
# always reported alongside so the shipped totals stay reproducible.
#
# Rows dropped everywhere: `No-error` (not an error), the `Source issue`/`Found`/
# `Missed` pseudo-categories (2023+ annotate SOURCE defects, not hypothesis defects),
# and `HOTW-test` severity (2023 rater attention checks, not real judgments).
# -----------------------------------------------------------------------------

import collections
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from base import BaseDataLoader  # type: ignore[import-not-found]

# --- severity weighting ------------------------------------------------------

WEIGHTS_OFFICIAL = "official"
WEIGHTS_FLAT = "flat"


# Categories the official scheme discounts a MINOR occurrence of to 0.1. Keyed on the
# raw normalised category, NOT on the leaf: `whitespace` and `fluency/text-breaking`
# also map to the punctuation leaf but are NOT discounted by the official scoring
# (verified against generalMT2022 en-ru, where discounting them costs ~1900 exact joins).
_PUNCT_DISCOUNTED = {"fluency/punctuation", "punctuation"}

# `critical` appears only in the Unbabel-annotated pairs (776 rows release-wide) and is
# absent from the published weighting tables. Solved empirically against the shipped
# generalMT2022 en-ru avg_seg_scores: 5.0 reproduces 10474/10805 joined instances,
# against 10340 for either 10.0 or 25.0. Treated as equivalent to `major`.
_CRITICAL_WEIGHT = 5.0


def severity_weight(category: str, severity: str, scheme: str = WEIGHTS_FLAT) -> float:
    """Severity weight for one marked error span under `scheme` (see module header)."""
    sev = severity.strip().lower()
    if sev == "critical":
        return _CRITICAL_WEIGHT
    if scheme == WEIGHTS_OFFICIAL:
        if normalise_category(category).startswith("non-translation"):
            return 25.0
        if sev == "major":
            return 5.0
        if sev == "minor":
            return 0.1 if normalise_category(category) in _PUNCT_DISCOUNTED else 1.0
        return 0.0
    if sev == "major":
        return 5.0
    if sev == "minor":
        return 1.0
    return 0.0


# --- error taxonomy ----------------------------------------------------------
# Three dialects appear across the release:
#   SLASH-CAPS   'Accuracy/Mistranslation'   (2020, 2021, ted, 2022 en-de/zh-en,
#                                             2023 en-de/zh-en, 2024 en-de/ja-zh)
#   SLASH-LOWER  'accuracy/mistranslation'   (2022 en-zh)
#   FLAT         'mistranslation'            (2022 en-ru, 2023 he-en, 2024 en-es --
#                                             the Unbabel-annotated pairs)
# All three are normalised to lowercase-underscore then mapped onto LEAVES.
#
# NOTE the flat dialect is the ONLY one carrying `word_order` and `named_entity` as
# first-class categories; the slash dialects fold word order into grammar/style. Those
# two leaves are therefore available on 3/16 datasets only (see LEAF_COVERAGE).

LEAVES: Dict[str, str] = {
    # ---- content: the meaning of the source was lost, altered or invented -----
    "accuracy/mistranslation": "mistranslation",
    "mistranslation": "mistranslation",
    "accuracy/omission": "omission",
    "omission": "omission",
    "accuracy/addition": "addition",
    "addition": "addition",
    "accuracy/untranslated": "untranslated",
    "accuracy/untranslated_text": "untranslated",
    "accuracy/source_language_fragment": "untranslated",
    "untranslated": "untranslated",
    "do_not_translate": "untranslated",
    "wrong_named_entity": "named_entity",                     # flat dialect only
    "accuracy/creative_reinterpretation": "reinterpretation",  # 2023/2024 only
    "overly_literal": "reinterpretation",
    "non-translation!": "hallucination",
    "mt_hallucination": "hallucination",
    "accuracy/gender_mismatch": "other_content",
    # ---- surface: meaning intact, form wrong ---------------------------------
    "fluency/grammar": "grammar",
    "grammar": "grammar",
    "agreement": "grammar",
    "fluency/punctuation": "punctuation",
    "punctuation": "punctuation",
    "whitespace": "punctuation",
    "fluency/text-breaking": "punctuation",
    "fluency/spelling": "spelling",
    "spelling": "spelling",
    "capitalization": "spelling",
    "diacritics": "spelling",
    "fluency/character_encoding": "spelling",
    "style/awkward": "awkward",
    "style/unnatural_or_awkward": "awkward",
    "unnatural_flow": "awkward",
    "style/bad_sentence_structure": "structure",              # 2023/2024 only
    "word_order": "word_order",                               # flat dialect only
    "fluency/register": "register",
    "register": "register",
    "wrong_language_variety": "register",
    "fluency/inconsistency": "consistency",
    "inconsistency": "consistency",
    # ---- terminology: lexically surface, semantically content -> kept apart ---
    "terminology/inappropriate_for_context": "terminology",
    "terminology/inappropriate": "terminology",
    "terminology/inconsistent": "terminology",
    "terminology/inconsistent_use_of_terminology": "terminology",
    "wrong_term": "terminology",
    "inconsistent_terminology": "terminology",
    # ---- locale conventions: formatting of names/dates/currency --------------
    "locale_convention/name_format": "locale",
    "locale_convention/name": "locale",
    "locale_convention/address_format": "locale",
    "locale_convention/currency_format": "locale",
    "locale_convention/date_format": "locale",
    "locale_convention/time_format": "locale",
    "number_format": "locale",
    # flat-dialect locale/format labels (en-ru 2022, he-en 2023, en-es 2024)
    "currency_format": "locale",
    "date_time_format": "locale",
    "measurement_format": "locale",
    "markup_tag": "locale",
    # flat-dialect style labels
    "lacks_creativity": "awkward",
    "culture-specific_reference": "terminology",
    "term_not_applied": "terminology",
    # ---- the taxonomy's own explicit escape hatch ----------------------------
    # `Other` is a real MQM category ("an error outside the taxonomy"), not a parsing
    # failure. It gets its own leaf so that a genuinely UNRECOGNISED category string
    # (which would land in the 'other' catch-all) stays distinguishable and can be
    # alarmed on. 2023 en-de puts 3.3% of its error mass here legitimately.
    "other": "other_unspecified",
}

CONTENT_LEAVES = ("mistranslation", "omission", "addition", "untranslated",
                  "named_entity", "hallucination", "reinterpretation", "other_content")
SURFACE_LEAVES = ("grammar", "punctuation", "spelling", "awkward", "structure",
                  "word_order", "register", "consistency")
TERMINOLOGY_LEAVES = ("terminology",)
LOCALE_LEAVES = ("locale",)
OTHER_LEAVES = ("other_unspecified", "other")

# Leaf -> coarse bucket. `terminology` and `locale` are deliberately NOT folded into
# content or surface: both are genuinely dual-natured and folding them either way
# would beg the question the decomposition exists to answer.
BUCKET_OF_LEAF: Dict[str, str] = {
    **{leaf: "content" for leaf in CONTENT_LEAVES},
    **{leaf: "surface" for leaf in SURFACE_LEAVES},
    **{leaf: "terminology" for leaf in TERMINOLOGY_LEAVES},
    **{leaf: "locale" for leaf in LOCALE_LEAVES},
    **{leaf: "other" for leaf in OTHER_LEAVES},
}
ALL_LEAVES = tuple(CONTENT_LEAVES + SURFACE_LEAVES + TERMINOLOGY_LEAVES
                   + LOCALE_LEAVES + OTHER_LEAVES)
BUCKETS = ("content", "surface", "terminology", "locale", "other")

# Leaves present on ALL 16 datasets vs only a subset -- report coverage rather than
# silently averaging over datasets where a dimension cannot occur.
UNIVERSAL_LEAVES = ("mistranslation", "omission", "addition", "untranslated",
                    "grammar", "punctuation", "spelling", "awkward",
                    "register", "consistency")
PARTIAL_LEAVES = ("named_entity", "word_order", "structure", "hallucination",
                  "reinterpretation", "terminology", "locale", "other_content")

# Non-error rows and source-side / attention-check annotations.
_DROP_CATEGORY = re.compile(r"^(no-?error|source[_ ]?(issue|error)|found|missed)$", re.I)
_DROP_SEVERITY = re.compile(r"^(no-?error|hotw-test)$", re.I)
_SPAN_MARKER = re.compile(r"</?v>")


def normalise_category(category: str) -> str:
    return category.strip().lower().replace(" ", "_")


def leaf_of(category: str) -> Optional[str]:
    """Leaf dimension for a raw category string, or None if the row is not a
    hypothesis error (no-error / source-side / attention check)."""
    norm = normalise_category(category)
    if _DROP_CATEGORY.match(norm):
        return None
    return LEAVES.get(norm, "other")


# --- system classification ---------------------------------------------------
# There is no flag column: MT systems, human reference translations and metric-tuned
# MBR submissions are distinguished only by naming convention, which changes yearly.
#   human refs   Human-A.0 / ref.A / ref / refA / refB.en ...
#   metric-tuned metricsystem1-5 (2021, ted), *_bestmbr (2022), NLLB_MBR_BLEU (2023)
# Metric-tuned systems are decoded to MAXIMISE a metric rather than to translate well;
# they are fluent-but-degenerate in metric-specific ways and confound both metrics
# under study, so they are excluded by default from every analysis.

MT = "mt"
HUMAN_REF = "human_ref"
METRIC_TUNED = "metric_tuned"

_HUMAN_EXACT = {"ref", "refa", "refb", "refc", "refd", "refstud"}
_HUMAN_PREFIX = ("human-", "ref-", "ref.")


def normalise_system(name: str) -> str:
    """Canonical system name across the release's yearly naming conventions.

    Required for more than tidiness: newstest2021 spells systems `hyp.Facebook-AI` /
    `ref.A` in the RAW annotation file but plain `Facebook-AI` in the shipped
    avg_seg_scores file, so without this the two cannot be joined at all.

      hyp.X -> X          ref.A -> ref-A       ref  -> ref-A
      refB  -> ref-B      refA.en -> ref-A     refstud -> ref-stud
    MT system names are otherwise left untouched, including any '.en' suffix (2022
    zh-en suffixes every system), since stripping it could collide two real systems.
    """
    n = name.strip()
    if n.startswith("hyp."):
        n = n[4:]
    if n.startswith("ref."):
        return "ref-" + n[4:]
    base = n[:-3] if n.lower().endswith(".en") else n
    low = base.lower()
    if low == "ref":
        return "ref-A"
    if low in ("refa", "refb", "refc", "refd"):
        return "ref-" + base[-1].upper()
    if low == "refstud":
        return "ref-stud"
    return n


def select_systems(system_class: Dict[str, str], max_systems: int = 0,
                   include: Tuple[str, ...] = (MT, HUMAN_REF)) -> List[str]:
    """Pick which systems to score, with a STABLE, SHARED ordering.

    Used by BOTH the metric-agreement history and the error decomposition, and it must stay shared:
    the two experiments score the same MQM-era references, so if they disagree about
    WHICH systems to keep under --max-systems they request different answering calls and
    the second experiment re-pays for work the first already did.

    Ordering: MT systems first (alphabetical), then human references (alphabetical).
    MT-first matters because the correlation grids are computed over MT systems only, so
    a cap must never eat into the MT pool while human references survive; human refs are
    kept when there is room because they carry the reference-divergence pathology.
    Metric-tuned MBR submissions are excluded by default at every call site.
    """
    rank = {MT: 0, HUMAN_REF: 1, METRIC_TUNED: 2}
    names = [n for n, k in system_class.items() if k in include]
    names.sort(key=lambda n: (rank.get(system_class[n], 3), n))
    return names[:max_systems] if max_systems else names


def classify_system(name: str) -> str:
    """MT / HUMAN_REF / METRIC_TUNED from a system name (raw or normalised)."""
    base = normalise_system(name).lower()
    if base.endswith(".en"):
        base = base[:-3]
    if base in _HUMAN_EXACT or base.startswith(_HUMAN_PREFIX):
        return HUMAN_REF
    if "bestmbr" in base or base.startswith("metricsystem") or "mbr_" in base:
        return METRIC_TUNED
    return MT


# --- dataset registry --------------------------------------------------------

@dataclass(frozen=True)
class MQMDataset:
    """One (campaign, language-pair) MQM release.

    key          stable short id used in tables / output paths ('wmt20.en-de').
    year         campaign year (a LABEL, not the analysis axis -- see error_profile).
    domain       'news' | 'speech' | 'general' (2022+ is multi-domain).
    target       target language code -> drives QA prompt selection.
    ref_system   the human reference designated as THE reference: questions are
                 generated from it and BLEU is computed against it, so it is excluded
                 from the candidate pool. Other rated human refs REMAIN candidates --
                 they anchor the top of the ranking and expose the BLEU pathology.
    n_human_refs how many human references carry MQM scores (>=2 allows scoring one
                 expert-rated human translation against another).
    """

    key: str
    campaign: str
    pair: str
    year: int
    domain: str
    target: str
    rel_path: str
    ref_system: str
    n_human_refs: int
    dialect: str                      # 'slash' | 'flat'
    psqm_rel_path: Optional[str] = None
    avg_rel_path: Optional[str] = None
    notes: str = ""


_D = [
    # --- newstest2020: news, Google raters, + pSQM second judgment -------------
    MQMDataset("wmt20.en-de", "newstest2020", "en-de", 2020, "news", "de",
               "newstest2020/ende/mqm_newstest2020_ende.tsv", "Human-A.0", 3, "slash",
               "newstest2020/ende/psqm_newstest2020_ende.tsv",
               "newstest2020/ende/mqm_newstest2020_ende.avg_seg_scores.tsv",
               "Human-P.0 is the Freitag et al. maximal PARAPHRASE reference"),
    MQMDataset("wmt20.zh-en", "newstest2020", "zh-en", 2020, "news", "en",
               "newstest2020/zhen/mqm_newstest2020_zhen.tsv", "Human-A.0", 2, "slash",
               "newstest2020/zhen/psqm_newstest2020_zhen.tsv",
               "newstest2020/zhen/mqm_newstest2020_zhen.avg_seg_scores.tsv"),
    # --- newstest2021: news, near-human systems (QA saturates here) -----------
    MQMDataset("wmt21.en-de", "newstest2021", "en-de", 2021, "news", "de",
               "newstest2021/ende/mqm_newstest2021_ende.tsv", "ref-A", 4, "slash",
               None, "newstest2021/ende/mqm_newstest2021_ende.avg_seg_scores.tsv",
               "5 metricsystem* MBR submissions excluded"),
    MQMDataset("wmt21.zh-en", "newstest2021", "zh-en", 2021, "news", "en",
               "newstest2021/zhen/mqm_newstest2021_zhen.tsv", "ref-A", 2, "slash",
               None, "newstest2021/zhen/mqm_newstest2021_zhen.avg_seg_scores.tsv",
               "5 metricsystem* MBR submissions excluded"),
    # --- TED talks: prepared SPEECH -- the domain closest to the SLT register --
    MQMDataset("ted.en-de", "ted", "en-de", 2021, "speech", "de",
               "ted/ende/mqm_ted_ende.tsv", "ref-A", 1, "slash",
               None, "ted/ende/mqm_ted_ende.avg_seg_scores.tsv",
               "5 metricsystem* MBR submissions excluded"),
    MQMDataset("ted.zh-en", "ted", "zh-en", 2021, "speech", "en",
               "ted/zhen/mqm_ted_zhen.tsv", "ref-A", 2, "slash",
               None, "ted/zhen/mqm_ted_zhen.avg_seg_scores.tsv",
               "5 metricsystem* MBR submissions excluded"),
    # --- generalMT2022: multi-domain (conversational / social / e-commerce) ----
    MQMDataset("wmt22.en-de", "generalMT2022", "en-de", 2022, "general", "de",
               "generalMT2022/ende/mqm_generalMT2022_ende.tsv", "ref-A", 2, "slash",
               None, None,   # avg file not joinable: per-doc seg_id + different doc names
               "3 *_bestmbr metric-tuned baselines excluded"),
    MQMDataset("wmt22.zh-en", "generalMT2022", "zh-en", 2022, "general", "en",
               "generalMT2022/zhen/mqm_generalMT2022_zhen.tsv", "ref-A", 2, "slash",
               None, None,   # avg file not joinable: per-doc seg_id + different doc names
               "3 *_bestmbr metric-tuned baselines excluded"),
    MQMDataset("wmt22.en-ru", "generalMT2022", "en-ru", 2022, "general", "ru",
               "generalMT2022/enru/mqm_generalMT2022_enru.tsv", "ref-A", 1, "flat",
               None, "generalMT2022/enru/mqm_generalMT2022_enru.avg_seg_scores.tsv",
               "flat taxonomy -> carries word_order + named_entity"),
    MQMDataset("wmt22.en-zh", "generalMT2022", "en-zh", 2022, "general", "zh",
               "generalMT2022/enzh/mqm_generalMT2022_enzh.tsv", "ref-B", 1, "slash",
               None, None, "alternate schema (year/source_lang/.../candidate)"),
    # --- generalMT2023 --------------------------------------------------------
    MQMDataset("wmt23.en-de", "generalMT2023", "en-de", 2023, "general", "de",
               "generalMT2023/ende/mqm_generalMT2023_ende.tsv", "ref-A", 1, "slash",
               None, None, "no avg_seg_scores shipped -> totals recomputed"),
    MQMDataset("wmt23.zh-en", "generalMT2023", "zh-en", 2023, "general", "en",
               "generalMT2023/zhen/mqm_generalMT2023_zhen.tsv", "ref-A", 1, "slash",
               None, None, "no avg_seg_scores shipped -> totals recomputed"),
    MQMDataset("wmt23.he-en", "generalMT2023", "he-en", 2023, "general", "en",
               "generalMT2023/heen/mqm_generalMT2023_heen.tsv", "ref-A", 1, "flat",
               None, None, "flat taxonomy -> carries word_order + named_entity"),
    # --- generalMT2024: frontier LLM systems ---------------------------------
    MQMDataset("wmt24.en-de", "generalMT2024", "en-de", 2024, "general", "de",
               "generalMT2024/mqm_generalMT2024_ende.tsv", "ref-A", 2, "slash",
               None, None, "GPT-4 / Claude-3.5 / Gemini-1.5-Pro / Llama3-70B"),
    MQMDataset("wmt24.en-es", "generalMT2024", "en-es", 2024, "general", "es",
               "generalMT2024/mqm_generalMT2024_enes.tsv", "ref-A", 1, "flat",
               None, None, "flat taxonomy -> carries word_order + named_entity"),
    MQMDataset("wmt24.ja-zh", "generalMT2024", "ja-zh", 2024, "general", "zh",
               "generalMT2024/mqm_generalMT2024_jazh.tsv", "ref-A", 1, "slash",
               None, None, "most content-dominated dataset available (C:S ~9)"),
]

DATASETS: Dict[str, MQMDataset] = {d.key: d for d in _D}

# Target languages, all already registered in the prompt registry (NOT_STATED).
TARGET_LANGUAGES = sorted({d.target for d in _D})


def datasets_for(pairs: Optional[List[str]] = None,
                 keys: Optional[List[str]] = None) -> List[MQMDataset]:
    """Select datasets by language pair and/or explicit key, in registry order."""
    out = list(_D)
    if keys:
        want = set(keys)
        out = [d for d in out if d.key in want]
    if pairs:
        want = set(pairs)
        out = [d for d in out if d.pair in want]
    return out


# --- raw tsv parsing ---------------------------------------------------------
# Four header layouts, and `target` / `comment` / `metadata` fields contain UNQUOTED
# newlines, so a naive line reader desynchronises. Rows are stitched until the field
# count matches the modal data width AND the segment id parses as an integer. The
# modal DATA width is used rather than the header width because 2023 ships a trailing
# documentation pseudo-column in the header that never appears in the rows.

_HEADER_ALIAS = {
    "system_id": "system", "rater_id": "rater", "candidate": "target",
    "doc_segment_id": "seg_id", "globalSegId": "seg_id",
    "document_id": "doc",
}

# SEGMENT IDENTITY. The segment id column is NOT global in every campaign:
#   newstest2020/2021, ted, generalMT2022 en-de, 2023, 2024   seg_id IS global
#   generalMT2022 zh-en   469 distinct seg_id but 1875 distinct (doc, seg_id)
#   generalMT2022 en-zh    51 distinct seg_id but 2037 distinct (doc, seg_id)
# Keying on seg_id alone therefore COLLAPSES many documents onto one pseudo-segment
# for those two datasets, piling unrelated errors together (en-zh reported a mean MQM
# of -45 before this was fixed). Segment identity is always (doc, raw seg_id), which
# is a harmless 1:1 relabelling where seg_id already was global.


def _segment_index(rows: List[List[str]], doc_i: Optional[int],
                   seg_i: int) -> Dict[Tuple[str, int], int]:
    """Deterministic (doc, raw_seg) -> synthetic global segment number, 1-based.
    Sorted by (doc, raw_seg) so the numbering does not depend on file row order."""
    keys = {((row[doc_i].strip() if doc_i is not None else ""), int(row[seg_i]))
            for row in rows}
    return {k: i for i, k in enumerate(sorted(keys), start=1)}


def _read_tsv(path: Path) -> Tuple[List[str], List[List[str]]]:
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    header = [_HEADER_ALIAS.get(h.strip(), h.strip()) for h in lines[0].split("\t")]
    widths = collections.Counter(len(l.split("\t")) for l in lines[1:] if l.strip())
    if not widths:
        return header, []
    ncol = widths.most_common(1)[0][0]
    if ncol != len(header):
        header = (header + [f"_extra{i}" for i in range(ncol)])[:ncol]
    if "seg_id" not in header:
        raise ValueError(f"{path.name}: no seg_id/globalSegId/doc_segment_id column "
                         f"(header: {header[:12]})")
    seg_i = header.index("seg_id")
    rows: List[List[str]] = []
    buf = ""
    for line in lines[1:]:
        if not line.strip() and not buf:
            continue
        buf = line if not buf else buf + " " + line
        parts = buf.split("\t")
        if len(parts) == ncol and parts[seg_i].strip().isdigit():
            rows.append(parts)
            buf = ""
        elif len(parts) > ncol:            # unrecoverable desync -> drop and resync
            buf = ""
    return header, rows


@dataclass
class MQMInstance:
    """One (system, segment) rated hypothesis with its decomposed error profile.

    seg_id      synthetic GLOBAL segment number (see _segment_index) -- use this as
                the join key everywhere.
    doc         source document id ("" if the campaign has no doc column).
    raw_seg_id  the campaign's own segment id, which is per-document in some releases.
    """

    system: str
    seg_id: int
    system_class: str
    hypothesis: str
    n_raters: int
    mqm_total: float                          # negated, `weights` scheme, hypothesis errors only
    mqm_official: Optional[float] = None      # shipped value if available, else recomputed
    mqm_recomputed: Optional[float] = None    # ALWAYS recomputed under WEIGHTS_OFFICIAL,
                                              # incl. source-side spans -> validation target
    doc: str = ""
    raw_seg_id: Optional[int] = None
    leaves: Dict[str, float] = field(default_factory=dict)   # leaf -> negated score
    buckets: Dict[str, float] = field(default_factory=dict)  # bucket -> negated score


class MQMLoader(BaseDataLoader):
    """Loads one MQM dataset into per-(system, segment) decomposed instances."""

    name = "mqm"

    def __init__(self, data_root: Path, dataset: str | MQMDataset,
                 weights: str = WEIGHTS_FLAT):
        super().__init__(data_root)
        self.spec = dataset if isinstance(dataset, MQMDataset) else DATASETS[dataset]
        self.weights = weights
        self.label = self.spec.key
        self.language = self.spec.target
        self.pair = self.spec.pair

    @property
    def path(self) -> Path:
        return self.data_root / self.spec.rel_path

    # -- shipped official totals (where a file exists) ----------------------

    def load_official_totals(self) -> Dict[Tuple[str, str, int], float]:
        """Read the shipped *.avg_seg_scores.tsv, keyed (system, doc, raw_seg_id).

        TWO formats ship under the same suffix:
          2020/2021/ted  whitespace-separated 3 columns `system mqm_avg_score seg_id`
                         ('None' = unrated), no doc column -> doc key is "".
          generalMT2022  tab-separated 8 columns `sys hyp domain doc source ref score
                         seg_id`.
        Returning {} (no file, or an unrecognised layout) is fine: totals are then
        recomputed from the raw annotations, which reproduces the shipped values
        exactly under WEIGHTS_OFFICIAL.
        """
        if not self.spec.avg_rel_path:
            return {}
        path = self.data_root / self.spec.avg_rel_path
        if not path.exists():
            return {}
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines:
            return {}
        out: Dict[Tuple[str, str, int], float] = {}
        header = lines[0].split("\t")
        if len(header) >= 8 and "score" in header and "seg_id" in header:
            si = header.index("sys") if "sys" in header else 0
            di = header.index("doc") if "doc" in header else None
            ci, gi = header.index("score"), header.index("seg_id")
            for line in lines[1:]:
                parts = line.split("\t")
                if len(parts) != len(header):
                    continue
                try:
                    out[(parts[si].strip(),
                         parts[di].strip() if di is not None else "",
                         int(parts[gi]))] = float(parts[ci])
                except ValueError:
                    continue
            return out
        for line in lines[1:]:                      # legacy 3-column whitespace form
            parts = line.split()
            if len(parts) == 3 and parts[1] != "None":
                out[(parts[0], "", int(parts[2]))] = float(parts[1])
        return out

    # -- the decomposition --------------------------------------------------

    def load_instances(self, include: Tuple[str, ...] = (MT, HUMAN_REF),
                       ) -> List[MQMInstance]:
        """Per-(system, segment) instances with decomposed error profiles.

        `include` selects system classes; METRIC_TUNED is omitted by default. Scores
        are NEGATED (0 = flawless) and divided by the number of raters who saw that
        (system, segment), matching the official aggregation.
        """
        header, rows = _read_tsv(self.path)
        for col in ("system", "seg_id", "target", "category", "severity", "rater"):
            if col not in header:
                raise ValueError(f"{self.path.name}: missing column {col!r}")
        syi, gi, ti = header.index("system"), header.index("seg_id"), header.index("target")
        ci, sei, ri = header.index("category"), header.index("severity"), header.index("rater")
        di = header.index("doc") if "doc" in header else None
        seg_uid = _segment_index(rows, di, gi)

        # keys are (system, doc, raw_seg_id) -- see the SEGMENT IDENTITY note above
        Key = Tuple[str, str, int]
        text: Dict[Key, str] = {}
        raters: Dict[Key, set] = collections.defaultdict(set)
        leaf_w: Dict[Key, Dict[str, float]] = collections.defaultdict(
            lambda: collections.defaultdict(float))
        total_w: Dict[Key, float] = collections.defaultdict(float)
        official_w: Dict[Key, float] = collections.defaultdict(float)

        for row in rows:
            system = normalise_system(row[syi])
            doc = row[di].strip() if di is not None else ""
            key: Key = (system, doc, int(row[gi]))
            # No-error rows carry no error weight, but they DO evidence that this rater
            # saw the segment, so they must count toward the rater denominator.
            raters[key].add(row[ri])
            text.setdefault(key, " ".join(_SPAN_MARKER.sub("", row[ti]).split()))
            severity = row[sei].strip()
            if _DROP_SEVERITY.match(severity):
                continue
            category = row[ci]
            # The OFFICIAL total counts every marked span, including the source-side
            # `Source error` / `Source issue` annotations (verified: excluding them
            # costs 38 exact joins on TED zh-en). The DECOMPOSITION excludes them,
            # because a defect in the source is not a defect in the hypothesis and
            # cannot be attributed to a translation error type.
            official_w[key] += severity_weight(category, severity, WEIGHTS_OFFICIAL)
            leaf = leaf_of(category)
            if leaf is None:               # source-side annotation -> not decomposable
                continue
            leaf_w[key][leaf] += severity_weight(category, severity, self.weights)
            total_w[key] += severity_weight(category, severity, self.weights)

        official = self.load_official_totals()
        out: List[MQMInstance] = []
        for key in sorted(raters, key=lambda k: (seg_uid[(k[1], k[2])], k[0])):
            system, doc, raw_seg = key
            klass = classify_system(system)
            if klass not in include:
                continue
            n = len(raters[key]) or 1
            leaves = {leaf: round(-w / n, 6) for leaf, w in leaf_w[key].items()}
            buckets: Dict[str, float] = {b: 0.0 for b in BUCKETS}
            for leaf, score in leaves.items():
                buckets[BUCKET_OF_LEAF.get(leaf, "other")] += score
            shipped = official.get((system, doc, raw_seg),
                                   official.get((system, "", raw_seg)))
            recomputed = round(-official_w[key] / n, 6)
            out.append(MQMInstance(
                system=system, seg_id=seg_uid[(doc, raw_seg)], system_class=klass,
                hypothesis=text.get(key, ""), n_raters=n,
                mqm_total=round(-total_w[key] / n, 6),
                mqm_official=(shipped if shipped is not None else recomputed),
                mqm_recomputed=recomputed,
                doc=doc, raw_seg_id=raw_seg,
                leaves=leaves,
                buckets={b: round(v, 6) for b, v in buckets.items()},
            ))
        return out

    def reference_by_segment(self) -> Dict[int, str]:
        """seg_id -> the designated reference hypothesis text.

        Using the MQM file's OWN `target` text as the reference (rather than the
        official sacrebleu reference) is deliberate: it guarantees byte-identical
        reference strings across the history and decomposition experiments, so the
        QA question bank is generated once and reused from cache by both. It also
        avoids the doc-aware segment alignment the 2022+ document-structured test
        sets would otherwise require.
        """
        header, rows = _read_tsv(self.path)
        syi, gi, ti = header.index("system"), header.index("seg_id"), header.index("target")
        di = header.index("doc") if "doc" in header else None
        seg_uid = _segment_index(rows, di, gi)
        out: Dict[int, str] = {}
        for row in rows:
            if normalise_system(row[syi]) != self.spec.ref_system:
                continue
            doc = row[di].strip() if di is not None else ""
            out.setdefault(seg_uid[(doc, int(row[gi]))],
                           " ".join(_SPAN_MARKER.sub("", row[ti]).split()))
        return {k: v for k, v in out.items() if v}

    def systems(self, include: Tuple[str, ...] = (MT, HUMAN_REF)) -> Dict[str, str]:
        """system name -> class, excluding the designated reference system."""
        header, rows = _read_tsv(self.path)
        syi = header.index("system")
        out: Dict[str, str] = {}
        for row in rows:
            name = normalise_system(row[syi])
            if name == self.spec.ref_system:
                continue
            klass = classify_system(name)
            if klass in include:
                out[name] = klass
        return out
