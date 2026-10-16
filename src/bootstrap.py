from __future__ import annotations

# -----------------------------------------------------------------------------
# bootstrap.py: import-path + data-path setup for the src/ tree.
#
# The modules under src/ are imported flat (e.g. `import metrics`, `from base import
# ...`) rather than as a package. An entry-point script imports this module FIRST so
# every src/ dir is on sys.path before anything else is imported.
#
# Every location outside the repo is a per-user setting. They are read, in this
# order, from the environment, then from site.env in the repo root (gitignored;
# copy site.env.template or run scripts/setup_site.sh), then default to a path
# under the gitignored external/ directory of this checkout. Nothing here names
# a particular machine. Rebuilding the paper from the tracked results needs none
# of them.
# -----------------------------------------------------------------------------

import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
SITE_ENV = REPO / "site.env"


def _load_site_env() -> None:
    """Read site.env into os.environ WITHOUT overriding anything already set.

    Plain KEY=VALUE lines and # comments, parsed rather than executed, so a
    config file cannot run code. Empty values are skipped: the template's blank
    entries mean "use the default", not "".
    """
    if not SITE_ENV.is_file():
        return
    for line in SITE_ENV.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.split(" #", 1)[0].strip().strip('"').strip("'")
        if v and not os.environ.get(k):
            os.environ[k] = v


_load_site_env()

# Default home for everything large that does not ship: datasets, checkpoints,
# masks, the mBART bundle. Gitignored. Point it elsewhere, or symlink into it.
EXTERNAL = Path(os.environ.get("BEYONDBLEU_EXTERNAL", str(REPO / "external")))

# --- src/ subtrees (flat import roots) --------------------------------------
for rel in ("data/dataloaders", "metrics", "utils", "server", "prompts",
            "qa_evaluation/pipeline", "qa_evaluation/human_eval",
            "visualization", "models/slt"):
    p = SRC / rel
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

# --- dataset root (WMT paraphrase / multiref data) --------------------------
DATA_ROOT = Path(os.environ.get("BEYONDBLEU_DATA_ROOT", str(EXTERNAL / "datasets")))

# Canonical dataset locations (absolute), overridable per-experiment via CLI.
WMT19_PARAPHRASE_DIR = DATA_ROOT / "external" / "wmt19-paraphrased-references" / "wmt19" / "ende"
WMT21_METRICS_DIR = DATA_ROOT / "external" / "wmt" / "wmt21-metrics"
OPUSPARCUS_DIR = DATA_ROOT / "external" / "opusparcus"

# Google MQM human-judgment releases, 2020-2024 (newstest2020/2021, TED, generalMT
# 2022/2023/2024). Expert span-level error annotations WITH category + severity, which
# is what makes the content-vs-surface error decomposition possible. The upstream git
# clone is the authoritative copy (it carries every campaign and language pair); the
# `mqm-human-judgments` tree beside it is a curated subset of the same files.
WMT_MQM_DIR = DATA_ROOT / "external" / "wmt" / "wmt-mqm-human-evaluation"
WMT_MQM_SUBSET_DIR = DATA_ROOT / "external" / "wmt" / "mqm-human-judgments"

# PAWS-X (Google) is not redistributed; src/data/fetch/fetch_paws.py downloads it
# here. Override with BEYONDBLEU_PAWS_ROOT to point at another copy.
PAWS_ROOT = Path(os.environ.get("BEYONDBLEU_PAWS_ROOT", str(EXTERNAL / "paws")))
PAWSX_DIR = PAWS_ROOT / "paws-x"

# Corpus BLEU-4 per (model, dataset, corruption), written by ablation_predictions.py.
ABLATION_SCORES_DIR = REPO / "results" / "main" / "ablation_bleu_scores"
# Decoded hypotheses + references per (model, dataset, condition), written by
# ablation_predictions.py. Kept locally, not released (they carry the benchmarks'
# reference sentences); a --rerun of the decode stage recreates them.
SLT_PREDICTIONS_DIR = REPO / "results" / "main" / "slt_predictions"
# The released question banks, one per dataset, reference text replaced by ref_sha256
# (scripts/release_qa_banks.py; layout in data/qa_banks/README.md).
QA_BANKS_DIR = REPO / "data" / "qa_banks"
# POS distribution + BLEU-4 attribution CSVs, and the Shapley breadth histogram
# (refreshed from the parquet when SHAPLEY_DIR is mounted, read from here when not).
# Phoenix at the top level, CSL-Daily under csl/.
POS_BLEU_DIR = REPO / "results" / "main" / "pos_bleu_attribution"
POS_BLEU_GENERATED_DIR = POS_BLEU_DIR
# Per-token Shapley attributions (large parquet, lives outside the repo; env-
# overridable). {dataset}.parquet, columns incl. model/sample_id/token_idx/
# pos_tag/is_special/shap_value. A small precomputed token-concentration sweep is
# cached under POS_BLEU_DIR so figures still build without the parquet mounted.
SHAPLEY_DIR = Path(os.environ.get(
    "BEYONDBLEU_SHAPLEY_DIR", str(EXTERNAL / "shapley")))

# Spoken-language REFERENCE corpora (the text side of each dataset), used by the
# word-frequency-distribution figure. Not needed for anything that reads the
# precomputed CSVs above.
#   Phoenix: PHOENIX-2014-T.{train,dev,test}.corpus.csv, '|'-separated; the
#            `translation` column holds the German sentence (7096/519/642 rows).
#   CSL:     csl2020ct_v2.pkl: {"info": [{name, label_char, label_word,
#            label_postag, ...}]}; split membership comes from split_1.txt
#            ("name|split", 18401/1077/1176). Sentences reconstruct by joining
#            label_char (CJK is written unspaced).
SLT_PHOENIX_ANNOTATIONS = Path(os.environ.get(
    "BEYONDBLEU_SLT_PHOENIX_ANNOTATIONS",
    str(EXTERNAL / "phoenix-2014t" / "annotations" / "manual")))
SLT_CSLDAILY_LABELS = Path(os.environ.get(
    "BEYONDBLEU_SLT_CSLDAILY_LABELS",
    str(EXTERNAL / "csl-daily" / "sentence_label")))

# --- SLT ablation COMPUTE pipeline (regenerating predictions) ----------------
# The SLT model wrappers + frame dataloaders live at src/models/slt/inference/
# (the loading infra: model wrappers, Phoenix/CSL dataloaders, the config/paths
# system, and the model + SLRT YAML configs). They are imported as `src.*` with
# that directory as the root, which is why they live in a self-contained subtree
# rather than being folded into this repo's own `src/`. The ablation-prediction driver reuses that
# loading infra and adds the ablation hooks + prediction storage here.
#
# The model inference code is vendored (src/models/slt/vendor/{sltbaselines,slrt}/);
# only checkpoints and frames come from outside the repo.
SLT_INFERENCE_ROOT = Path(os.environ.get(
    "BEYONDBLEU_SLT_INFERENCE", str(SRC / "models" / "slt" / "inference")))
# Model checkpoints, laid out as model_registry.CHECKPOINTS describes:
#   <model>/<phoenix|csl>/best_checkpoint.pth, mbart/<phoenix|csl>/{MBart_trimmed,mytran}
#   singlestream/<phoenix|csl>/{s2t,s2g}/best.ckpt, shared/s3ds_*_ckpt
SLT_CHECKPOINTS_ROOT = Path(os.environ.get(
    "BEYONDBLEU_SLT_CHECKPOINTS", str(EXTERNAL / "checkpoints")))
# Frame roots the inference dataloaders read (exported as PHOENIX_ROOT / CSLDAILY_ROOT):
#   Phoenix: data_root + "images/<split>/<video>/imagesNNNN.png"
#   CSL:     data_root used DIRECTLY as the frames_512x512 base + "<sample>/NNNNNN.jpg"
SLT_PHOENIX_ROOT = os.environ.get(
    "BEYONDBLEU_SLT_PHOENIX", str(EXTERNAL / "phoenix-2014t"))
# NB: an empty/missing frames root surfaces far
# downstream as `IndexError: index 0 is out of bounds for dimension 0 with size 0`
# in the sltbaselines collate (it pads a zero-length video), not as a path error.
SLT_CSLDAILY_ROOT = os.environ.get(
    "BEYONDBLEU_SLT_CSLDAILY", str(EXTERNAL / "csl-daily" / "sentences" / "frames_512x512"))

# --- SLT spatial-ablation segmentation masks --------------------------------
# Per-video face/hands masks for the SPATIAL ablation conditions (mask_face,
# mask_hands, mask_face_hands and their *_bbox variants), consumed by the
# run_spatial_ablation hook in src/models/slt/ablation_ops.py. Not distributed; the
# paper's were produced with the FASHN Human Parser (see ablation_predictions.py).
# Layout:
#   Phoenix: {SLT_SEG_ROOT}/phoenix/{split}/{video_id}.npz
#   CSL:     {SLT_SEG_ROOT}/csl/{sample_id}.npz          (flat, no split subdir)
# Each NPZ holds boolean per-frame region masks (keys: face, hands) at the ORIGINAL
# frame resolution (T, H, W); the hook applies the model's own resize+crop transform
# before zeroing pixels.
SLT_SEG_ROOT = Path(os.environ.get("SLT_SEG_ROOT", str(EXTERNAL / "slt_segmentation")))

# mBART tokenizer + visual-encoder (mytran, LD decoder arch config), per dataset, in
# the checkpoint tree. They MUST be the vocab-consistent pair the checkpoints were
# trained with: the sltbaselines release's trimmed mBART (MBart_trimmed) and its
# 3-layer mytran config, NOT a differently trimmed mBART.
SLT_MBART = {ds: SLT_CHECKPOINTS_ROOT / "mbart" / ds / "MBart_trimmed" for ds in ("phoenix", "csl")}
SLT_MYTRAN = {ds: SLT_CHECKPOINTS_ROOT / "mbart" / ds / "mytran" for ds in ("phoenix", "csl")}


def setup_slt_compute_env() -> None:
    """Put the SLT inference code on sys.path and export the env vars its
    config/paths system reads (checkpoints + frame roots). Call from the
    ablation-prediction driver before importing its `src.*`. No-op-safe to call twice."""
    if SLT_INFERENCE_ROOT.is_dir() and str(SLT_INFERENCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SLT_INFERENCE_ROOT))
    # Serialize CUDA launches: the sltbaselines + transformers-5.x generation path
    # otherwise triggers an async device-side assert during batched/streamed decode.
    # The workload is visual-frontend-bound so the serialization cost is minor.
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")
    os.environ.setdefault("CHECKPOINTS_ROOT", str(SLT_CHECKPOINTS_ROOT))
    os.environ.setdefault("PHOENIX_ROOT", SLT_PHOENIX_ROOT)
    os.environ.setdefault("CSLDAILY_ROOT", SLT_CSLDAILY_ROOT)


def portable(path) -> str:
    """A path as it should be written into a tracked output file.

    Relative to the root it lives under, named by that root's variable, or
    relative to the repo; never an absolute path from the machine that ran it.
    """
    p = Path(path).absolute()
    for name, root in (("$BEYONDBLEU_SLT_CHECKPOINTS", SLT_CHECKPOINTS_ROOT),
                       ("$BEYONDBLEU_DATA_ROOT", DATA_ROOT),
                       ("$BEYONDBLEU_EXTERNAL", EXTERNAL),
                       ("", REPO)):
        try:
            rel = p.relative_to(Path(root).absolute())
        except ValueError:
            continue
        return f"{name}/{rel}" if name else str(rel)
    return p.name


def require(path: Path, what: str) -> Path:
    """Fail fast with an actionable message if a required path is missing."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{what} not found at {path}. Set the matching variable in site.env "
            f"(see site.env.template, or run scripts/setup_site.sh) or pass the CLI override.")
    return Path(path)
