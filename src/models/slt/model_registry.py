"""SLT model registry for the input-ablation experiments.

Model-specific config: which sign-language-translation models are compared, their
display labels, and the fixed order they appear in every table/figure. The ablation
BLEU-4 scores for each model live under
``results/main/ablation_bleu_scores/{model_key}_ablation_bleu.json``.
"""

from __future__ import annotations

# Phoenix-2014T: models with ablation scores (the "phoenix" section of their file).
MODELS_PHOENIX: dict[str, str] = {
    "gfslt_vlp": "GFSLT-VLP",
    "signcl": "SignCL",
    "cico": "CiCo",
    "fla_llm": "FLA-LLM",
    "c2rl": "C2RL",
    "singlestream": "SingleStream",
}

# CSL-Daily: same six models (the "csl" section).
MODELS_CSL: dict[str, str] = dict(MODELS_PHOENIX)


def models_for(dataset: str) -> dict[str, str]:
    return MODELS_PHOENIX if dataset == "phoenix" else MODELS_CSL


# Fixed display order (by model label) for every table and heatmap. Models absent
# from a dataset are skipped; any extras trail behind in registry order.
DISPLAY_ORDER: list[str] = ["SingleStream", "CiCo", "FLA-LLM", "SignCL", "GFSLT-VLP", "C2RL"]


# ── Ablation-prediction (compute) config ──────────────────────────────────────
# The five sltbaselines models, ablated via hooks on feature_extract_forward.
SLT_FAMILIES: list[str] = ["gfslt_vlp", "signcl", "cico", "fla_llm", "c2rl"]

# The SLRT-family model (TwoStreamNetwork codebase, inference code vendored at
# src/models/slt/vendor/slrt/).
#
#   singlestream  raw-video -> text, RGB only (the video-only variant of TwoStream);
#                 the wrapper loads frames itself, so batches need only sample names.
#
# SingleStream exposes no `model.feature_extract_forward`, so its corruptions attach
# to the wrapper's own `_build_batch_videos` instead (see ablation_ops.run_slrt_*).
# Gaussian noise therefore corrupts the raw frames here, whereas for the sltbaselines
# models it corrupts inputs_embeds (post-encoder).
SLRT_FAMILIES: list[str] = ["singlestream"]

# Families whose batches carry sample names only (the wrapper resolves frames itself,
# so the frame-loading dataloader must be bypassed).
NAME_ONLY_FAMILIES: set[str] = {"singlestream"}

# Every family the prediction driver accepts.
ALL_FAMILIES: list[str] = SLT_FAMILIES + SLRT_FAMILIES

# Dataset-registry names used by src/models/slt/inference/.
DATASET_NAME = {"phoenix": "phoenix2014t", "csl": "csldaily"}

# Checkpoints under SLT_CHECKPOINTS_ROOT (BEYONDBLEU_SLT_CHECKPOINTS), one per
# (family, dataset): <family>/<phoenix|csl>/best_checkpoint.pth, with the trimmed
# mBART beside them at mbart/<phoenix|csl>/{MBart_trimmed,mytran}. See docs/REPRODUCING.md.
CHECKPOINTS: dict[str, dict[str, str]] = {
    fam: {ds: f"{fam}/{ds}/best_checkpoint.pth" for ds in ("phoenix", "csl")}
    for fam in SLT_FAMILIES
}

# Model directory key (label -> filesystem-safe key used for prediction storage
# and the precomputed-scores tree). Matches the ablation-scores layout.
FAMILY_TO_KEY = {f: f for f in SLT_FAMILIES + SLRT_FAMILIES}

# The six conditions of the paper's main retention figures.
PRIMARY_CONDITIONS: list[str] = [
    "baseline", "gaussian_noise", "temporal_shuffle_frames",
    "mask_hands", "mask_face", "mask_face_hands",
]


# Non-spatial conditions: (name, kind, params). kind: "baseline" | "embed" | "frame".
#   embed: apply an embed transform to inputs_embeds (AFTER the visual encoder).
#   frame: rewrite src_input["input_ids"], the raw frame stack (BEFORE it).
CORE_TEMPORAL_CONDITIONS: list[tuple] = [
    ("baseline",                 "baseline",  {}),
    ("gaussian_noise",           "embed",     {"fn": "gaussian_noise"}),
    ("temporal_shuffle_frames",  "frame",     {"fn": "temporal_shuffle_frames"}),
]


# Spatial masking conditions: zero the pixels of body-part regions in the raw frame
# tensor (src_input["input_ids"]) before the visual encoder, using the precomputed
# per-video segmentation masks under SLT_SEG_ROOT (see src/models/slt/spatial_masks.py).
# kind: "spatial".
#   params["regions"]: region-mask keys to union and zero (subset of face/hands).
#
# Each region is run in two variants from the same segmentation masks:
#   plain: occlude the segmented region itself. The hole keeps the outline of the
#          articulator, so a hand-shaped void still shows the handshape.
#   _bbox: occlude each blob's bounding box (per connected component, so the two
#          hands stay separate). Removes the silhouette, at the cost of a harsher
#          ablation that also covers nearby background.
SPATIAL_CONDITIONS: list[tuple] = [
    ("mask_hands",           "spatial", {"regions": ("hands",),         "boxify": False}),
    ("mask_face",            "spatial", {"regions": ("face",),          "boxify": False}),
    ("mask_face_hands",      "spatial", {"regions": ("face", "hands"),  "boxify": False}),
    ("mask_hands_bbox",      "spatial", {"regions": ("hands",),         "boxify": True}),
    ("mask_face_bbox",       "spatial", {"regions": ("face",),          "boxify": True}),
    ("mask_face_hands_bbox", "spatial", {"regions": ("face", "hands"),  "boxify": True}),
]

# Every condition in the paper (Appendix "Input Corruption"); the decode default.
ALL_ABLATION_CONDITIONS: list[tuple] = CORE_TEMPORAL_CONDITIONS + SPATIAL_CONDITIONS
