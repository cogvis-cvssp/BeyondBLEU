#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# ablation_predictions.py: decode the SLT models under the paper's input corruptions.
#
# Runs inference for the six systems (gfslt_vlp, signcl, cico, fla_llm, c2rl,
# singlestream) on Phoenix-2014T and CSL-Daily under the paper's conditions
# (Appendix "Input Corruption"): baseline, gaussian_noise, temporal_shuffle_frames,
# and the spatial masks mask_hands, mask_face, mask_face_hands plus their
# bounding-box variants (*_bbox). Stores the per-sample hypotheses so they can be
# scored with the QA metric, and records each condition's corpus BLEU-4.
#
# SPATIAL conditions zero the face/hands pixels in the raw frame tensor before the
# visual encoder, using per-video segmentation masks under SLT_SEG_ROOT. The masks
# are not distributed; MISSING_MASKS_HELP below says how to produce them. A run that
# requests a spatial condition without its masks stops before decoding anything.
#
# Model and data loading go through src/models/slt/inference/ (wrappers around the
# vendored sltbaselines and SLRT code); the corruption hooks are in
# src/models/slt/ablation_ops.py. Checkpoints are read from SLT_CHECKPOINTS_ROOT
# (BEYONDBLEU_SLT_CHECKPOINTS in site.env).
#
# OUTPUTS (results/main/slt_predictions/<model>/ablation_predictions/<dataset>/<condition>.json):
#   {model, dataset, condition, checkpoint, n, bleu_4, predictions:[{sample_id,
#    prediction, reference}]}
#
# REQUIREMENTS: the `beyondbleu` conda env (torch/transformers + sltbaselines
# deps) and a free GPU. Run:
#   conda activate beyondbleu
#   python src/experiments/slt/ablation_predictions.py --skip-existing
#   python src/experiments/slt/ablation_predictions.py --models c2rl --datasets phoenix
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

# CSL-Daily scoring: space every CJK char so sacrebleu's 13a tokenizer treats each
# as a token (matches the cached-score convention).
_CJK_RE = re.compile(r"([一-鿿　-〿＀-￯])")
_FW_TO_ASCII = str.maketrans({"？": "?", "，": ",", "！": "!", "：": ":", "；": ";",
                              "（": "(", "）": ")", "、": ",", "　": " "})


def _char_join_cjk(text: str) -> str:
    if not text:
        return text
    return re.sub(r"\s+", " ", _CJK_RE.sub(r" \1 ", text.translate(_FW_TO_ASCII))).strip()


# The trimmed mBART tokenizer keeps the target-language token (e.g. "de_DE", "zh_CN")
# as a NON-special token, so skip_special_tokens does not remove it from the decoded
# hypothesis. Strip a single leading mBART lang-code token so stored predictions are
# clean and BLEU is comparable to the cached scores.
_LANG_TOKEN_RE = re.compile(r"^\s*[a-z]{2}_[A-Z]{2}\s+")


def _clean_pred(text: str) -> str:
    return _LANG_TOKEN_RE.sub("", text or "").strip()


def _score_bleu(dataset: str, preds, refs):
    """Corpus BLEU-4 using the ORIGINAL sltbaselines eval convention, so the numbers
    reproduce the published baselines (e.g. gfslt Phoenix 22.2, not 21.1):
      phoenix -> append ' .' to both hyp and ref (train_slt.py:782);
      csl     -> CJK char-join both sides."""
    from metrics import corpus_bleu  # noqa: E402  (src on path by call time)
    if not preds:
        return None
    if dataset == "csl":
        h = [_char_join_cjk(p) for p in preds]
        r = [_char_join_cjk(x) for x in refs]
    else:
        h = [p + " ." for p in preds]
        r = [x + " ." for x in refs]
    return round(corpus_bleu(h, r), 4)

sys.path.insert(0, str(next(p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "bootstrap.py").exists())))  # locate src/ (robust to repo layout)
import bootstrap  # noqa: E402  (paths first)
bootstrap.setup_slt_compute_env()  # inference code on sys.path + checkpoint/frame env vars

import torch  # noqa: E402
from model_registry import (  # noqa: E402  # type: ignore[import-not-found]
    ALL_ABLATION_CONDITIONS,
    ALL_FAMILIES,
    CHECKPOINTS,
    DATASET_NAME,
    FAMILY_TO_KEY,
    NAME_ONLY_FAMILIES,
    SLRT_FAMILIES,
)
from ablation_ops import (  # noqa: E402  # type: ignore[import-not-found]
    EMBED_FNS,
    FRAME_FNS,
    run_beam_search,
    run_embed_ablation,
    run_frame_ablation,
    run_slrt_frame_ablation,
    run_slrt_noise_ablation,
    run_slrt_spatial_ablation,
    run_spatial_ablation,
)
from ablation_scores import update_scores  # noqa: E402  # type: ignore[import-not-found]
from compute_report import (  # noqa: E402  # type: ignore[import-not-found]
    build_compute_report,
    snapshot_environment,
    write_compute_report,
)

_DEFAULT_PRED_ROOT = bootstrap.SLT_PREDICTIONS_DIR
PRED_ROOT = _DEFAULT_PRED_ROOT
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Only let a run update the real ablation-scores cache when it writes to the real
# prediction tree over the FULL split: a smoke test (--out-root elsewhere, or
# --limit) must never overwrite genuine BLEU-4 numbers with partial ones.
_CACHE_SCORES = True


def _load_inference():
    """Import the SLT inference loading infra + register wrappers/datasets."""
    from src.utils.config import load_config
    from src.models import get_model     # registers all six models
    from src.data.registry import get_dataset
    import src.data.phoenix2014t         # noqa: F401
    import src.data.csldaily             # noqa: F401
    return load_config, get_model, get_dataset


class _NameOnlyLoader:
    """DataLoader-shaped iterator over sample names.

    The SLRT wrappers resolve their own inputs (SingleStream reads raw frames from
    PHOENIX_ROOT / CSLDAILY_ROOT), so the heavy frame-loading dataloader must be
    bypassed. Yields the ``(src_input, tgt_input)`` shape their run_inference expects.
    """

    def __init__(self, names, batch_size: int = 1):
        self._names = list(names)
        self._bs = max(1, int(batch_size))

    def __iter__(self):
        for i in range(0, len(self._names), self._bs):
            chunk = self._names[i:i + self._bs]
            yield ({}, {"name": chunk, "sample_ids": chunk})

    def __len__(self):
        return (len(self._names) + self._bs - 1) // self._bs


def _pred_path(model_key: str, dataset: str, condition: str) -> Path:
    return PRED_ROOT / model_key / "ablation_predictions" / dataset / f"{condition}.json"


def _save(model_key, family, dataset, condition, ckpt, ids, preds, name_to_text) -> Path:
    preds = [_clean_pred(p) for p in preds]   # strip leaked mBART lang-code prefix
    refs = [name_to_text.get(sid, "") for sid in ids]
    rows = [{"sample_id": sid, "prediction": p, "reference": r}
            for sid, p, r in zip(ids, preds, refs)]
    # Predictions stored RAW/clean; bleu_4 uses the original sltbaselines eval
    # convention (phoenix ' .' append / csl char-join) to match published baselines.
    bleu4 = _score_bleu(dataset, preds, refs)
    out = _pred_path(model_key, dataset, condition)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": family, "dataset": dataset, "condition": condition,
        "checkpoint": bootstrap.portable(ckpt), "n": len(rows), "bleu_4": bleu4,
        "predictions": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    # Also record the score in the model's <model>_ablation_bleu.json, which is what
    # AblationScoresLoader (data/dataloaders/ablation_scores.py) and so the retention
    # heatmap read. Without this, a regenerated prediction never reaches the figure.
    if bleu4 is not None and _CACHE_SCORES:
        update_scores(bootstrap.ABLATION_SCORES_DIR, model_key, dataset,
                      {condition: {"bleu_4": bleu4}})
    try:
        shown = out.relative_to(bootstrap.REPO)
    except ValueError:
        shown = out
    print(f"    saved {condition}: {len(rows)} preds, BLEU-4={bleu4} -> {shown}", flush=True)
    return out


def _build_model_and_data(load_config, get_model, get_dataset, family, dataset, split):
    """Mirror the inference code's run_one loading: config -> checkpoint override -> model + dataset."""
    dataset_name = DATASET_NAME[dataset]
    if family in SLRT_FAMILIES:
        return _build_slrt_model_and_data(load_config, get_model, get_dataset,
                                          family, dataset, dataset_name, split)
    ckpt = bootstrap.SLT_CHECKPOINTS_ROOT / CHECKPOINTS[family][dataset]
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint missing: {ckpt}")
    config = load_config(family, dataset_name)
    config["model"]["checkpoint_path"] = str(ckpt)
    mbart = bootstrap.SLT_MBART[dataset]
    mytran = bootstrap.SLT_MYTRAN[dataset]
    config["model"]["mbart_path"] = str(mbart)
    config["model"]["visual_encoder_path"] = str(mytran)
    config["model"]["mbart_path_csldaily"] = str(bootstrap.SLT_MBART["csl"])
    config["model"]["visual_encoder_path_csldaily"] = str(bootstrap.SLT_MYTRAN["csl"])
    config["model"].setdefault("visual_encoder_config_fallback", str(bootstrap.SLT_MYTRAN["phoenix"]))
    cfg_file = config["model"].get("config_file")
    if cfg_file and not Path(cfg_file).is_absolute():
        config["model"]["config_file"] = str((bootstrap.SLT_INFERENCE_ROOT / cfg_file).resolve())
    saved_cwd = os.getcwd()
    os.chdir(bootstrap.SLT_INFERENCE_ROOT)
    try:
        model_wrapper = get_model(family, config=config, device=DEVICE)
    finally:
        os.chdir(saved_cwd)
    model_wrapper.model.eval()
    # Silence the HF "both max_new_tokens and max_length set" warning: decoding passes
    # max_new_tokens (150), which already governs, so drop the stale max_length=1024
    # the mBART generation_config carries.
    _mb = getattr(model_wrapper.model, "mbart", None)
    if _mb is not None and getattr(_mb, "generation_config", None) is not None:
        _mb.generation_config.max_length = None
    dataset_obj = get_dataset(dataset_name, config=config, split=split)
    name_to_text = dict(zip(dataset_obj.get_sample_names(), dataset_obj.get_references()))
    return model_wrapper, dataset_obj, name_to_text, ckpt, config


def _build_slrt_model_and_data(load_config, get_model, get_dataset, family, dataset,
                               dataset_name, split):
    """Load an SLRT-family model (singlestream).

    Deliberately does NOT apply the sltbaselines path overrides used for the other
    five families: the SLRT configs carry their own checkpoint / mBART / SLRT-YAML
    layout (`checkpoint_path`, `s2g_ckpt_path`, `slrt_config`, ...) whose relative
    `checkpoints/...` paths resolve onto CHECKPOINTS_ROOT. Passing the sltbaselines
    mbart_path/visual_encoder_path here would point the loader at the wrong assets.
    We only promote the *_csldaily keys, so the CSL tokenizer/checkpoint pair stays
    consistent.
    """
    config = load_config(family, dataset_name)
    if dataset == "csl":
        for base_key in ("mbart_path", "visual_encoder_path", "config_file",
                         "checkpoint_path", "slrt_config", "s2g_ckpt_path",
                         "s3d_pretrained"):
            csl_val = config["model"].get(f"{base_key}_csldaily")
            if csl_val:
                config["model"][base_key] = csl_val
    saved_cwd = os.getcwd()
    os.chdir(bootstrap.SLT_INFERENCE_ROOT)   # relative checkpoints/ + configs/ paths resolve here
    try:
        model_wrapper = get_model(family, config=config, device=DEVICE)
    finally:
        os.chdir(saved_cwd)
    model_wrapper.model.eval()
    dataset_obj = get_dataset(dataset_name, config=config, split=split)
    name_to_text = dict(zip(dataset_obj.get_sample_names(), dataset_obj.get_references()))
    return model_wrapper, dataset_obj, name_to_text, "(slrt config)", config


def _frame_size_from_cfg(cfg) -> int:
    """The resize target (square) the frames were resized to before the center-crop,
    needed to reproduce the frame transform when building spatial pixel masks."""
    dc = cfg.get("dataset", {}) if isinstance(cfg, dict) else {}
    fs = dc.get("frame_size", 256)
    if isinstance(fs, (list, tuple)):
        fs = fs[0]
    return int(fs)


def _spatial_masks_available(seg_root, dataset, split) -> bool:
    root = Path(seg_root)
    d = root / "phoenix" / split if dataset == "phoenix" else root / "csl"
    return d.is_dir() and any(d.glob("*.npz"))


MISSING_MASKS_HELP = """\
The spatial masking conditions need per-video face and hand masks, which are not
distributed with this repository. The paper's masks were produced with the FASHN Human
Parser (https://huggingface.co/fashn-ai/fashn-human-parser), a SegFormer human-parsing
model. To reproduce them, run it on every test frame and save one .npz per video with
boolean arrays `face` and `hands` of shape (frames, height, width) at the original frame
resolution:
    $SLT_SEG_ROOT/phoenix/test/<video>.npz
    $SLT_SEG_ROOT/csl/<video>.npz
then set SLT_SEG_ROOT in site.env. The bounding-box variants are derived from these
masks at load time. To decode without the masking conditions, pass --conditions with
the non-spatial ones. See also the "Spatial masks" paragraph of the README."""


def _run_family_dataset(apis, family, dataset, split, conditions, batch_size, skip_existing,
                        limit=None):
    load_config, get_model, get_dataset = apis
    model_key = FAMILY_TO_KEY[family]
    todo = [c for c in conditions
            if not (skip_existing and _pred_path(model_key, dataset, c[0]).exists())]
    if not todo:
        print(f"  [{family}/{dataset}] all conditions cached, skipping.", flush=True)
        return 0
    print(f"\n=== {family} / {dataset} ({len(todo)}/{len(conditions)} conditions) ===", flush=True)

    model_wrapper, dataset_obj, name_to_text, ckpt, _cfg = _build_model_and_data(
        load_config, get_model, get_dataset, family, dataset, split)

    name_only = family in NAME_ONLY_FAMILIES
    if name_only:
        names = dataset_obj.get_sample_names()
        loader_bs = _NameOnlyLoader(names, batch_size)
    else:
        loader_bs = dataset_obj.get_dataloader(batch_size=batch_size, num_workers=4, shuffle=False)
    loader_1 = None

    def _loader1():
        nonlocal loader_1
        if loader_1 is None:
            loader_1 = (_NameOnlyLoader(dataset_obj.get_sample_names(), 1) if name_only
                        else dataset_obj.get_dataloader(batch_size=1, num_workers=4,
                                                        shuffle=False))
        return loader_1

    n_decoded = 0
    for name, kind, params in todo:
        if kind == "baseline":
            preds, ids = run_beam_search(model_wrapper, loader_bs, desc=name, limit=limit)
        elif kind == "embed":
            # The SLRT family has no inputs_embeds hook; gaussian_noise corrupts its
            # raw frames instead (both destroy the signal outright).
            if name_only:
                preds, ids = run_slrt_noise_ablation(model_wrapper, loader_bs,
                                                     desc=name, limit=limit)
            else:
                preds, ids = run_embed_ablation(model_wrapper, loader_bs,
                                                EMBED_FNS[params["fn"]],
                                                desc=name, limit=limit)
        elif kind == "frame":
            # Raw-frame transform before the visual encoder. The SLRT families load
            # their own frames, so their hook goes on the wrapper instead of on
            # feature_extract_forward: same permutation, different attachment point.
            if name_only:
                preds, ids = run_slrt_frame_ablation(model_wrapper, loader_bs,
                                                     desc=name, limit=limit)
            else:
                preds, ids = run_frame_ablation(model_wrapper, loader_bs,
                                                FRAME_FNS[params["fn"]],
                                                desc=name, limit=limit)
        elif kind == "spatial":
            # Pixel-region masking needs per-video batches (name_batch[0] keys the masks).
            # The segmentation masks trace the face/hand outline; the *_bbox conditions
            # box each blob so the silhouette stops showing the articulator it is
            # meant to hide.
            boxify = bool(params.get("boxify", False))
            if name_only:
                preds, ids = run_slrt_spatial_ablation(
                    model_wrapper, _loader1(), params["regions"], bootstrap.SLT_SEG_ROOT,
                    dataset, split=split, desc=name, limit=limit, boxify=boxify)
            else:
                preds, ids = run_spatial_ablation(
                    model_wrapper, _loader1(), params["regions"], bootstrap.SLT_SEG_ROOT,
                    dataset, _frame_size_from_cfg(_cfg), split=split, desc=name,
                    limit=limit, boxify=boxify)
        else:
            raise ValueError(f"unknown condition kind {kind!r}")
        _save(model_key, family, dataset, name, ckpt, ids, preds, name_to_text)
        n_decoded += len(ids)

    del model_wrapper
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return n_decoded


def main() -> None:
    global PRED_ROOT, _CACHE_SCORES
    p = argparse.ArgumentParser(description="Decode the SLT models under the paper's input corruptions.")
    p.add_argument("--models", nargs="+", default=ALL_FAMILIES, choices=ALL_FAMILIES,
                   help="Default: all six systems.")
    p.add_argument("--datasets", nargs="+", default=["phoenix", "csl"], choices=["phoenix", "csl"])
    p.add_argument("--conditions", nargs="+", default=None,
                   choices=[c[0] for c in ALL_ABLATION_CONDITIONS],
                   help="Subset of condition names (default: all of the paper's conditions).")
    p.add_argument("--split", default="test")
    p.add_argument("--batch-size", type=int, default=1,
                   help="Batch size for baseline/embed/frame conditions (spatial always uses 1). "
                        "Keep at 1: batched decoding of variable-length full-frame videos can "
                        "trigger a CUDA device-side assert in the padded generation path.")
    p.add_argument("--limit", type=int, default=0,
                   help="Decode only the first N samples per condition (0 = all; use for smoke tests).")
    p.add_argument("--skip-existing", action="store_true", help="Skip conditions already saved.")
    p.add_argument("--out-root", type=Path, default=PRED_ROOT,
                   help="Root for predictions (default: results/main/slt_predictions; point elsewhere for smoke tests).")
    args = p.parse_args()
    limit = None if args.limit <= 0 else args.limit
    PRED_ROOT = args.out_root
    PRED_ROOT.mkdir(parents=True, exist_ok=True)  # so the compute report can be written
    _CACHE_SCORES = (PRED_ROOT == _DEFAULT_PRED_ROOT) and limit is None

    conditions = ALL_ABLATION_CONDITIONS
    if args.conditions:
        want = set(args.conditions)
        conditions = [c for c in ALL_ABLATION_CONDITIONS if c[0] in want]

    missing = [d for d in args.datasets
               if any(kind == "spatial" for _, kind, _ in conditions)
               and not _spatial_masks_available(bootstrap.SLT_SEG_ROOT, d, args.split)]
    if missing:
        sys.exit(f"No spatial masks for {', '.join(missing)} under {bootstrap.SLT_SEG_ROOT}.\n\n"
                 f"{MISSING_MASKS_HELP}")

    if DEVICE != "cuda":
        print("WARNING: no CUDA device; SLT inference will be extremely slow or may fail.", flush=True)

    apis = _load_inference()
    env = snapshot_environment()
    t0 = time.time()
    total_decoded = 0
    for dataset in args.datasets:
        for family in args.models:
            try:
                total_decoded += _run_family_dataset(
                    apis, family, dataset, args.split, conditions, args.batch_size,
                    args.skip_existing, limit=limit)
            except Exception as e:  # noqa: BLE001  (one model/dataset failing shouldn't abort the sweep)
                import traceback
                print(f"  [{family}/{dataset}] FAILED: {e}\n{traceback.format_exc()}", flush=True)

    wall = time.time() - t0
    comp = build_compute_report(env, wall_clock_s=wall, concurrency=1,
                                llm_calls_new=total_decoded, model="slt-ablation", backend="local")
    write_compute_report(PRED_ROOT, comp)
    print(f"\nDecoded {total_decoded} samples in {wall:.0f}s.")
    print(f"-> predictions under {PRED_ROOT}/<model>/ablation_predictions/<dataset>/")
    print(f"-> compute report: {PRED_ROOT/'compute_report.txt'}")


if __name__ == "__main__":
    main()
