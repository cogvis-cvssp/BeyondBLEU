from __future__ import annotations

# -----------------------------------------------------------------------------
# ablation_ops.py: input-corruption hooks for the SLT models.
#
# Each sltbaselines model exposes `model.feature_extract_forward(src_input) ->
# (inputs_embeds, attention_mask, mid)`. We temporarily patch it to transform the
# visual input or features, then run beam-search decoding:
#   - embed conditions (gaussian_noise) apply a pure transform to inputs_embeds,
#     i.e. AFTER the visual encoder;
#   - frame conditions (temporal_shuffle_frames) rewrite the raw frame tensor in
#     src_input BEFORE the visual encoder;
#   - spatial conditions zero pixel regions in the raw frame tensor.
# SingleStream has no feature_extract_forward, so its hooks (run_slrt_*) attach to
# the wrapper's own `_build_batch_videos` instead.
# The model objects come from the wrappers in src/models/slt/inference/; this
# module contains only the ablation logic.
# -----------------------------------------------------------------------------

import hashlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from tqdm import tqdm


# ── Embed transforms (post-encoder) ───────────────────────────────────────────

def gaussian_noise_embeds(e: torch.Tensor, key: str = "", seed_salt: int = 0) -> torch.Tensor:
    """Replace inputs_embeds with Gaussian noise matched to its own mean/std, drawn from
    a generator seeded on the batch's sample names, so a rerun redraws the same noise."""
    g = torch.Generator().manual_seed(_seed_for(key, seed_salt))
    noise = torch.randn(e.shape, generator=g).to(e.device, e.dtype)
    return noise * e.std() + e.mean()


# Each takes (inputs_embeds, key), key identifying the batch's samples.
EMBED_FNS: Dict[str, Callable[[torch.Tensor, str], torch.Tensor]] = {
    "gaussian_noise":   gaussian_noise_embeds,
}


# ── Frame transforms (pre-encoder) ────────────────────────────────────────────
#
# The functions here rewrite src_input["input_ids"], the raw frame stack, so the
# permutation happens on actual video frames, before any temporal convolution.
#
# Collate layout (src/models/slt/vendor/sltbaselines/dataloader/datasets.py:collate_fn):
#   input_ids is (sum_i L_i, 3, H, W); sample i occupies [off_i, off_i + L_i) with
#   L_i = src_length_batch[i] = ceil(T_i / 4) * 4 + 16, laid out as
#       [ 8 copies of frame 0 | T_i real frames | L_i - 8 - T_i copies of the last ]
#   T_i itself is not carried in the batch, but 0 <= ceil(T_i/4)*4 - T_i <= 3, so the
#   real frames are exactly the span [8, L_i - 8) plus at most 3 trailing duplicates.
#   We permute that span and leave both pad blocks alone, which keeps L_i (and hence
#   the downstream conv lengths, attention_mask and new_src_length_batch) untouched.

PAD_LEFT = 8
PAD_RIGHT = 8


def _seed_for(key: str, salt: int = 0) -> int:
    """Deterministic per-sample seed, so a rerun reproduces the same permutation."""
    h = hashlib.sha256(f"{key}|{salt}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % (2 ** 31 - 1)


def shuffle_frames(src_input: dict, seed_salt: int = 0) -> dict:
    """Randomly permute each sample's real video frames in src_input["input_ids"].

    Returns a shallow copy of src_input with a new input_ids tensor; every other key
    (lengths, masks, names) is unchanged because the permutation is length-preserving.
    Falls through untouched if the batch does not carry a 4-D frame tensor (e.g. the
    name-only loaders used for the SLRT families)."""
    video = src_input.get("input_ids")
    lengths = src_input.get("src_length_batch")
    if not isinstance(video, torch.Tensor) or video.dim() != 4 or lengths is None:
        return src_input
    names = list(src_input.get("name_batch") or [])
    out = video.clone()
    off = 0
    for i, length in enumerate(int(x) for x in lengths):
        lo, hi = off + PAD_LEFT, off + length - PAD_RIGHT
        if hi - lo > 1:
            key = names[i] if i < len(names) else f"idx{i}"
            g = torch.Generator().manual_seed(_seed_for(key, seed_salt))
            perm = torch.randperm(hi - lo, generator=g).to(video.device)
            out[lo:hi] = video[lo:hi][perm]
        off += length
    return {**src_input, "input_ids": out}


FRAME_FNS: Dict[str, Callable[[dict], dict]] = {
    "temporal_shuffle_frames": shuffle_frames,
}


def shuffle_batch_videos(sgn_videos: torch.Tensor, sgn_lengths, names: Sequence[str],
                         seed_salt: int = 0) -> torch.Tensor:
    """Same permutation, for the SLRT families' own batch layout.

    Those wrappers bypass the sltbaselines collate entirely: they enumerate frame
    paths themselves and hand the model a (B, T_max, 3, H, W) tensor with a separate
    (B,) tensor of true lengths, right-padded by replicating the last frame. Here the
    real span is simply [0, T_i), so no pad arithmetic is needed."""
    out = sgn_videos.clone()
    for i in range(out.size(0)):
        t = int(sgn_lengths[i])
        if t > 1:
            key = names[i] if i < len(names) else f"idx{i}"
            g = torch.Generator().manual_seed(_seed_for(key, seed_salt))
            perm = torch.randperm(t, generator=g).to(out.device)
            out[i, :t] = sgn_videos[i, :t][perm]
    return out


# ── Beam-search decode ────────────────────────────────────────────────────────

def run_beam_search(model_wrapper, dataloader, desc: str = "Inference",
                    limit: Optional[int] = None) -> Tuple[List[str], List[str]]:
    """Decode every batch, returning (translations, sample_ids). `limit` stops early
    (smoke-testing)."""
    translations, ids = [], []
    for batch in tqdm(dataloader, desc=f"  {desc}", leave=False):
        result = model_wrapper.run_inference(batch)
        translations.extend(result["translations"])
        ids.extend(result["sample_ids"])
        if limit and len(ids) >= limit:
            break
    return translations[:limit] if limit else translations, ids[:limit] if limit else ids


# ── Embed-transform ablation ──────────────────────────────────────────────────

def run_embed_ablation(model_wrapper, dataloader, embed_fn: Callable, desc: str = "",
                       limit: Optional[int] = None) -> Tuple[List[str], List[str]]:
    """Patch feature_extract_forward to apply embed_fn to inputs_embeds, then decode."""
    model = model_wrapper.model
    orig = model.feature_extract_forward

    def hooked(src_input):
        inputs_embeds, attention_mask, mid = orig(src_input)
        key = "|".join(map(str, src_input.get("name_batch") or []))
        inputs_embeds = embed_fn(inputs_embeds, key)
        attention_mask = attention_mask[:, : inputs_embeds.shape[1]]
        return inputs_embeds, attention_mask, mid

    model.feature_extract_forward = hooked
    try:
        return run_beam_search(model_wrapper, dataloader, desc=desc, limit=limit)
    finally:
        model.feature_extract_forward = orig


# ── Frame-transform ablation ──────────────────────────────────────────────────

def run_frame_ablation(model_wrapper, dataloader, frame_fn: Callable[[dict], dict],
                       desc: str = "", limit: Optional[int] = None
                       ) -> Tuple[List[str], List[str]]:
    """Patch feature_extract_forward to apply frame_fn to src_input (the raw frame
    tensor) before the visual encoder runs, then decode. Unlike the spatial hook this
    works at any batch size: frame_fn walks src_length_batch to find sample bounds."""
    model = model_wrapper.model
    orig = model.feature_extract_forward

    def hooked(src_input):
        return orig(frame_fn(src_input))

    model.feature_extract_forward = hooked
    try:
        return run_beam_search(model_wrapper, dataloader, desc=desc, limit=limit)
    finally:
        model.feature_extract_forward = orig


def run_slrt_frame_ablation(model_wrapper, dataloader, desc: str = "",
                            limit: Optional[int] = None, seed_salt: int = 0
                            ) -> Tuple[List[str], List[str]]:
    """Frame-level shuffle for the SLRT family (singlestream).

    They expose no feature_extract_forward, so the raw-frame hook goes on the
    wrapper's own loader instead: `_build_batch_videos(sample_ids) -> (sgn_videos,
    sgn_lengths)` is the single point where the decoded clip exists as a tensor,
    before the S3D backbone. Raises if the wrapper lacks it rather than silently
    decoding an unablated baseline."""
    if not hasattr(model_wrapper, "_build_batch_videos"):
        raise AttributeError(
            f"{type(model_wrapper).__name__} has no _build_batch_videos; the SLRT "
            f"frame hook has no point to attach to.")
    orig = model_wrapper._build_batch_videos

    def hooked(sample_ids, frame_paths_lookup=None):
        sgn_videos, sgn_lengths = orig(sample_ids, frame_paths_lookup)
        return shuffle_batch_videos(sgn_videos, sgn_lengths, list(sample_ids),
                                    seed_salt), sgn_lengths

    model_wrapper._build_batch_videos = hooked
    try:
        return run_beam_search(model_wrapper, dataloader, desc=desc, limit=limit)
    finally:
        model_wrapper._build_batch_videos = orig


# ── Spatial (pixel-region) masking ─────────────────────────────────────────────

def _require_mask(seg_path: Path) -> Path:
    """Return seg_path, or raise if the video's mask file is missing, so a spatial
    condition never decodes an unmasked video."""
    if not seg_path.exists():
        raise FileNotFoundError(
            f"spatial mask missing: {seg_path}. Every test video needs a mask file under "
            f"SLT_SEG_ROOT; see the 'Spatial masks' paragraph of docs/REPRODUCING.md.")
    return seg_path


def run_spatial_ablation(model_wrapper, dataloader, regions: Sequence[str],
                         seg_root, dataset: str, frame_size: int, split: str = "test",
                         desc: str = "", limit: Optional[int] = None,
                         boxify: bool = False, box_pad_frac: float = 0.0
                         ) -> Tuple[List[str], List[str]]:
    """Zero the pixels of the given body-part regions (face / hands) in the raw
    frame tensor before the visual encoder, per the precomputed per-video masks.

    Patches feature_extract_forward to intercept src_input["input_ids"] (the
    (T_pad, 3, H, W) frame tensor the sltbaselines collate produces), look up the
    video's region masks by name_batch[0], build the matching pixel mask (temporal
    de-padding + the frame's own resize/crop transform) and multiply the masked
    pixels by zero. Requires per-sample batches (batch_size=1) so name_batch[0]
    identifies the single video whose masks apply. Raises FileNotFoundError if a
    video has no mask file."""
    import spatial_masks as sm  # models/slt on path via bootstrap

    model = model_wrapper.model
    orig = model.feature_extract_forward
    seg_root = Path(seg_root)

    def hooked(src_input):
        names = src_input.get("name_batch") or []
        name = names[0] if names else ""
        video = src_input.get("input_ids")
        if not name or not isinstance(video, torch.Tensor) or video.dim() != 4:
            raise ValueError("spatial masking needs a named (T, 3, H, W) frame batch "
                             "with batch_size=1")
        seg = sm.load_masks(_require_mask(sm.seg_path_for(seg_root, dataset, name, split=split)))
        padded_len = video.shape[0]
        input_size = int(video.shape[-1])
        pmask = sm.build_pixel_mask(seg, regions, padded_len,
                                    input_size=input_size, frame_size=frame_size,
                                    boxify=boxify, box_pad_frac=box_pad_frac)
        keep = torch.from_numpy(~pmask).to(video.device, video.dtype)  # (T,H,W)
        video = video * keep.unsqueeze(1)   # broadcast over the channel dim
        src_input = {**src_input, "input_ids": video}
        return orig(src_input)

    model.feature_extract_forward = hooked
    try:
        return run_beam_search(model_wrapper, dataloader, desc=desc, limit=limit)
    finally:
        model.feature_extract_forward = orig


# ── SLRT-family spatial masking / noise (raw frames, no feature_extract_forward) ──

def _slrt_frame_indices(model_wrapper, sid: str, n_used: int) -> List[int]:
    """Real-frame indices the wrapper actually loaded for `sid`.

    _build_batch_videos caps a clip at dataset_cfg.max_frames with uniform stride
    sampling, so the mask must be indexed the same way or the occlusion drifts off
    the articulator on long videos. Reproduces that arithmetic from the frame count
    on disk; falls back to the identity when nothing was dropped."""
    try:
        n_disk = len(model_wrapper._enumerate_frame_paths(sid))
    except Exception:  # noqa: BLE001  - missing dir already warned about downstream
        return list(range(n_used))
    max_frames = int(getattr(model_wrapper, "_dataset_cfg", {}).get("max_frames", 300))
    if n_disk > max_frames:
        stride = n_disk / max_frames
        return [int(i * stride) for i in range(max_frames)]
    return list(range(n_disk))


def run_slrt_spatial_ablation(model_wrapper, dataloader, regions: Sequence[str],
                              seg_root, dataset: str, split: str = "test",
                              desc: str = "", limit: Optional[int] = None,
                              boxify: bool = False, box_pad_frac: float = 0.0
                              ) -> Tuple[List[str], List[str]]:
    """Zero face/hands pixels for the SLRT families, at _build_batch_videos.

    Same masks and the same boxify treatment as the sltbaselines path, but the frame
    layout differs: (B, T_max, 3, S, S) already resized to S with no centre crop and
    no left pad, right-padded by replicating the last frame."""
    import spatial_masks as sm

    orig = model_wrapper._build_batch_videos
    seg_root = Path(seg_root)

    def hooked(sample_ids, frame_paths_lookup=None):
        vids, lens = orig(sample_ids, frame_paths_lookup)
        out = vids.clone()
        S = int(out.shape[-1])
        for i, sid in enumerate(sample_ids):
            seg_path = _require_mask(sm.seg_path_for(seg_root, dataset, sid, split=split))
            t = int(lens[i])
            idx = _slrt_frame_indices(model_wrapper, sid, t)[:t]
            if len(idx) < t:                      # keep length; hold the last index
                idx = idx + [idx[-1]] * (t - len(idx))
            pmask = sm.build_pixel_mask_indexed(sm.load_masks(seg_path), regions, idx,
                                                input_size=S, boxify=boxify,
                                                box_pad_frac=box_pad_frac)
            keep = torch.from_numpy(~pmask).to(out.device, out.dtype)   # (t, S, S)
            out[i, :t] = out[i, :t] * keep.unsqueeze(1)                 # over channels
        return out, lens

    model_wrapper._build_batch_videos = hooked
    try:
        return run_beam_search(model_wrapper, dataloader, desc=desc, limit=limit)
    finally:
        model_wrapper._build_batch_videos = orig


def run_slrt_noise_ablation(model_wrapper, dataloader, desc: str = "",
                            limit: Optional[int] = None, seed_salt: int = 0
                            ) -> Tuple[List[str], List[str]]:
    """Replace the SLRT clip with Gaussian noise matched to its own mean/std.

    NOTE the asymmetry with the sltbaselines `gaussian_noise`, which corrupts
    inputs_embeds (post-encoder). SLRT exposes no such point, so this corrupts the
    RAW FRAMES instead. Both destroy the visual signal completely (every model
    floors at 0-6% BLEU-4 retention either way), so the heatmap row stays readable,
    but the two are not the identical operation."""
    orig = model_wrapper._build_batch_videos

    def hooked(sample_ids, frame_paths_lookup=None):
        vids, lens = orig(sample_ids, frame_paths_lookup)
        g = torch.Generator().manual_seed(_seed_for("|".join(map(str, sample_ids)), seed_salt))
        noise = torch.randn(vids.shape, generator=g).to(vids.device, vids.dtype)
        return (noise * vids.std() + vids.mean()).clamp_(0.0, 1.0), lens

    model_wrapper._build_batch_videos = hooked
    try:
        return run_beam_search(model_wrapper, dataloader, desc=desc, limit=limit)
    finally:
        model_wrapper._build_batch_videos = orig
