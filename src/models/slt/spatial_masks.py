from __future__ import annotations

# -----------------------------------------------------------------------------
# spatial_masks.py: face / hands region masks for the SLT SPATIAL input-ablation
# conditions (mask_face, mask_hands, mask_face_hands and their *_bbox variants).
#
# The masks are per-video segmentation masks (the paper's were produced with the FASHN
# Human Parser), one NPZ per video under SLT_SEG_ROOT holding boolean (T, H, W) `face`
# and `hands` arrays at the original frame resolution; they are not distributed.
#
# This module loads a video's masks and builds the pixel mask that the ablation hook
# zeros in src_input["input_ids"]. The hook receives the ALREADY temporally-padded +
# spatially-transformed frame tensor (T_pad, 3, input_size, input_size), so
# build_pixel_mask reproduces the exact same transforms the frames underwent:
#   - temporal: 8-frame left-pad (copy of frame 0) + right-pad to
#     ceil(T/4)*4 + 16 (sltbaselines collate_fn);
#   - spatial:  PIL-style resize orig -> (frame_size, frame_size) then a
#     center-crop to (input_size, input_size) (sltbaselines load_imgs +
#     utils.data_augmentation, test phase).
# -----------------------------------------------------------------------------

import math
from pathlib import Path
from typing import Dict, Sequence

import numpy as np


def load_masks(npz_path: Path) -> Dict[str, np.ndarray]:
    """Load a video's region masks: {"face": (T,H,W) bool, "hands": (T,H,W) bool}."""
    with np.load(str(npz_path)) as z:
        return {"face": z["face"].astype(bool), "hands": z["hands"].astype(bool)}


def _padded_to_real(p: int, padded_len: int, t_mask: int, left_pad: int = 8) -> int:
    """Map a padded-frame index back to a real (mask) frame index.

    The sltbaselines collate pads to ceil(T/4)*4 + 16 with `left_pad` leading copies
    of frame 0 and trailing copies of the last frame. When that reconstruction is
    consistent with the mask's frame count we invert it exactly; otherwise (e.g. the
    loader subsampled a >max_length video) we fall back to a linear stretch."""
    expected = math.ceil(t_mask / 4.0) * 4 + 16
    if expected == padded_len:
        return int(np.clip(p - left_pad, 0, t_mask - 1))
    return min(int(p * t_mask / max(padded_len, 1)), t_mask - 1)


def boxify_frame(m: np.ndarray, pad_frac: float = 0.0, min_pad: int = 0,
                 min_area: int = 4) -> np.ndarray:
    """Replace every connected blob in a (H, W) bool mask with its filled bbox.

    The segmentation masks trace the outline of the face and hands, so the silhouette
    itself leaks the information the occlusion is meant to remove (a hand-shaped hole
    still shows the handshape). The *_bbox conditions use this instead.

    Boxing per CONNECTED COMPONENT, not over the whole region: the two hands are
    separate blobs, and one bbox spanning both would black out the torso between them.
    """
    import cv2
    n, _, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    out = np.zeros_like(m, dtype=bool)
    h_img, w_img = m.shape
    for i in range(1, n):                      # 0 is background
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        px = max(min_pad, int(round(w * pad_frac)))
        py = max(min_pad, int(round(h * pad_frac)))
        out[max(0, y - py):min(h_img, y + h + py),
            max(0, x - px):min(w_img, x + w + px)] = True
    return out


def _region_union(seg: Dict[str, np.ndarray], regions: Sequence[str], r: int,
                  boxify: bool, box_pad_frac: float) -> np.ndarray:
    """Union of the requested regions on real frame `r`, each boxed independently
    when `boxify` (so the face box and each hand box stay separate)."""
    shape = next(seg[x] for x in regions if x in seg).shape[1:]
    union = np.zeros(shape, dtype=bool)
    for region in regions:
        if region not in seg:
            continue
        m = seg[region][r]
        union |= boxify_frame(m, box_pad_frac) if boxify else m
    return union


def _transform_mask_frame(m: np.ndarray, frame_size: int, input_size: int) -> np.ndarray:
    """Apply the frame transform to a single (H, W) bool mask: resize the original
    frame to (frame_size, frame_size) [aspect-distorting, matching PIL .resize] then
    center-crop to (input_size, input_size)."""
    import cv2
    r = cv2.resize(m.astype(np.uint8), (frame_size, frame_size),
                   interpolation=cv2.INTER_NEAREST)
    off = (frame_size - input_size) // 2
    return r[off:off + input_size, off:off + input_size] > 0


def build_pixel_mask_indexed(seg: Dict[str, np.ndarray], regions: Sequence[str],
                             frame_indices: Sequence[int], input_size: int,
                             boxify: bool = False, box_pad_frac: float = 0.0
                             ) -> np.ndarray:
    """(len(frame_indices), input_size, input_size) mask for the SLRT frame layout.

    The SLRT wrappers load frames themselves with a plain resize to (input_size,
    input_size), with no resize-then-centre-crop and no 8-frame left pad, so the
    transform here is a single nearest-neighbour resize and the caller supplies the
    exact real-frame indices it used (after any max_frames stride subsampling).
    """
    import cv2
    any_region = next((seg[r] for r in regions if r in seg), None)
    out = np.zeros((len(frame_indices), input_size, input_size), dtype=bool)
    if any_region is None:
        return out
    t_mask = any_region.shape[0]
    cache: Dict[int, np.ndarray] = {}
    for k, r in enumerate(frame_indices):
        r = int(np.clip(r, 0, t_mask - 1))
        if r not in cache:
            union = _region_union(seg, regions, r, boxify, box_pad_frac)
            cache[r] = cv2.resize(union.astype(np.uint8), (input_size, input_size),
                                  interpolation=cv2.INTER_NEAREST) > 0
        out[k] = cache[r]
    return out


def build_pixel_mask(seg: Dict[str, np.ndarray], regions: Sequence[str],
                     padded_len: int, input_size: int, frame_size: int,
                     boxify: bool = False, box_pad_frac: float = 0.0
                     ) -> np.ndarray:
    """Build the (padded_len, input_size, input_size) boolean pixel mask to zero.

    `seg` maps region -> (T, H, W) bool at the original frame resolution. For each
    padded frame we take the union of the requested regions on the corresponding
    real frame, then reproduce the frame's own resize+crop transform. True = zero
    this pixel. Per-real-frame transformed masks are cached so repeated padded
    indices (the pad copies) are transformed once."""
    any_region = next((seg[r] for r in regions if r in seg), None)
    if any_region is None:
        return np.zeros((padded_len, input_size, input_size), dtype=bool)
    t_mask, orig_h, orig_w = any_region.shape
    cache: Dict[int, np.ndarray] = {}
    out = np.zeros((padded_len, input_size, input_size), dtype=bool)
    for p in range(padded_len):
        r = _padded_to_real(p, padded_len, t_mask)
        if r not in cache:
            union = _region_union(seg, regions, r, boxify, box_pad_frac)
            cache[r] = _transform_mask_frame(union, frame_size, input_size)
        out[p] = cache[r]
    return out


# ── path helpers ──────────────────────────────────────────────────────────────

def seg_path_for(seg_root: Path, dataset: str, name: str, split: str = "test") -> Path:
    """Resolve the NPZ path for a sample name.

    Phoenix names look like "test/<video>" (or bare "<video>"); the split subdir is
    always used. CSL names are stored flat by bare id.
    """
    bare = name.split("/")[-1]
    if dataset == "csl":
        return Path(seg_root) / "csl" / f"{bare}.npz"
    if "/" in name:
        split = name.split("/", 1)[0]
    return Path(seg_root) / "phoenix" / split / f"{bare}.npz"
