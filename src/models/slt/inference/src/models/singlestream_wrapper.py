"""Wrapper for SLRT SingleStream end-to-end SLT inference.

Drives the full raw-video to text pipeline:

  1. Load raw RGB frames per sample (uint8 [0,255] to float [0,1] tensors)
  2. S3D backbone produces (B, T_out, D) features
  3. visual_head + VLMapper map to mBART input space
  4. mBART decodes German (Phoenix) or Chinese (CSL-Daily) text

Why a dedicated wrapper: the upstream
``SignLanguageModel(task=S2T)`` constructor hardcodes
``input_type='feature'`` (modelling/model.py:41), which skips S3D
instantiation entirely. We sidestep that by building the model normally,
then attaching a fresh ``S3D_backbone`` to the recognition_network and
flipping its ``input_type`` flag to ``'video'`` so the forward branch at
recognition.py:340-426 takes the live-video path.

Checkpoint layout (Phoenix and CSL-Daily):
  - The S2T checkpoint (``checkpoint_path``) contains
    ``recognition_network.visual_head.* + translation_network.* + vl_mapper.*``
    and no ``visual_backbone`` keys.
  - The S3D backbone weights come from the S2G checkpoint (``s2g_ckpt_path``),
    whose ``recognition_network.visual_backbone.*`` keys are the backbone the S2T
    head was trained against. The backbone is first built from ``s3d_pretrained``
    (the S3D init S2G trained from: action-classification on Phoenix,
    gloss-classification on CSL-Daily), then overlaid with the S2G weights.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

# SLRT (TwoStreamNetwork) inference code, vendored at src/models/slt/vendor/slrt/.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SLRT_ROOT = Path(__file__).resolve().parents[3] / "vendor" / "slrt"

from src.models.base_wrapper import ModelWrapper
from src.models.registry import register_model


# SLRT uses bare top-level imports (`from modelling...`, `from utils...`), and its
# `utils` package would shadow other top-level `utils` modules. Its root goes on
# sys.path only while the model is built.
class _SLRTSysPath:
    """Context manager that scopes SLRT-root sys.path + module cache changes.

    Entering: prepends SLRT_ROOT to sys.path.
    Exiting: removes the inserted path entry and pops any sys.modules cache
    keys whose origin is under SLRT_ROOT (so a later `import utils` from
    sltbaselines resolves to its own module, not SLRT's package).
    """

    def __enter__(self):
        self._added = False
        if str(_SLRT_ROOT) not in sys.path:
            sys.path.insert(0, str(_SLRT_ROOT))
            self._added = True
        self._snapshot = set(sys.modules.keys())
        # Temporarily evict any cached non-SLRT `utils*` modules (e.g.
        # sltbaselines' top-level utils.py which is a file, not a package,
        # so `from utils.misc import ...` would fail to resolve). Stash
        # them so __exit__ can restore the original cache state.
        self._evicted_utils: dict[str, object] = {}
        for cached_name in list(sys.modules.keys()):
            if cached_name != "utils" and not cached_name.startswith("utils."):
                continue
            cached_mod = sys.modules.get(cached_name)
            cached_file = getattr(cached_mod, "__file__", None) or ""
            if str(_SLRT_ROOT) in cached_file:
                continue  # already an SLRT-rooted module, leave in place
            self._evicted_utils[cached_name] = sys.modules.pop(cached_name)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._added:
            try:
                sys.path.remove(str(_SLRT_ROOT))
            except ValueError:
                pass
        # Drop any modules that were loaded from SLRT during this scope.
        for name in list(sys.modules.keys()):
            if name in self._snapshot:
                continue
            mod = sys.modules.get(name)
            file = getattr(mod, "__file__", None) or ""
            if str(_SLRT_ROOT) in file:
                # Keep the SLRT-defined classes our model instance still
                # references; only drop top-level package roots that would
                # shadow sltbaselines (`utils`, `utils.misc`, etc.).
                if name == "utils" or name.startswith("utils."):
                    sys.modules.pop(name, None)
        # Restore any non-SLRT `utils*` modules we evicted on entry. Only
        # restore if the slot is still vacant (the SLRT-rooted variants
        # were just popped above), so we don't trample fresh state.
        for cached_name, cached_mod in self._evicted_utils.items():
            sys.modules.setdefault(cached_name, cached_mod)
        return False


def _load_frames(frame_paths: List[str], target_size: int = 224) -> torch.Tensor:
    """Load + resize raw RGB frames into a (T, 3, H, W) float tensor in [0,1].

    SLRT's recognition.py:augment_preprocess_inputs applies its own
    BGR-flip + (x-0.5)/0.5 normalization at forward time, so we must hand it
    plain RGB-in-[0,1] tensors, NOT ImageNet-normalized ones.
    """
    import cv2
    frames = []
    for fp in frame_paths:
        img = cv2.imread(fp)
        if img is None:
            # Unreadable frame: use a black frame so one bad file does not abort
            # the whole condition (the warning names it).
            import warnings
            warnings.warn(f"Cannot read frame (using black): {fp}")
            img = np.zeros((target_size, target_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        frames.append(img)
    arr = torch.from_numpy(
        # stack on time axis: (T, H, W, 3) to (T, 3, H, W)
        __import__("numpy").stack(frames, axis=0)
    ).permute(0, 3, 1, 2).contiguous().float() / 255.0
    return arr


@register_model("singlestream")
class SingleStreamWrapper(ModelWrapper):
    """Live raw-video to text SLT wrapper for SLRT SingleStream models.

    Constructs ``SignLanguageModel(task=S2T, input_streams=['rgb'])``, then
    overrides the recognition_network to use ``input_type='video'`` with a
    freshly-built S3D backbone carrying the S2G checkpoint's weights.
    """

    # ------------------------------------------------------------------ init

    def __init__(self, config: dict, device: str = "cuda"):
        model_cfg = config["model"]
        dataset_cfg = config.get("dataset", {})
        self._model_config = model_cfg
        self._dataset_cfg = dataset_cfg

        # Per-dataset language plumbing.
        ds_name = dataset_cfg.get("name", "")
        self._is_csldaily = "csl" in ds_name.lower()
        self._lang_code = "zh_CN" if self._is_csldaily else "de_DE"

        with _SLRTSysPath():
            slrt_cfg = self._load_slrt_config(model_cfg, dataset_cfg)
            self._slrt_cfg = slrt_cfg
            self._task = slrt_cfg["task"]
            assert self._task == "S2T", f"singlestream only supports S2T; got {self._task!r}"

            slrt_cfg["device"] = "cpu"

            from modelling.model import build_model

            model = build_model(slrt_cfg)

            # The S2T builder constructs recognition_network with
            # input_type='feature' (model.py:41). For live raw-video inference
            # we need an S3D backbone present AND the forward branch to take
            # the input_type=='video' path. Build a fresh S3D backbone, attach
            # it to recognition_network, and flip the flag.
            self._attach_s3d_backbone(model, model_cfg, slrt_cfg)

            # Load the head + mapper + translation weights from the S2T ckpt.
            self._load_s2t_checkpoint(model, model_cfg, dataset_cfg)

        # Decode with eager attention, the implementation the paper's
        # predictions were produced with.
        if hasattr(model, "translation_network") and hasattr(model.translation_network, "model"):
            mb = model.translation_network.model
            if hasattr(mb, "config"):
                mb.config._attn_implementation = "eager"

        if hasattr(model, "translation_network"):
            self.tokenizer = model.translation_network.text_tokenizer
        else:
            self.tokenizer = None

        super().__init__(model, device)

    # --------------------------------------------------------- config helpers

    def _load_slrt_config(self, model_cfg: dict, dataset_cfg: dict) -> dict:
        slrt_path = (
            model_cfg.get("slrt_config_csldaily")
            if self._is_csldaily
            else model_cfg.get("slrt_config")
        )
        if not slrt_path:
            raise ValueError(
                "singlestream wrapper requires `slrt_config` (and "
                "`slrt_config_csldaily` for CSL-Daily) in the model config; "
                "see configs/models/singlestream.yaml."
            )
        from utils.misc import load_config as _slrt_load_config
        cfg = _slrt_load_config(slrt_path)
        self._resolve_slrt_paths(cfg)
        return cfg

    def _resolve_slrt_paths(self, cfg) -> None:
        """Walk loaded SLRT config and rewrite relative paths to absolute.

        ``checkpoints/...`` strings rebase onto ``paths.checkpoints_root()``
        (CHECKPOINTS_ROOT env var); other relative file paths (by extension)
        resolve against the inference root.
        """
        from src.utils import paths as _paths
        ckpt_root = _paths.checkpoints_root()

        def _rewrite(value):
            if isinstance(value, str) and ("/" in value) and not Path(value).is_absolute():
                if value.startswith("checkpoints/"):
                    return str((ckpt_root / Path(value).relative_to("checkpoints")).resolve())
                if any(value.endswith(ext) for ext in (".ckpt", ".pkl", ".bin", ".pth.tar")):
                    return str((_PROJECT_ROOT / value).resolve())
            return value

        def _walk(node):
            if isinstance(node, dict):
                for k, v in list(node.items()):
                    if isinstance(v, (dict, list)):
                        _walk(v)
                    else:
                        node[k] = _rewrite(v)
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    if isinstance(v, (dict, list)):
                        _walk(v)
                    else:
                        node[i] = _rewrite(v)

        _walk(cfg)

    # --------------------------------------------------- S3D backbone hookup

    def _attach_s3d_backbone(self, model, model_cfg: dict, slrt_cfg: dict) -> None:
        """Build a fresh S3D backbone, load the S2G weights, attach it.

        The S2T build path creates a recognition_network with
        ``input_type='feature'`` and no S3D. We construct one matching the
        SLRT yaml's RecognitionNetwork.s3d block (initialised from
        ``s3d_pretrained``), overlay the ``recognition_network.visual_backbone.*``
        weights from the S2G checkpoint, and register it as
        ``recognition_network.visual_backbone``. Then we flip
        ``recognition_network.input_type='video'`` so the recognition.py:340
        video branch is taken at forward time. Raises if the S2G checkpoint is
        missing or carries no backbone weights.
        """
        from modelling.S3D import S3D_backbone

        s3d_cfg = slrt_cfg["model"]["RecognitionNetwork"]["s3d"]
        # in_channel=3 for rgb; use_block / freeze_block from the SLRT yaml.
        pyramid_cfg = slrt_cfg["model"]["RecognitionNetwork"].get(
            "pyramid", {"version": None, "rgb": None, "pose": None}
        )

        # Resolve the S3D init directory. The wrapper model config overrides the
        # SLRT yaml's path; the per-dataset key wins when set.
        pretrained_ckpt = (
            (model_cfg.get("s3d_pretrained_csldaily") if self._is_csldaily else None)
            or model_cfg.get("s3d_pretrained")
            or s3d_cfg.get("pretrained_ckpt")
        )
        if pretrained_ckpt and not Path(pretrained_ckpt).is_absolute():
            # `checkpoints/...` strings rebase onto CHECKPOINTS_ROOT; other
            # relative paths resolve against the inference root.
            from src.utils import paths as _paths
            p = Path(pretrained_ckpt)
            if p.parts and p.parts[0] == "checkpoints":
                pretrained_ckpt = str((_paths.checkpoints_root() / Path(*p.parts[1:])).resolve())
            else:
                pretrained_ckpt = str((_PROJECT_ROOT / pretrained_ckpt).resolve())
        if not pretrained_ckpt or not Path(pretrained_ckpt).exists():
            raise FileNotFoundError(
                f"S3D pretrained checkpoint dir missing: {pretrained_ckpt!r}. "
                f"Set model.s3d_pretrained in configs/models/singlestream.yaml."
            )

        # Build backbone (loads the s3d_pretrained init inside __init__).
        backbone = S3D_backbone(
            in_channel=3,
            use_block=s3d_cfg.get("use_block", 4),
            freeze_block=s3d_cfg.get("freeze_block", 1),
            stride=s3d_cfg.get("stride", 2),
            pretrained_ckpt=pretrained_ckpt,
            cfg_pyramid=pyramid_cfg,
        )

        # Overlay the trained visual_backbone weights from the SingleStream S2G
        # checkpoint. This is what the S2T head was trained against; without it
        # the head sees untrained-for-the-task features and the decoder collapses
        # to language-model-prior templates.
        s2g_path = (
            (model_cfg.get("s2g_ckpt_path_csldaily") if self._is_csldaily else None)
            or model_cfg.get("s2g_ckpt_path")
        )
        if not s2g_path or not Path(s2g_path).exists():
            raise FileNotFoundError(
                f"SingleStream S2G checkpoint missing: {s2g_path!r}. It provides the "
                f"S3D backbone weights; set s2g_ckpt_path{'_csldaily' if self._is_csldaily else ''} "
                f"in configs/models/singlestream.yaml."
            )
        s2g_ckpt = torch.load(s2g_path, map_location="cpu", weights_only=False)
        s2g_state = (
            s2g_ckpt.get("model_state")
            if isinstance(s2g_ckpt, dict) and "model_state" in s2g_ckpt
            else s2g_ckpt.get("model") if isinstance(s2g_ckpt, dict) and "model" in s2g_ckpt
            else s2g_ckpt
        )
        bb_prefix = "recognition_network.visual_backbone."
        backbone_state = {
            k[len(bb_prefix):]: v
            for k, v in s2g_state.items()
            if k.startswith(bb_prefix)
        }
        if not backbone_state:
            raise ValueError(
                f"S2G checkpoint {s2g_path!r} has no {bb_prefix}* keys."
            )
        missing, unexpected = backbone.load_state_dict(backbone_state, strict=False)
        print(
            f"[SingleStreamWrapper] visual_backbone loaded from S2G "
            f"({Path(s2g_path).name}): {len(backbone_state)} keys "
            f"applied; missing={len(missing)} unexpected={len(unexpected)}"
        )

        backbone.eval()

        # Register on the recognition_network. The forward path checks
        # `self.visual_backbone is not None` so this must be a proper
        # nn.Module attribute (not just a Python attr).
        rec = model.recognition_network
        rec.visual_backbone = backbone
        rec.visual_backbone_keypoint = None
        rec.visual_backbone_twostream = None
        # Flip input_type so the forward path runs the S3D branch rather than
        # the feature branch. input_streams was already set to ['rgb'] by the
        # constructor reading data.input_streams from the SLRT yaml.
        rec.input_type = "video"
        # Provide pyramid cfg with sensible defaults (recognition.py reads
        # cfg['pyramid']['rgb'] etc.). The fresh backbone has self.pyramid=None
        # since pyramid_cfg['rgb'] is None.
        rec.cfg.setdefault("pyramid", pyramid_cfg)

    # ----------------------------------------------------- s2t checkpoint load

    def _load_s2t_checkpoint(self, model, model_cfg: dict, dataset_cfg: dict) -> None:
        """Load head + vl_mapper + translation_network weights.

        The S2T checkpoint does NOT carry visual_backbone keys (those come
        from the S2G checkpoint, see _attach_s3d_backbone). Compute load-fraction
        across the *complete* state_dict and only count visual_backbone
        params as "loaded by S3D init" for the min_load_fraction check.
        """
        from utils.misc import neq_load_customized

        ckpt_path = (
            model_cfg.get("checkpoint_path_csldaily")
            if self._is_csldaily
            else model_cfg.get("checkpoint_path")
        )
        if not ckpt_path:
            raise ValueError(
                "singlestream wrapper requires `checkpoint_path` (and "
                "`checkpoint_path_csldaily` for CSL-Daily)."
            )
        ckpt_file = Path(ckpt_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

        state = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        if "model_state" in state:
            state_dict = state["model_state"]
        elif "model" in state:
            state_dict = state["model"]
        else:
            state_dict = state

        model_state = model.state_dict()
        shape_mismatched = []
        for k in set(state_dict.keys()) & set(model_state.keys()):
            v = state_dict[k]
            if hasattr(v, "shape") and v.shape != model_state[k].shape:
                shape_mismatched.append(k)
        neq_load_customized(model, state_dict, verbose=False)

        # Count load fraction. visual_backbone params were loaded from the S2G
        # checkpoint in _attach_s3d_backbone, so count them as loaded too;
        # otherwise the fraction is depressed by the ~50% of params in the S3D stack.
        loaded_keys = (set(model_state.keys()) & set(state_dict.keys())) - set(shape_mismatched)
        loaded_keys |= {k for k in model_state.keys() if "visual_backbone" in k}
        loaded_params = sum(model_state[k].numel() for k in loaded_keys)
        total_params = sum(t.numel() for t in model_state.values())
        load_fraction = loaded_params / total_params if total_params else 0.0
        min_fraction = float(model_cfg.get("min_load_fraction", 0.85))
        print(
            f"[SingleStreamWrapper] Loaded {loaded_params}/{total_params} "
            f"({load_fraction:.1%}); shape_mismatched={len(shape_mismatched)}; "
            f"threshold={min_fraction:.1%}"
        )
        if load_fraction < min_fraction:
            raise RuntimeError(
                f"SingleStream load covers only {load_fraction:.1%} of model "
                f"params (< {min_fraction:.1%}). shape_mismatched={len(shape_mismatched)}. "
                f"Lower min_load_fraction to override."
            )

    # --------------------------------------------------- batch helpers

    def _resolve_frame_root(self) -> Path:
        """Return ``<data_root>/<frame_dir>`` from the dataset config, or
        ``<data_root>`` itself when it already is the frame directory.

        The second case is the CSL-Daily setting the sltbaselines loader uses
        (BEYONDBLEU_SLT_CSLDAILY points at frames_512x512), so one value serves
        both model families. Each sample's frames live in ``<root>/<sample_id>/``
        (.png for PHOENIX-2014T, whose sample ids carry the split prefix, e.g.
        ``test/<video>``; .jpg for CSL-Daily). See _enumerate_frame_paths.
        """
        data_root = self._dataset_cfg.get("data_root")
        frame_dir = self._dataset_cfg.get("frame_dir", "")
        if not data_root:
            raise ValueError(
                "dataset_cfg.data_root unset; singlestream needs raw frames. "
                "Set BEYONDBLEU_SLT_PHOENIX (or BEYONDBLEU_SLT_CSLDAILY) in site.env."
            )
        nested = Path(data_root) / frame_dir
        return nested if frame_dir and nested.is_dir() else Path(data_root)

    def _build_batch_videos(
        self,
        sample_ids: List[str],
        frame_paths_lookup: Optional[Dict[str, List[str]]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load + pad-to-max raw video frames for ``sample_ids``.

        Returns ``(sgn_videos, sgn_lengths)`` where:
          - sgn_videos: (B, 3, T_max, H, W) float in [0,1], permuted to NCTHW
            because S3D_backbone.forward expects channels-first 3D.

            NOTE: SLRT's recognition.augment_preprocess_inputs expects
            (B, T, C, H, W) and permutes to NCTHW itself at line 329, so we
            must hand it (B, T_max, 3, H, W) UN-permuted.
          - sgn_lengths: (B,) LongTensor of true frame counts (pre-pad).
        """
        # Load frames per sample.
        per_sample_videos: List[torch.Tensor] = []
        lengths: List[int] = []
        max_frames = int(self._dataset_cfg.get("max_frames", 300))
        target_size = int(self._slrt_cfg["data"]["transform_cfg"].get("img_size", 224))

        for sid in sample_ids:
            if frame_paths_lookup is not None and sid in frame_paths_lookup:
                frame_paths = frame_paths_lookup[sid]
            else:
                frame_paths = self._enumerate_frame_paths(sid)
            # Cap at max_frames for very long clips (Phoenix dev typically <300).
            if len(frame_paths) > max_frames:
                # uniform stride sampling, matching the SLRT extraction convention.
                stride = len(frame_paths) / max_frames
                idx = [int(i * stride) for i in range(max_frames)]
                frame_paths = [frame_paths[i] for i in idx]
            vid = _load_frames(frame_paths, target_size=target_size)  # (T, 3, H, W)
            per_sample_videos.append(vid)
            lengths.append(vid.size(0))

        # Pad-to-max along time axis (replicate last frame).
        T_max = max(lengths)
        padded = []
        for vid in per_sample_videos:
            T = vid.size(0)
            if T < T_max:
                pad = vid[-1:].expand(T_max - T, -1, -1, -1)
                vid = torch.cat([vid, pad], dim=0)
            padded.append(vid)
        sgn_videos = torch.stack(padded, dim=0)  # (B, T_max, 3, H, W)
        sgn_lengths = torch.tensor(lengths, dtype=torch.long)
        return sgn_videos, sgn_lengths

    def _enumerate_frame_paths(self, sample_id: str) -> List[str]:
        """Walk the frame directory for ``sample_id`` and return sorted frame paths."""
        root = self._resolve_frame_root()
        if self._is_csldaily:
            sample_dir = root / sample_id
            exts = (".jpg", ".jpeg", ".png")
        else:
            # Phoenix: sample_ids are like "dev/01April_2010_Thursday_heute-6697".
            sample_dir = root / sample_id
            exts = (".png",)
        if not sample_dir.exists():
            raise FileNotFoundError(f"Sample frame dir not found: {sample_dir}")
        frames = sorted([str(p) for p in sample_dir.iterdir() if p.suffix.lower() in exts])
        if not frames:
            raise FileNotFoundError(f"No frames in {sample_dir}")
        return frames

    # ---------------------------------------------------- recognition forward

    def _recognition_forward_inference(
        self, sgn_videos: torch.Tensor, sgn_lengths: torch.Tensor
    ) -> Dict:
        """Inference-only recognition pass: augment_preprocess + S3D + head.

        Avoids ``RecognitionNetwork.forward`` because that path computes a
        CTC recognition_loss against (gloss_labels, gls_lengths). At
        inference we don't have gloss targets, and supplying zero-length
        placeholders hangs the CTC kernel. The S2T translation pipeline
        only needs the head's outputs + input_lengths, so we run those
        stages directly. Matches the fuse_method='empty' / single-rgb
        branch of recognition.py (lines 354-377).

        Also applies the ``gloss_feature_ensemble`` rewrite at line 631-632:
        when the SLRT cfg names a different key (e.g. 'gloss_probabilities'
        for CSL-Daily embedding-VLMapper), the head's 'gloss_feature' is
        overwritten with that field so downstream VLMapper receives the
        right shape (V-dim for embedding, hidden_size for projection).
        """
        rec = self.model.recognition_network
        sgn_v, _ = rec.augment_preprocess_inputs(
            is_train=False, sgn_videos=sgn_videos, sgn_heatmaps=None
        )
        # S3D backbone returns {sgn, sgn_mask, valid_len_out, fea_lst, ...}
        s3d_out = rec.visual_backbone(sgn_videos=sgn_v, sgn_lengths=sgn_lengths)
        head_out = rec.visual_head(
            x=s3d_out["sgn"],
            mask=s3d_out["sgn_mask"][-1],
            valid_len_in=s3d_out["valid_len_out"][-1],
        )
        # Apply the gloss_feature_ensemble override (recognition.py:631-632).
        # CSL-Daily sets this to 'gloss_probabilities' so VLMapper(type=embedding)
        # gets a V-dim probability vector instead of the 512-dim feature.
        ensemble_key = rec.cfg.get("gloss_feature_ensemble", "gloss_feature")
        if ensemble_key in head_out and ensemble_key != "gloss_feature":
            head_out["gloss_feature"] = head_out[ensemble_key]
        # Match the fields downstream consumers (vl_mapper, generate) need.
        return {
            **head_out,
            "head_rgb_input": s3d_out["sgn"],
            "valid_len_out_lst": s3d_out["valid_len_out"],
            "input_lengths": head_out["valid_len_out"],
        }

    # ------------------------------------------------------------- inference

    @staticmethod
    def _unpack_batch(batch):
        """Normalize a batch into (src_input, tgt_input)."""
        if isinstance(batch, (tuple, list)):
            return batch[0], (batch[1] if len(batch) > 1 else None)
        if isinstance(batch, dict) and "src_input" in batch:
            return batch["src_input"], batch.get("tgt_input")
        return batch, None

    @torch.no_grad()
    def run_inference(self, batch: Dict, split: str = "test") -> Dict:
        """Run raw-video to text generation on a batch.

        ``batch`` is the ``(src_input, tgt_input)`` tuple or the
        name-only ``({}, {"name": [...]})`` shape.
        """
        src_input, tgt_input = self._unpack_batch(batch)
        # Accept transformers.BatchEncoding (UserDict subclass, not dict) and
        # any other Mapping, so tgt_input["input_ids"] is not silently dropped.
        if not isinstance(src_input, Mapping):
            src_input = {}
        if not isinstance(tgt_input, Mapping):
            tgt_input = {}

        names: Optional[List[str]] = (
            tgt_input.get("name")
            or tgt_input.get("sample_ids")
            or src_input.get("name")
            or src_input.get("name_batch")
            or src_input.get("sample_ids")
        )
        if not names:
            raise KeyError(
                "Batch must include sample names under 'name'/'sample_ids'."
            )

        # Build raw-video tensors. Names for Phoenix already include the
        # 'dev/' prefix that resolves under data_root/frame_dir/.
        sgn_videos, sgn_lengths = self._build_batch_videos(names)
        sgn_videos = sgn_videos.to(self.device)
        sgn_lengths = sgn_lengths.to(self.device)

        # Run S3D + visual_head directly (skip recognition_network.forward
        # because its CTC loss term hangs on the placeholder zero-length
        # gloss labels we'd have to supply at inference). Mirrors what the
        # upstream extract_feature.py does in S2G mode at the head level.
        recognition_outputs = self._recognition_forward_inference(
            sgn_videos, sgn_lengths
        )
        mapped_feature = self.model.vl_mapper(visual_outputs=recognition_outputs)

        # Translate: prepare_feature_inputs turns (feature, lengths) into the
        # (inputs_embeds, attention_mask) pair that translation.generate
        # accepts. This matches what model.forward + generate_txt do at S2T
        # task: recognition_outputs, vl_mapper, prepare_feature_inputs,
        # mbart.generate.
        transformer_inputs = self.model.translation_network.prepare_feature_inputs(
            input_feature=mapped_feature,
            input_lengths=recognition_outputs["input_lengths"],
        )
        generate_cfg = (
            self._slrt_cfg.get("testing", {}).get("cfg", {}).get("translation", {})
        )
        num_beams = int(generate_cfg.get("num_beams", 5))
        length_penalty = float(generate_cfg.get("length_penalty", 1.0))
        max_length = int(generate_cfg.get("max_length", 100))

        gen_out = self.model.translation_network.generate(
            inputs_embeds=transformer_inputs["inputs_embeds"],
            attention_mask=transformer_inputs["attention_mask"],
            num_beams=num_beams,
            length_penalty=length_penalty,
            max_length=max_length,
        )
        translations = gen_out["decoded_sequences"]

        # Round-trip references through the tokenizer, as upstream scores them.
        # tgt_input may be a transformers.BatchEncoding from the sltbaselines
        # collate (emits "input_ids") or a dict that supplies "labels"; for the
        # name-only batch shape neither key is present.
        # Decode through the *inner* HF tokenizer (full mBART vocab): SLRT
        # TextTokenizer.batch_decode applies prune_reverse(), which is meant
        # for the pruned-vocab generate output and scrambles full-vocab refs.
        tokenized_references: List[str] = []
        if tgt_input is not None and self.tokenizer is not None:
            tgt_ids = None
            try:
                tgt_ids = tgt_input["input_ids"]
            except (KeyError, TypeError):
                try:
                    tgt_ids = tgt_input["labels"]
                except (KeyError, TypeError):
                    pass
            if tgt_ids is not None:
                inner = getattr(self.tokenizer, "tokenizer", self.tokenizer)
                tokenized_references = inner.batch_decode(
                    tgt_ids, skip_special_tokens=True
                )

        return {
            "translations": translations,
            "sample_ids": list(names),
            "tokenized_references": tokenized_references,
        }
