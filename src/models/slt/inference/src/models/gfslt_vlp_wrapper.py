"""GFSLT-VLP model wrapper (also serves SignCL, CiCo, FLA-LLM and C2RL).

Adapts sltbaselines' gloss_free_model to the ModelWrapper interface. The model code
is the vendored inference subset in src/models/slt/vendor/sltbaselines/.
"""

import argparse
import importlib.util
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn

# Loaded by path under its own name: a bare `models` would collide with src/models.
_SLTB_MODELS = Path(__file__).resolve().parents[3] / "vendor" / "sltbaselines" / "models.py"
_spec = importlib.util.spec_from_file_location("sltbaselines_models", _SLTB_MODELS)
sltbaselines_models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sltbaselines_models)

from src.models.base_wrapper import ModelWrapper
from src.models.registry import register_model


@register_model("gfslt_vlp")
class GFSLTVLPWrapper(ModelWrapper):
    """Wrapper for the GFSLT-VLP gloss-free sign language translation model.

    Loads the sltbaselines gloss_free_model, handles checkpoint loading,
    tokenizer initialization, and provides the standard ModelWrapper
    inference API.
    """

    def __init__(self, config: dict, device: str = "cuda"):
        """Initialize GFSLT-VLP wrapper from a config dict.

        Args:
            config: Full config dict with "model", "dataset", "experiment" keys.
            device: Device string ("cuda" or "cpu").
        """
        model_cfg = config["model"]
        dataset_cfg = config.get("dataset", {})

        # Per-dataset language plumbing (sltbaselines train_slt.py:236-241).
        # Default to de_DE/phoenix when no dataset config is provided so unit
        # tests with bare model configs still construct.
        self._lang_code = dataset_cfg.get("lang_code", "de_DE")
        slt_dataset_name = dataset_cfg.get("slt_dataset_name", "phoenix")

        # Per-dataset mBART / visual-encoder dispatch. CSL-Daily uses the
        # Chinese-trimmed mBART under *_csldaily keys; promote them so the
        # downstream sltbaselines code path doesn't need to know about the
        # dataset axis. `checkpoint_path` is intentionally NOT promoted here:
        # the caller (ablation_predictions.py) passes the per-dataset checkpoint
        # via model_cfg.checkpoint_path, and promoting checkpoint_path_csldaily
        # would clobber that override.
        is_csldaily = "csl" in str(dataset_cfg.get("name", "")).lower()
        if is_csldaily:
            for base_key in ("mbart_path", "visual_encoder_path", "config_file"):
                csl_key = f"{base_key}_csldaily"
                if model_cfg.get(csl_key):
                    model_cfg = {**model_cfg, base_key: model_cfg[csl_key]}

        # Auto-detect sign_proj_normalization from the checkpoint when possible.
        # The upstream code names the layer `sign_emb.bn_ac.0` regardless of BN
        # vs LN, but BN has running_mean/var/num_batches_tracked while LN does
        # not. Loading a BN-trained checkpoint into an LN-built model silently
        # drops the running stats and replaces them with instantaneous batch
        # norm (about 3 BLEU points of damage). Detect and fix at construction.
        checkpoint_path = model_cfg.get("checkpoint_path")
        detected_norm = self._detect_sign_proj_normalization(checkpoint_path)
        if detected_norm and detected_norm != model_cfg.get("sign_proj_normalization"):
            print(
                f"[GFSLTVLPWrapper] Detected sign_proj_normalization={detected_norm} "
                f"from checkpoint (config said "
                f"{model_cfg.get('sign_proj_normalization', 'unset')}); "
                f"using detected value."
            )
            model_cfg = {**model_cfg, "sign_proj_normalization": detected_norm}

        # Build the sltbaselines config format that gloss_free_model expects
        slt_config = self._build_slt_config(model_cfg, slt_dataset_name)

        # Build argparse Namespace that sltbaselines expects
        args = self._build_slt_args(model_cfg)

        model = sltbaselines_models.gloss_free_model(config=slt_config, args=args)

        if not checkpoint_path or not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint_path!r}")
        self._load_checkpoint(model, checkpoint_path, slt_config, model_cfg)

        # Decode with eager attention, the implementation the paper's
        # predictions were produced with.
        if hasattr(model, "mbart") and hasattr(model.mbart, "config"):
            model.mbart.config._attn_implementation = "eager"

        # Initialize tokenizer for decoding
        self._init_tokenizer(model_cfg)

        # Store configs on the wrapper
        self._model_config = model_cfg
        self._dataset_cfg = dataset_cfg

        super().__init__(model, device)

    @staticmethod
    def _detect_sign_proj_normalization(checkpoint_path) -> Optional[str]:
        """Inspect a checkpoint and return 'BN' or 'LN' (or None if unreadable).

        Looks for `sign_emb.bn_ac.0.running_mean` is present iff sign_emb's
        normalization layer is nn.BatchNorm1d. LayerNorm-trained checkpoints
        won't have that key.
        """
        if not checkpoint_path:
            return None
        path = Path(checkpoint_path)
        if not path.exists():
            return None
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            return None
        sd = ck.get("model") or ck.get("model_state_dict") or ck
        if not isinstance(sd, dict):
            return None
        has_bn = any("sign_emb.bn_ac.0.running_mean" in k for k in sd)
        return "BN" if has_bn else "LN"

    def _build_slt_config(self, model_cfg: dict, slt_dataset_name: str = "phoenix") -> dict:
        """Build the sltbaselines-format config dict.

        Args:
            model_cfg: The model config section.
            slt_dataset_name: Value for config['data']['dataset_name'] consumed by
                sltbaselines (e.g. "phoenix" or "csl-daily").

        Returns:
            Config dict in the format sltbaselines gloss_free_model expects.
        """
        # sltbaselines expects config with 'model' and 'training' keys.
        # Upstream uses three distinct paths: tokenizer + transformer = MBart_trimmed,
        # visual_encoder = mytran (a separate trimmed transformer for the visual side).
        mbart_path = model_cfg.get("mbart_path", "")
        visual_encoder_path = model_cfg.get("visual_encoder_path", mbart_path)
        slt_config = {
            "model": {
                "tokenizer": mbart_path,
                "transformer": mbart_path,
                "visual_encoder": visual_encoder_path,
                "sign_proj": model_cfg.get("sign_proj", True),
                "sign_proj_normalization": model_cfg.get("sign_proj_normalization", "LN"),
                "decoder_type": model_cfg.get("decoder_type", "LD"),
            },
            "training": {
                "scale_embedding": model_cfg.get("scale_embedding", False),
            },
            "data": {
                "dataset_name": slt_dataset_name,
            },
        }

        # Allow config_file override for MBartConfig
        if "config_file" in model_cfg:
            slt_config["model"]["config_file"] = model_cfg["config_file"]

        # Fallback config path when visual_encoder dir has no config.json (e.g. CSL-Daily mytran)
        if "visual_encoder_config_fallback" in model_cfg:
            slt_config["model"]["visual_encoder_config_fallback"] = model_cfg["visual_encoder_config_fallback"]

        return slt_config

    def _build_slt_args(self, model_cfg: dict) -> argparse.Namespace:
        """Build an argparse Namespace matching sltbaselines expectations.

        Args:
            model_cfg: The model config section.

        Returns:
            Namespace with model_type, frozenFeatureExtractor, etc.
        """
        return argparse.Namespace(
            model_type=model_cfg.get("model_type", "gfslt"),
            frozenFeatureExtractor=model_cfg.get("frozen_feature_extractor", False),
            input_size=model_cfg.get("input_size", 224),
            resize=model_cfg.get("resize", 256),
        )

    def _load_checkpoint(
        self,
        model: nn.Module,
        checkpoint_path: str,
        slt_config: dict,
        model_cfg: Optional[dict] = None,
    ) -> None:
        """Load a checkpoint into the model.

        Handles both direct state dict loading and the sltbaselines
        VLP-to-SLT key remapping format.

        Args:
            model: The gloss_free_model instance.
            checkpoint_path: Path to the .pth checkpoint.
            slt_config: The sltbaselines config dict.
            model_cfg: Optional model config (for min_load_fraction).
        """
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        if "model" in checkpoint:
            # sltbaselines checkpoint format (from training)
            state_dict = checkpoint["model"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            # Assume the checkpoint IS the state dict
            state_dict = checkpoint

        # Diagnose shape mismatches separately. load_state_dict(strict=False)
        # only reports key-level missing/unexpected; shape-mismatched tensors
        # silently keep the model's init values and end up in neither list, so
        # we have to detect them explicitly to compute an honest load fraction.
        model_state = model.state_dict()
        shape_mismatched = []
        for k in set(state_dict.keys()) & set(model_state.keys()):
            v = state_dict[k]
            if hasattr(v, "shape") and v.shape != model_state[k].shape:
                shape_mismatched.append(k)

        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[GFSLTVLPWrapper] Missing keys on load: {len(missing)}")
        if unexpected:
            print(f"[GFSLTVLPWrapper] Unexpected keys on load: {len(unexpected)}")
        if shape_mismatched:
            print(
                f"[GFSLTVLPWrapper] Shape-mismatched keys (NOT loaded): "
                f"{len(shape_mismatched)}; first few: {shape_mismatched[:3]}"
            )

        # Refuse a checkpoint that covers less than min_load_fraction of the
        # model. A key is "loaded" only if it is in both dicts AND shapes match.
        total_params = sum(t.numel() for t in model_state.values())
        loaded_param_keys = (
            set(model_state.keys()) - set(missing) - set(shape_mismatched)
        )
        loaded_params = sum(model_state[k].numel() for k in loaded_param_keys)
        load_fraction = loaded_params / total_params if total_params else 0.0

        cfg = model_cfg or getattr(self, "_model_config", None) or {}
        min_fraction = float(cfg.get("min_load_fraction", 0.95))
        print(
            f"[GFSLTVLPWrapper] Loaded {loaded_params}/{total_params} params "
            f"({load_fraction:.1%}); threshold={min_fraction:.1%}"
        )
        if load_fraction < min_fraction:
            raise RuntimeError(
                f"Checkpoint covers only {load_fraction:.1%} of model params "
                f"(< min_load_fraction={min_fraction:.1%}). Refusing to proceed; "
                f"missing={len(missing)} keys, unexpected={len(unexpected)} keys, "
                f"shape_mismatched={len(shape_mismatched)} keys. "
                f"Lower min_load_fraction in the model config to override."
            )

    def _init_tokenizer(self, model_cfg: dict) -> None:
        """Initialize the mBART tokenizer for decoding.

        Mirrors sltbaselines train_slt.py:236-279: src_lang/tgt_lang come
        from the dataset axis (de_DE for PHOENIX, zh_CN for CSL-Daily) and
        model_max_length is fixed at 300 (train_slt.py:245).

        Args:
            model_cfg: The model config section.
        """
        from transformers import MBartTokenizer

        tokenizer_path = model_cfg.get("mbart_path", "")
        if tokenizer_path and Path(tokenizer_path).exists():
            self.tokenizer = MBartTokenizer.from_pretrained(
                tokenizer_path,
                src_lang=self._lang_code,
                tgt_lang=self._lang_code,
            )
            self.tokenizer.model_max_length = 300
        else:
            self.tokenizer = None

    @staticmethod
    def _unpack_batch(batch):
        """Normalize a batch into (src_input, tgt_input).

        The sltbaselines DataLoader yields (src_input, tgt_input) tuples,
        but callers may also pass a dict with "src_input"/"tgt_input" keys
        or just the src_input dict on its own.
        """
        if isinstance(batch, (tuple, list)):
            src = batch[0]
            tgt = batch[1] if len(batch) > 1 else None
            return src, tgt
        if isinstance(batch, dict) and "src_input" in batch:
            return batch["src_input"], batch.get("tgt_input")
        return batch, None

    @torch.no_grad()
    def run_inference(self, batch: Dict) -> Dict:
        """Run autoregressive generation on a batch.

        Mirrors sltbaselines train_slt.py:624-647: generate, then collect
        the references by decoding tgt_input["input_ids"] through the same
        tokenizer (NOT the raw label text). This is what produces the BLEU
        numbers reported upstream.

        Args:
            batch: (src_input, tgt_input) tuple from sltbaselines collate_fn.

        Returns:
            Dict with:
                "translations": List[str] - decoded translation strings
                "tokenized_references": List[str] - references round-tripped
                    through tokenizer.batch_decode(tgt_input["input_ids"]).
                    Empty list if tgt_input is unavailable.
                "sample_ids": List[str] - sample identifiers
        """
        src_input, tgt_input = self._unpack_batch(batch)

        # Decoder start token id per dataset language. Upstream uses
        # tokenizer.lang_code_to_id[LANGUAGE] without a fallback (train_slt.py:626);
        # we match that: KeyError here is the right failure mode if the wrong
        # tokenizer is paired with the wrong dataset.
        if self.tokenizer is not None:
            decoder_start_token_id = self.tokenizer.lang_code_to_id[self._lang_code]
        else:
            # No tokenizer available (test path with mocked tokenizer files).
            # de_DE=250003, zh_CN=250025 in mBART-50; fall back to de_DE.
            decoder_start_token_id = 250003

        # Beam search as upstream (train_slt.py: beams=4, max_new_tokens=150).
        output_ids = self.model.generate(
            src_input,
            max_new_tokens=150,
            num_beams=4,
            decoder_start_token_id=decoder_start_token_id,
            num_return_sequences=1,
        )

        # mbart.generate() may return a GenerateBeamEncoderDecoderOutput.
        if hasattr(output_ids, "sequences"):
            output_ids = output_ids.sequences

        # Decode token IDs to strings
        if self.tokenizer is not None:
            translations = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        else:
            translations = [str(ids.tolist()) for ids in output_ids]

        # Extract refs by round-tripping tgt_input through the same tokenizer.
        # Matches upstream train_slt.py:629-647 byte-for-byte.
        # Note: tgt_input is a transformers.BatchEncoding (dict-like, not strictly dict)
        # when produced by self.tokenizer(text_target=...), so duck-type via .get/[].
        tokenized_references: List[str] = []
        if tgt_input is not None and self.tokenizer is not None:
            tgt_ids = None
            try:
                tgt_ids = tgt_input["input_ids"]
            except (KeyError, TypeError):
                pass
            if tgt_ids is not None:
                tokenized_references = self.tokenizer.batch_decode(
                    tgt_ids, skip_special_tokens=True
                )

        # Extract sample IDs (sltbaselines collate stores them in src_input["name_batch"])
        sample_ids = (
            src_input.get("name_batch")
            or src_input.get("names")
            or [str(i) for i in range(len(translations))]
        )
        if isinstance(sample_ids, str):
            sample_ids = [sample_ids]

        return {
            "translations": translations,
            "tokenized_references": tokenized_references,
            "sample_ids": sample_ids,
        }
