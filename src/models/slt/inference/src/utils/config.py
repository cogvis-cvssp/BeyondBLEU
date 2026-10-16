"""YAML config loading for the SLT inference code.

Composes a model config and a dataset config (``configs/models/<model>.yaml`` and
``configs/datasets/<dataset>.yaml``).

Path conventions:
- Relative paths in the YAML configs resolve against the inference root
  (``src/models/slt/inference``), except model weights, which resolve against
  CHECKPOINTS_ROOT.
- Per-machine overrides are expressed as ``${VAR_NAME:default_value}``.
  The loader substitutes ``os.environ[VAR_NAME]`` if set, else ``default_value``.
- After substitution, any relative path under a known path-like key (see
  ``_REPO_PATH_KEYS`` / ``_CKPT_PATH_KEYS``) is resolved.
"""

import os
import re
import yaml
from pathlib import Path
from typing import Optional


_ENV_PATTERN = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)(?::([^}]*))?\}")

# Keys whose string values are standalone filesystem paths, split by the root
# they resolve against:
#   - inference-rooted: dataset roots and the SLRT configs
#   - checkpoint-rooted: model weights (CHECKPOINTS_ROOT, see src/utils/paths.py)
# frame_dir is a sub-path under data_root, joined by the dataset classes.
_REPO_PATH_KEYS = frozenset({
    "data_root",
    "slrt_config",
    "slrt_config_csldaily",
})
_CKPT_PATH_KEYS = frozenset({
    "checkpoint_path",
    "checkpoint_path_csldaily",
    "mbart_path",
    "mbart_path_csldaily",
    "visual_encoder_path",
    "s3d_pretrained",
    "s3d_pretrained_csldaily",
    "s2g_ckpt_path",
    "s2g_ckpt_path_csldaily",
})


def repo_root() -> Path:
    """Return the inference root (``src/models/slt/inference``).

    Resolved as the parent of the ``src/`` directory containing this file.
    """
    return Path(__file__).resolve().parents[2]


def _substitute_env(value):
    """Recursively replace ``${VAR:default}`` patterns inside strings.

    Recognises ``CHECKPOINTS_ROOT``, ``PHOENIX_ROOT`` and ``CSLDAILY_ROOT`` as
    configurable root vars: when unset, they fall back
    to the ``paths`` module's resolved defaults rather than the literal
    YAML default. This keeps configs portable: ``${CHECKPOINTS_ROOT}/foo``
    works whether the user set the env var or not.
    """
    from src.utils import paths as _paths  # local import to avoid cycles

    _ROOT_FALLBACKS = {
        "CHECKPOINTS_ROOT": lambda: str(_paths.checkpoints_root()),
        "PHOENIX_ROOT": lambda: str(_paths.phoenix_root()),
        "CSLDAILY_ROOT": lambda: str(_paths.csldaily_root()),
    }

    if isinstance(value, str):
        def repl(match: re.Match) -> str:
            var, default = match.group(1), match.group(2)
            if var in os.environ:
                return os.environ[var]
            if var in _ROOT_FALLBACKS:
                return _ROOT_FALLBACKS[var]()
            return default if default is not None else ""
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _substitute_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_env(v) for v in value]
    return value


def _resolve_paths(value, repo: Path, ckpt: Path, key: Optional[str] = None):
    """Walk a parsed-YAML structure resolving relative paths under known keys.

    ``repo`` is the inference root (data paths, configs). ``ckpt`` is the
    checkpoints root (CHECKPOINTS_ROOT env var, see src/utils/paths.py).
    Values whose string starts with ``checkpoints/`` are rebased onto
    ``ckpt`` regardless of which key holds them.
    """
    if isinstance(value, dict):
        return {k: _resolve_paths(v, repo, ckpt, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_paths(v, repo, ckpt, key) for v in value]
    if isinstance(value, str) and value:
        p = Path(value)
        if p.is_absolute():
            return value
        if p.parts and p.parts[0] == "checkpoints":
            return str((ckpt / Path(*p.parts[1:])).resolve())
        if key in _CKPT_PATH_KEYS:
            return str((ckpt / p).resolve())
        if key in _REPO_PATH_KEYS:
            return str((repo / p).resolve())
    return value


def load_config(
    model_name: str,
    dataset_name: str,
    config_dir: str = "configs",
) -> dict:
    """Compose the model and dataset configs.

    Args:
        model_name: Name of the model config file (without .yaml extension).
        dataset_name: Name of the dataset config file (without .yaml extension).
        config_dir: Base directory containing models/ and datasets/ subdirs.
            Resolved relative to the inference root if not absolute.

    Returns:
        Dict with keys "model" and "dataset", each containing the parsed YAML
        contents with ``${VAR:default}`` substitutions and relative path
        resolution applied.

    Raises:
        FileNotFoundError: If either config file is missing.
    """
    from src.utils import paths as _paths  # local import: paths.py imports nothing heavy
    root = repo_root()
    ckpt_root = _paths.checkpoints_root()
    base = Path(config_dir)
    if not base.is_absolute():
        base = root / base
    config = {}

    axes = {
        "model": base / "models" / f"{model_name}.yaml",
        "dataset": base / "datasets" / f"{dataset_name}.yaml",
    }

    for axis_name, path in axes.items():
        if not path.exists():
            raise FileNotFoundError(f"Config not found: {path}")
        raw = yaml.safe_load(path.read_text())
        raw = _substitute_env(raw)
        raw = _resolve_paths(raw, root, ckpt_root)
        config[axis_name] = raw

    return config
