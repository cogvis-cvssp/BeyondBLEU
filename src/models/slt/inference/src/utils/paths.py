"""Configurable filesystem roots for the SLT inference code.

Single source of truth for where the three non-code assets live:

    CHECKPOINTS_ROOT  model weights
    PHOENIX_ROOT      PHOENIX-2014T frames (separate RWTH download)
    CSLDAILY_ROOT     CSL-Daily frames

Each root resolves to the environment variable if set, else a default location
under the inference root. src/bootstrap.py sets all three from site.env.

YAML configs use ``${VAR:default}`` substitution (see ``src/utils/config.py``).
"""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Absolute path to the inference root (``src/models/slt/inference``).

    Resolved as the parent of the ``src/`` directory containing this file.
    """
    return Path(__file__).resolve().parents[2]


def _resolve(env_vars: tuple[str, ...], default_subdir: str) -> Path:
    for var in env_vars:
        value = os.environ.get(var)
        if value:
            return Path(value).expanduser().resolve()
    return (repo_root() / default_subdir).resolve()


def checkpoints_root() -> Path:
    """Root of model checkpoints. Defaults to ``<inference root>/checkpoints``."""
    return _resolve(("CHECKPOINTS_ROOT",), "checkpoints")


def phoenix_root() -> Path:
    """Root of PHOENIX-2014T data (frames + annotations). Defaults to
    ``<inference root>/data/phoenix-2014t``."""
    return _resolve(("PHOENIX_ROOT",), "data/phoenix-2014t")


def csldaily_root() -> Path:
    """Root of CSL-Daily data. Defaults to ``<inference root>/data/csldaily``."""
    return _resolve(("CSLDAILY_ROOT",), "data/csldaily")

