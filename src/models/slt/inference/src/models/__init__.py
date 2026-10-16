"""Model wrapper package: import to populate the global registry.

Importing this package registers the paper's six models (``gfslt_vlp``,
``signcl``, ``cico``, ``fla_llm``, ``c2rl``, ``singlestream``) so that
``get_model("...")`` and ``MODEL_REGISTRY`` work without further imports.
"""

from __future__ import annotations

from src.models.registry import MODEL_REGISTRY, get_model as _registry_get_model, register_model


import src.models.gfslt_vlp_wrapper  # noqa: F401  registers "gfslt_vlp"
import src.models.singlestream_wrapper  # noqa: F401  registers "singlestream"

# The other sltbaselines models share the GFSLT-VLP architecture and wrapper.
# They differ only by checkpoint and decoder_type, which the config supplies.
for _alias in ("signcl", "cico", "fla_llm", "c2rl"):
    if _alias not in MODEL_REGISTRY:
        MODEL_REGISTRY[_alias] = MODEL_REGISTRY["gfslt_vlp"]


def get_model(name: str, **kwargs):
    """Resolve a model name and instantiate its wrapper."""
    return _registry_get_model(name, **kwargs)


__all__ = ["MODEL_REGISTRY", "get_model", "register_model"]
