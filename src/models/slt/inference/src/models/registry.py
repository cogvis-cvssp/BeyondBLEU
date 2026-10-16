"""Model registry for SLT model wrappers."""

from typing import Dict


MODEL_REGISTRY: Dict[str, type] = {}


def register_model(name: str):
    """Decorator to register a model wrapper class in the global registry.

    Usage:
        @register_model("gfslt_vlp")
        class GFSLTVLPWrapper(ModelWrapper):
            ...

    Args:
        name: Registry key for lookup.

    Returns:
        Decorator that registers the class and returns it unchanged.
    """
    def decorator(cls):
        MODEL_REGISTRY[name] = cls
        return cls
    return decorator


def get_model(name: str, **kwargs):
    """Look up and instantiate a model wrapper by name.

    Args:
        name: Model name (must be registered via @register_model).
        **kwargs: Passed to the model wrapper constructor.

    Returns:
        Instantiated model wrapper.

    Raises:
        ValueError: If name not found, lists available models.
    """
    if name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys())) or "(none)"
        raise ValueError(
            f"Model '{name}' not found in registry. Available: {available}"
        )
    return MODEL_REGISTRY[name](**kwargs)
