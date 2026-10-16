"""Dataset registry for SLT data loaders."""

from typing import Dict


DATASET_REGISTRY: Dict[str, type] = {}


def register_dataset(name: str):
    """Decorator to register a dataset class in the global registry.

    Usage:
        @register_dataset("phoenix2014t")
        class Phoenix2014TDataset(SLTDataset):
            ...

    Args:
        name: Registry key for lookup.

    Returns:
        Decorator that registers the class and returns it unchanged.
    """
    def decorator(cls):
        DATASET_REGISTRY[name] = cls
        return cls
    return decorator


def get_dataset(name: str, **kwargs):
    """Look up and instantiate a dataset by name.

    Args:
        name: Dataset name (must be registered via @register_dataset).
        **kwargs: Passed to the dataset constructor.

    Returns:
        Instantiated dataset.

    Raises:
        ValueError: If name not found, lists available datasets.
    """
    if name not in DATASET_REGISTRY:
        available = ", ".join(sorted(DATASET_REGISTRY.keys())) or "(none)"
        raise ValueError(
            f"Dataset '{name}' not found in registry. Available: {available}"
        )
    return DATASET_REGISTRY[name](**kwargs)
