"""Abstract base class for SLT model wrappers.

Every model-specific wrapper inherits from this and implements run_inference.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict


class ModelWrapper(ABC):
    """Base wrapper holding an SLT model on its device in eval mode."""

    def __init__(self, model: nn.Module, device: str = "cuda"):
        """Initialize wrapper with a model moved to device in eval mode.

        Args:
            model: The underlying PyTorch model.
            device: Device string ("cuda" or "cpu").
        """
        self.model = model.to(device).eval()
        self.device = device

    @torch.no_grad()
    @abstractmethod
    def run_inference(self, batch: Dict) -> Dict:
        """Run autoregressive inference (generation) on a batch.

        Args:
            batch: Dict with at minimum video/source input tensors.

        Returns:
            Dict with at minimum:
                "translations": List[str] - decoded translation strings
                "sample_ids": List[str] - sample identifiers
        """
        ...
