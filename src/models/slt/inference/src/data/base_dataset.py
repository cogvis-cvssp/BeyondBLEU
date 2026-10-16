"""Abstract base class for sign language translation datasets.

Defines a uniform interface for all SLT datasets used here,
regardless of the underlying data source or format.
"""

from abc import ABC, abstractmethod
from typing import Dict, List

from torch.utils.data import DataLoader


class SLTDataset(ABC):
    """Abstract base for sign language translation datasets.

    Concrete implementations wrap specific dataset formats (e.g., sltbaselines
    S2T_Dataset for PHOENIX-2014T) and present a uniform interface for the
    inference pipeline.
    """

    @abstractmethod
    def __init__(self, config: dict, split: str = "test"):
        """Initialize the dataset.

        Args:
            config: Full config dict with "model", "dataset",
                    "experiment" keys.
            split: Data split to load ("train", "dev", or "test").
        """
        ...

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        ...

    @abstractmethod
    def __getitem__(self, idx: int) -> Dict:
        """Return a single sample.

        Args:
            idx: Sample index.

        Returns:
            Dict with at minimum:
                "video": torch.Tensor of video frames
                "text": str reference translation
                "sample_id": str unique sample identifier
        """
        ...

    @abstractmethod
    def get_dataloader(
        self,
        batch_size: int = 1,
        num_workers: int = 4,
        shuffle: bool = False,
    ) -> DataLoader:
        """Create a DataLoader for this dataset.

        Args:
            batch_size: Batch size.
            num_workers: Number of data loading workers.
            shuffle: Whether to shuffle the data.

        Returns:
            A PyTorch DataLoader yielding batched samples.
        """
        ...

    @abstractmethod
    def get_references(self) -> List[str]:
        """Return all reference translations for this split.

        Used for corpus-level metrics (e.g., BLEU).

        Returns:
            List of reference translation strings, one per sample.
        """
        ...
