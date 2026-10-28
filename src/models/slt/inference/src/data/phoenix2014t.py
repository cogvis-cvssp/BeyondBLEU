"""PHOENIX-2014T dataset loader.

Wraps the sltbaselines S2T_Dataset to provide a uniform SLTDataset
interface. Handles label file loading, image path resolution, and
the sltbaselines-specific collation function.

Uses sys.path insertion to import sltbaselines modules directly.
"""

import argparse
import os
import gzip
import pickle
import sys
from pathlib import Path
from typing import Dict, List

from torch.utils.data import DataLoader

from src.data.base_dataset import SLTDataset
from src.data.registry import register_dataset

# sltbaselines' dataloader (vendored, src/models/slt/vendor/sltbaselines/). The label
# files are the benchmarks' annotations and come from BEYONDBLEU_SLT_LABELS.
_SLTBASELINES_ROOT = Path(__file__).resolve().parents[3] / "vendor" / "sltbaselines"
_SLT_LABELS = Path(os.environ.get("BEYONDBLEU_SLT_LABELS")
                   or Path(os.environ.get("BEYONDBLEU_EXTERNAL")
                           or Path(__file__).resolve().parents[6] / "external") / "slt_labels")
if str(_SLTBASELINES_ROOT) not in sys.path:
    sys.path.insert(0, str(_SLTBASELINES_ROOT))


@register_dataset("phoenix2014t")
class Phoenix2014TDataset(SLTDataset):
    """PHOENIX-2014T dataset wrapping sltbaselines S2T_Dataset.

    Loads German Sign Language video frames and their reference
    translations from the PHOENIX-2014T corpus.
    """

    # Split name mapping from our split names to sltbaselines label file names
    SPLIT_MAP = {
        "train": "train",
        "dev": "dev",
        "test": "test",
    }

    def __init__(self, config: dict, split: str = "test"):
        """Initialize the PHOENIX-2014T dataset.

        Args:
            config: Full config dict with "model", "dataset",
                    "experiment" keys.
            split: Data split to load ("train", "dev", or "test").
        """
        dataset_cfg = config["dataset"]
        model_cfg = config.get("model", {})

        self.split = split
        self.config = config
        self.data_root = Path(dataset_cfg["data_root"])
        self.frame_dir = dataset_cfg.get("frame_dir", "features/fullFrame-210x260px")

        # Resolve label file path
        slt_label_dir = _SLT_LABELS / "Phoenix-2014T"
        # Unknown split names map to labels.<split>.
        self.label_path = slt_label_dir / f"labels.{self.SPLIT_MAP.get(split, split)}"

        # Load raw data from the sltbaselines gzip+pickle format
        self._raw_data = self._load_label_file(str(self.label_path))
        self._sample_keys = list(self._raw_data.keys())

        # Image path prefix (where frames are stored)
        self._img_path = str(self.data_root / self.frame_dir) + "/"

        # Initialize the sltbaselines S2T_Dataset for collation
        self._init_slt_dataset(config)

    def _load_label_file(self, path: str) -> dict:
        """Load a gzip+pickle label file (sltbaselines format).

        Args:
            path: Path to the label file.

        Returns:
            Dict mapping sample keys to sample dicts.
        """
        with gzip.open(path, "rb") as f:
            return pickle.load(f)

    def _init_slt_dataset(self, config: dict) -> None:
        """Initialize the sltbaselines S2T_Dataset for collation.

        Creates a minimal sltbaselines-compatible config and args
        to instantiate S2T_Dataset. This is used primarily for its
        collate_fn which handles frame padding and tokenization.

        Args:
            config: Full config dict.
        """
        from dataloader.datasets import S2T_Dataset
        from transformers import MBartTokenizer

        model_cfg = config.get("model", {})
        dataset_cfg = config["dataset"]

        # Try to initialize tokenizer from model config. Honor the dataset
        # config's lang_code so a re-used PHOENIX loader on another language
        # tokenizes with the right BOS/EOS (csldaily.py also does this).
        lang_code = dataset_cfg.get("lang_code", "de_DE")
        mbart_path = model_cfg.get("mbart_path", "")
        if mbart_path and Path(mbart_path).exists():
            self.tokenizer = MBartTokenizer.from_pretrained(
                mbart_path, src_lang=lang_code, tgt_lang=lang_code
            )
        else:
            self.tokenizer = None

        # Build sltbaselines config format
        slt_config = {
            "data": {
                "img_path": self._img_path,
                "max_length": dataset_cfg.get("max_frames", 300),
                "dataset_name": "phoenix",
            },
            "model": model_cfg,
        }

        # Build sltbaselines args
        slt_args = argparse.Namespace(
            input_size=dataset_cfg.get("input_size", [224, 224])[0]
            if isinstance(dataset_cfg.get("input_size", 224), list)
            else dataset_cfg.get("input_size", 224),
            resize=dataset_cfg.get("frame_size", [256, 256])[0]
            if isinstance(dataset_cfg.get("frame_size", 256), list)
            else dataset_cfg.get("frame_size", 256),
        )

        # Only create S2T_Dataset if tokenizer is available
        if self.tokenizer is not None:
            self._slt_dataset = S2T_Dataset(
                path=str(self.label_path),
                tokenizer=self.tokenizer,
                config=slt_config,
                args=slt_args,
                phase=self.split,
                training_refurbish=False,
            )
        else:
            self._slt_dataset = None

    def __len__(self) -> int:
        """Return the number of samples in this split."""
        return len(self._raw_data)

    def __getitem__(self, idx: int) -> Dict:
        """Return a single sample.

        Args:
            idx: Sample index.

        Returns:
            Dict with:
                "video": frame file paths (for lazy loading) or tensor
                "text": str reference translation
                "sample_id": str sample name
                "gloss": str gloss sequence
        """
        key = self._sample_keys[idx]
        sample = self._raw_data[key]

        return {
            "text": sample["text"],
            "sample_id": sample["name"],
            "gloss": sample.get("gloss", ""),
            "num_frames": sample.get("length", len(sample.get("imgs_path", []))),
            "frame_paths": [self._img_path + p for p in sample.get("imgs_path", [])],
        }

    def get_dataloader(
        self,
        batch_size: int = 1,
        num_workers: int = 4,
        shuffle: bool = False,
        worker_init_fn=None,
    ) -> DataLoader:
        """Create a DataLoader using sltbaselines collation.

        The sltbaselines collate_fn handles frame loading, padding,
        temporal alignment, and tokenization.

        Args:
            batch_size: Batch size.
            num_workers: Number of data loading workers.
            shuffle: Whether to shuffle the data.

        Returns:
            DataLoader yielding (src_input, tgt_input) tuples
            in the sltbaselines format.
        """
        if self._slt_dataset is None:
            raise RuntimeError(
                "Cannot create dataloader: sltbaselines S2T_Dataset not initialized. "
                "Ensure model config has a valid mbart_path with tokenizer files."
            )

        return DataLoader(
            self._slt_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            collate_fn=self._slt_dataset.collate_fn,
            pin_memory=True,
            worker_init_fn=worker_init_fn,
        )

    def get_references(self) -> List[str]:
        """Return all reference translations for this split.

        Returns:
            List of reference translation strings, one per sample.
        """
        return [
            self._raw_data[key]["text"]
            for key in self._sample_keys
        ]

    def get_sample_names(self) -> List[str]:
        """Return all sample names/IDs for this split.

        Returns:
            List of sample name strings.
        """
        return [
            self._raw_data[key]["name"]
            for key in self._sample_keys
        ]
