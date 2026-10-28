"""CSL-Daily dataset loader.

Wraps the sltbaselines S2T_Dataset to provide a uniform SLTDataset
interface for the Chinese Sign Language dataset CSL-Daily.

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


@register_dataset("csldaily")
class CSLDailyDataset(SLTDataset):
    """CSL-Daily dataset wrapping sltbaselines S2T_Dataset.

    Loads Chinese Sign Language video frames and their reference
    translations from the CSL-Daily corpus.
    """

    SPLIT_MAP = {
        "train": "train",
        "dev": "dev",
        "test": "test",
    }

    def __init__(self, config: dict, split: str = "test"):
        dataset_cfg = config["dataset"]
        model_cfg = config.get("model", {})

        self.split = split
        self.config = config
        self.data_root = Path(dataset_cfg["data_root"])

        slt_label_dir = _SLT_LABELS / "CSL-daily"
        # Unknown split names map to labels.<split>.
        self.label_path = slt_label_dir / f"labels.{self.SPLIT_MAP.get(split, split)}"

        self._raw_data = self._load_label_file(str(self.label_path))
        self._sample_keys = list(self._raw_data.keys())

        self._img_path = str(self.data_root)

        self._init_slt_dataset(config)

    def _load_label_file(self, path: str) -> dict:
        with gzip.open(path, "rb") as f:
            return pickle.load(f)

    def _init_slt_dataset(self, config: dict) -> None:
        # Evict any other `utils` / `dataloader` so S2T_Dataset imports the vendored ones.
        slt_root = str(_SLTBASELINES_ROOT)
        if slt_root in sys.path:
            sys.path.remove(slt_root)
        sys.path.insert(0, slt_root)
        for mod in ("utils", "dataloader.datasets", "dataloader"):
            sys.modules.pop(mod, None)

        from dataloader.datasets import S2T_Dataset
        from transformers import MBartTokenizer

        model_cfg = config.get("model", {})
        dataset_cfg = config["dataset"]

        lang_code = dataset_cfg.get("lang_code", "zh_CN")
        mbart_path = model_cfg.get("mbart_path", "")
        if mbart_path and Path(mbart_path).exists():
            self.tokenizer = MBartTokenizer.from_pretrained(
                mbart_path, src_lang=lang_code, tgt_lang=lang_code
            )
        else:
            self.tokenizer = None

        slt_config = {
            "data": {
                "img_path": self._img_path,
                "max_length": dataset_cfg.get("max_frames", 300),
                "dataset_name": "csl-daily",
            },
            "model": model_cfg,
        }
        slt_args = argparse.Namespace(
            input_size=dataset_cfg.get("input_size", [224, 224])[0]
            if isinstance(dataset_cfg.get("input_size", 224), list)
            else dataset_cfg.get("input_size", 224),
            resize=dataset_cfg.get("frame_size", [256, 256])[0]
            if isinstance(dataset_cfg.get("frame_size", 256), list)
            else dataset_cfg.get("frame_size", 256),
        )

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
        return len(self._raw_data)

    def __getitem__(self, idx: int) -> Dict:
        key = self._sample_keys[idx]
        sample = self._raw_data[key]
        return {
            "text": sample["text"],
            "sample_id": sample["name"],
            "gloss": sample.get("gloss", ""),
            "num_frames": sample.get("length", 0),
        }

    def get_dataloader(
        self,
        batch_size: int = 1,
        num_workers: int = 4,
        shuffle: bool = False,
        worker_init_fn=None,
    ) -> DataLoader:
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
        return [self._raw_data[key]["text"] for key in self._sample_keys]

    def get_sample_names(self) -> List[str]:
        return [self._raw_data[key]["name"] for key in self._sample_keys]
