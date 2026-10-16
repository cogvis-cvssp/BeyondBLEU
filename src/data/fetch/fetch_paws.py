#!/usr/bin/env python3
from __future__ import annotations

# -----------------------------------------------------------------------------
# fetch_paws.py: PAWS-X, as the meaning-flip experiment reads it.
#
# Google's dataset is not redistributed here. This pulls the Hugging Face parquet
# exports and lays them out as bootstrap.PAWSX_DIR expects:
#
#   <root>/paws-x/<lang>/{test,validation}.parquet    google-research-datasets/paws-x
#
# The paper uses the test splits; validation is fetched for the --split option.
#
#   python src/data/fetch/fetch_paws.py                # into bootstrap.PAWS_ROOT
#   python src/data/fetch/fetch_paws.py --dest /data/paws
# -----------------------------------------------------------------------------

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bootstrap  # noqa: E402

from huggingface_hub import hf_hub_download  # noqa: E402

PAWSX_REPO = "google-research-datasets/paws-x"
PAWSX_LANGS = ["de", "en", "es", "fr", "ja", "ko", "zh"]
SPLITS = ["test", "validation"]


def fetch(repo: str, remote: str, out: Path) -> None:
    if out.exists():
        print(f"  have {out}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(hf_hub_download(repo, remote, repo_type="dataset"), out)
    print(f"  got  {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=bootstrap.PAWS_ROOT,
                   help="PAWS root (default: BEYONDBLEU_PAWS_ROOT or external/paws)")
    a = p.parse_args()
    for split in SPLITS:
        for lang in PAWSX_LANGS:
            fetch(PAWSX_REPO, f"{lang}/{split}-00000-of-00001.parquet",
                  a.dest / "paws-x" / lang / f"{split}.parquet")


if __name__ == "__main__":
    main()
