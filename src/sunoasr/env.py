"""Hugging Face cache location, and an environment check.

Imported by `sunoasr/__init__.py`, so it runs before any submodule imports
transformers / huggingface_hub (which read these variables at import time).

On PACE the cache goes to ~/scratch/huggingface_cache. Home has a small hard
quota; Whisper downloads there fail with "Disk quota exceeded (os error 122)".

Precedence:
  1. HF_HOME already set in the environment  -> used as-is
  2. ~/scratch exists (PACE)                 -> ~/scratch/huggingface_cache
  3. otherwise (laptop)                      -> Hugging Face's own default

Note the `.expanduser()`: Path("~/scratch/...") does NOT expand "~", and
mkdir on it creates a directory literally named "~" in the current folder.

`python -m sunoasr.check` (or `make check`) prints the GPU, cache paths, free
space, and whether MP3 decoding works.
"""

from __future__ import annotations

import os
from pathlib import Path

def pace_cache() -> Path:
    return Path("~/scratch/huggingface_cache").expanduser()


SUBDIRS = {"HF_HUB_CACHE": "hub", "HF_DATASETS_CACHE": "datasets",
            "HF_ASSETS_CACHE": "assets"}


def configure_hf_cache() -> Path | None:
    """Set HF_HOME and its sub-caches. Never overrides values already set."""
    if os.environ.get("HF_HOME"):
        root = Path(os.environ["HF_HOME"]).expanduser()
    elif pace_cache().parent.is_dir():
        root = pace_cache()
    else:
        return None
    os.environ["HF_HOME"] = str(root)
    for var, sub in SUBDIRS.items():
        os.environ.setdefault(var, str(root / sub))
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass  # read-only or missing mount: let huggingface_hub report it
    return root
