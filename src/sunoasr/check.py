"""Environment check: `python -m sunoasr.check` or `make check`.

Prints the GPU, the Hugging Face cache location and free space, whether an HF
token is configured, and whether soundfile can decode MP3 (Fareez audio).
"""

from __future__ import annotations

import os
from pathlib import Path

from .env import SUBDIRS, pace_cache


def check() -> None:
    import shutil

    print("== Hugging Face cache")
    for var in ("HF_HOME", *SUBDIRS):
        print(f"  {var:18s} {os.environ.get(var, '(HF default)')}")
    home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    if home.exists():
        free = shutil.disk_usage(home).free / 1e9
        print(f"  free space there   {free:.1f} GB")
    if pace_cache().parent.is_dir() and "scratch" not in str(home):
        print("  WARNING: cache is not on scratch; home has a small quota.")
    print(f"  HF token           {'set' if _has_token() else 'not set (optional)'}")

    print("== GPU")
    try:
        import torch
        print(f"  torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
        for i in range(torch.cuda.device_count()):
            print(f"  device {i}: {torch.cuda.get_device_name(i)}")
    except ImportError:
        print("  torch not installed")

    print("== Audio decoding (Fareez is MP3)")
    try:
        import soundfile as sf
        mp3 = "MP3" in sf.available_formats()
        print(f"  soundfile {sf.__version__}, libsndfile {sf.__libsndfile_version__}, "
              f"MP3: {'yes' if mp3 else 'NO -- will fall back to librosa (slow)'}")
    except ImportError:
        print("  soundfile not installed")


def _has_token() -> bool:
    if os.environ.get("HF_TOKEN"):
        return True
    home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    return (home / "token").is_file()


if __name__ == "__main__":
    check()
