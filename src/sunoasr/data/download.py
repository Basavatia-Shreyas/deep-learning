"""Fetch the two corpora.

Verified against the sources on 2026-11-04:

PriMock57 -- https://github.com/babylonhealth/primock57
    57 mock primary-care consultations, 8h38m of audio (17h16m counting the
    separate doctor and patient channels), wav 16-bit/16 kHz, transcripts in
    Praat TextGrid. Licence CC BY 4.0.
    AUDIO IS IN GIT LFS. A plain `git clone` without git-lfs installed gives
    you pointer files, not wav files -- a few hundred bytes each. Install
    git-lfs first, or run `git lfs pull` in the clone.

Fareez et al. -- figshare article 16550013
    DOI 10.6084/m9.figshare.16550013.v1, hosted on springernature.figshare.com
    under the title "Collection of simulated medical exams". Simulated
    patient-physician interviews, mp3 audio plus text transcripts, one file
    Data.zip of 1,034,153,474 bytes, md5 9c79f2050dbdaf13fb1c2c5d38587d60.
    Licence CC0.
    NOTE: the figshare.com article page and the doi.org link both return an
    error to scripted clients; the API endpoint works. Use the API.

Both licences permit research use. CC BY 4.0 requires attribution, so cite
PriMock57 in the paper, not only in a footnote.

Check the md5. A truncated 1 GB download produces a zip that unpacks
"successfully" minus its tail, and you discover the missing interviews three
weeks later while debugging a split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

PRIMOCK_REPO = "https://github.com/babylonhealth/primock57.git"
FARESZ_ARTICLE_ID = "16550013"
FARESZ_API = f"https://api.figshare.com/v2/articles/{FARESZ_ARTICLE_ID}"
FARESZ_FILE_URL = "https://ndownloader.figshare.com/files/30598530"
FARESZ_MD5 = "9c79f2050dbdaf13fb1c2c5d38587d60"
FARESZ_BYTES = 1_034_153_474


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def download_primock(dest: Path) -> Path:
    """Clone PriMock57 with LFS. Returns the clone directory."""
    dest.mkdir(parents=True, exist_ok=True)
    repo = dest / "primock57"

    if not _have("git"):
        raise RuntimeError("git not found")
    if not _have("git-lfs"):
        print("WARNING: git-lfs not on PATH. The clone will contain LFS pointer\n"
              "files instead of audio. On PACE: `module load git-lfs` or\n"
              "`conda install -c conda-forge git-lfs`, then `git lfs install`.",
              file=sys.stderr)

    if repo.exists():
        print(f"{repo} exists; running `git lfs pull` to fill in any pointers")
        subprocess.run(["git", "lfs", "pull"], cwd=repo, check=False)
    else:
        subprocess.run(["git", "lfs", "install"], check=False)
        subprocess.run(["git", "clone", PRIMOCK_REPO, str(repo)], check=True)
        subprocess.run(["git", "lfs", "pull"], cwd=repo, check=False)

    audio = sorted((repo / "audio").glob("*.wav"))
    tg = sorted((repo / "transcripts").glob("*"))
    print(f"primock57: {len(audio)} wav files, {len(tg)} transcript files")

    # An LFS pointer file is ~130 bytes. Real audio is megabytes.
    pointers = [p for p in audio if p.stat().st_size < 10_000]
    if pointers:
        raise RuntimeError(
            f"{len(pointers)} audio files are LFS pointers, not audio "
            f"(e.g. {pointers[0].name}, {pointers[0].stat().st_size} bytes). "
            "Install git-lfs and run `git lfs pull` in the clone.")
    if not audio:
        raise RuntimeError(f"no wav files under {repo/'audio'}")
    return repo


def download_fareez(dest: Path, *, keep_zip: bool = False) -> Path:
    """Download and unpack the figshare archive. Returns the extract directory."""
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "fareez_Data.zip"
    out_dir = dest / "fareez"

    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"{out_dir} already populated; skipping download")
        return out_dir

    # Resolve through the API rather than hardcoding, in case a new version
    # is published. Falls back to the verified direct URL.
    url, expect_md5, expect_size = FARESZ_FILE_URL, FARESZ_MD5, FARESZ_BYTES
    try:
        with urllib.request.urlopen(FARESZ_API, timeout=60) as r:
            meta = json.load(r)
        f = meta["files"][0]
        url = f.get("download_url", url)
        expect_md5 = f.get("supplied_md5") or f.get("computed_md5") or expect_md5
        expect_size = f.get("size", expect_size)
        print(f"figshare: {meta.get('title')!r} -> {f.get('name')} "
              f"({expect_size/1e9:.2f} GB)")
    except Exception as e:
        print(f"figshare API unavailable ({e}); using the verified direct URL",
              file=sys.stderr)

    if not zip_path.exists() or zip_path.stat().st_size != expect_size:
        print(f"downloading {url} -> {zip_path} ({expect_size/1e9:.2f} GB)")
        with urllib.request.urlopen(url, timeout=600) as r, open(zip_path, "wb") as out:
            shutil.copyfileobj(r, out, length=1 << 20)

    got = zip_path.stat().st_size
    if got != expect_size:
        raise RuntimeError(f"size mismatch: got {got}, expected {expect_size}. "
                           "The download was truncated; delete and retry.")
    print("verifying md5 (takes a minute on 1 GB)...")
    digest = md5sum(zip_path)
    if digest != expect_md5:
        raise RuntimeError(f"md5 mismatch: {digest} != {expect_md5}")
    print("md5 ok")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Extract into its own empty directory and never run anything from inside it.
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            p = Path(name)
            if p.is_absolute() or ".." in p.parts:
                raise RuntimeError(f"refusing unsafe archive member {name!r}")
        zf.extractall(out_dir)
    if not keep_zip:
        zip_path.unlink()

    n_audio = sum(1 for _ in out_dir.rglob("*.mp3"))
    n_txt = sum(1 for _ in out_dir.rglob("*.txt"))
    print(f"fareez: {n_audio} mp3 files, {n_txt} txt files under {out_dir}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=Path("data/raw"))
    ap.add_argument("--only", choices=["primock", "fareez"], default=None)
    ap.add_argument("--keep-zip", action="store_true")
    a = ap.parse_args()

    if a.only in (None, "primock"):
        download_primock(a.dest)
    if a.only in (None, "fareez"):
        download_fareez(a.dest, keep_zip=a.keep_zip)


if __name__ == "__main__":
    main()
