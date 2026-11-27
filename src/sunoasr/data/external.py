"""Extra TRAINING corpora: transcripts first, then audio for a selected subset.

Four corpora, all train-only (the test sets stay Fareez-test + PriMock57, so
"PriMock was never seen" still holds under the holdout scheme):

    afrispeech        intronhealth/afrispeech-200 (HF, gated: request access)
                      Accented read speech; we keep the CLINICAL domain only.
    syn_med           united-we-care/United-Syn-Med (HF, gated: accept terms)
                      Synthetic TTS medical speech. We sample from their
                      validation split (one 4.4 GB tar) instead of the 35 GB
                      train tar -- it is all train data to us.
    multimed_en       leduckhai/MultiMed, English config only (HF, open).
    kaggle_medspeech  paultimothymooney/medical-speech-transcription-and-intent
                      (Kaggle; needs an API token, see kaggle_credentials_ok). ~8 h of symptom
                      phrases. Known label noise: run the Whisper sanity filter.

The workflow is the same for every corpus and is driven from
notebooks/01_eda_and_data.ipynb:

    1. `<corpus>_transcripts()`  -> DataFrame [clip_id, text, duration,
       speaker, ref]. Small downloads only (CSV / parquet text columns).
    2. tag the text, score each clip for medical-term density, choose a subset
       (sunoasr.eda.analysis.select_clips).
    3. `fetch_audio(corpus, selected_df)` -> 16 kHz mono FLAC under
       data/raw/<corpus>/audio/ and a manifest fragment
       data/interim/external/<corpus>.jsonl.
    4. `python -m sunoasr.data.extend` merges fragments into
       data/processed/manifest_<name>.jsonl + splits_<tag>_<name>.json.

Nothing here keeps a full archive: tars are downloaded one at a time to
`tmp_dir`, the selected members are converted, and the tar is deleted.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import tarfile
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .segment import Utt

SR = 16_000
MIN_S, MAX_S = 0.5, 29.8          # Whisper window; dataset.py refuses > 30 s
RAW = Path("data/raw")
FRAGMENTS = Path("data/interim/external")

AFRI_REPO = "intronhealth/afrispeech-200"
SYNMED_REPO = "united-we-care/United-Syn-Med"
MULTIMED_REPO = "leduckhai/MultiMed"
KAGGLE_SLUG = "paultimothymooney/medical-speech-transcription-and-intent"

CORPORA = ("afrispeech", "syn_med", "multimed_en", "kaggle_medspeech")
WORDS_PER_S = 2.6                 # duration estimate when a corpus has none


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def safe_id(s: str) -> str:
    """Filesystem- and uid-safe identifier."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_")
    return s[:80] or "x"


def pick_column(columns: Iterable[str], candidates: Iterable[str],
                *, required: bool = True, what: str = "") -> str | None:
    """First candidate present (case-insensitive). Corpora rename columns
    between releases; fail loudly with the real column list if none match."""
    lower = {c.lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    if required:
        raise KeyError(f"no {what or 'matching'} column among {list(candidates)}; "
                       f"columns are {list(columns)}")
    return None


def estimate_duration(text: str) -> float:
    return max(MIN_S, len(str(text).split()) / WORDS_PER_S)


def to_flac(audio, sr: int, out: Path) -> float:
    """Write mono 16 kHz FLAC; return duration in seconds."""
    import numpy as np
    import soundfile as sf

    a = np.asarray(audio, dtype="float32")
    if a.ndim == 2:
        a = a.mean(axis=1)
    if sr != SR:
        import librosa
        a = librosa.resample(a, orig_sr=sr, target_sr=SR)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), a, SR, format="FLAC", subtype="PCM_16")
    return len(a) / SR


def decode_bytes(b: bytes):
    """Audio bytes (wav/flac/mp3/ogg) -> (array, sr)."""
    import soundfile as sf
    try:
        a, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
        return a, sr
    except Exception:
        import librosa
        a, sr = librosa.load(io.BytesIO(b), sr=None, mono=True)
        return a, sr


def make_utt(corpus: str, clip_id: str, speaker: str | None, path: Path,
             duration: float, text: str) -> Utt:
    cid = safe_id(clip_id)
    return Utt(uid=f"{corpus}_{cid}",
               encounter_id=f"{corpus}_{safe_id(speaker) if speaker else cid}",
               corpus=corpus, audio_path=str(path), start=0.0,
               end=round(duration, 3), duration=round(duration, 3),
               speaker="other", text=" ".join(str(text).split()),
               flags=["external"])


def write_fragment(corpus: str, utts: list[Utt], out_dir: Path = FRAGMENTS) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{corpus}.jsonl"
    with open(p, "w", encoding="utf-8") as fh:
        for u in utts:
            fh.write(json.dumps(asdict(u)) + "\n")
    return p


def _finish(df):
    """Common clean-up for transcript tables."""
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    est = df["text"].map(estimate_duration)
    df["duration_estimated"] = df["duration"].isna()
    df["duration"] = df["duration"].fillna(est).astype(float)
    df = df[(df["duration"] >= MIN_S) & (df["duration"] <= MAX_S)]
    return df.drop_duplicates("clip_id").reset_index(drop=True)


def hf_access_ok(repo: str) -> tuple[bool, str]:
    """Can this HF token read a gated dataset? Returns (ok, message)."""
    from huggingface_hub import HfApi, hf_hub_download
    try:
        api = HfApi()
        if hasattr(api, "auth_check"):
            api.auth_check(repo, repo_type="dataset")
        else:  # older huggingface_hub: listing works without access, a download does not
            hf_hub_download(repo, "README.md", repo_type="dataset")
        return True, "ok"
    except Exception as e:  # GatedRepoError / RepositoryNotFoundError / no token
        return False, (f"{type(e).__name__}: request access at "
                       f"https://huggingface.co/datasets/{repo} (logged in as "
                       "the account whose token is in HF_TOKEN)")


# --------------------------------------------------------------------------
# MultiMed (English)
# --------------------------------------------------------------------------

def multimed_transcripts(split: str = "train"):
    """Downloads the English parquet shards (~2.9 GB for train) into the HF
    cache and reads only the text/duration columns."""
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(f for f in HfApi().list_repo_files(MULTIMED_REPO, repo_type="dataset")
                   if f.startswith("English/") and Path(f).name.startswith(split + "-"))
    if not files:
        raise FileNotFoundError(f"no English/{split}-*.parquet in {MULTIMED_REPO}")
    rows = []
    for f in files:
        p = hf_hub_download(MULTIMED_REPO, f, repo_type="dataset")
        t = pq.read_table(p, columns=["text", "duration"]).to_pydict()
        stem = Path(f).stem
        for i, (txt, dur) in enumerate(zip(t["text"], t["duration"])):
            rows.append({"clip_id": f"{stem}_{i:06d}", "text": txt,
                         "duration": dur, "speaker": None, "ref": f"{p}::{i}"})
    return _finish(pd.DataFrame(rows))


def _fetch_multimed(sel, out_dir: Path) -> list[Utt]:
    import pyarrow.parquet as pq

    utts = []
    by_file: dict[str, list] = {}
    for r in sel.itertuples():
        path, idx = r.ref.rsplit("::", 1)
        by_file.setdefault(path, []).append((int(idx), r))
    for path, items in by_file.items():
        col = pq.read_table(path, columns=["audio"]).column("audio")
        for idx, r in items:
            a = col[idx].as_py()
            arr, sr = decode_bytes(a["bytes"])
            out = out_dir / f"{safe_id(r.clip_id)}.flac"
            dur = to_flac(arr, sr, out)
            utts.append(make_utt("multimed_en", r.clip_id, r.speaker, out, dur, r.text))
    return utts


# --------------------------------------------------------------------------
# United-Syn-Med
# --------------------------------------------------------------------------

def synmed_transcripts(split: str = "validation"):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(SYNMED_REPO, f"data/{split}.csv", repo_type="dataset")
    raw = pd.read_csv(p)
    tcol = pick_column(raw.columns, ["transcription", "transcript", "text",
                                     "sentence", "normalized_text"], what="text")
    fcol = pick_column(raw.columns, ["file_name", "filename", "audio_filename",
                                     "path", "audio_path", "audio", "file"],
                       what="audio file")
    dcol = pick_column(raw.columns, ["duration", "audio_duration", "length"],
                       required=False)
    scol = pick_column(raw.columns, ["speaker", "speaker_id", "voice", "voice_id"],
                       required=False)
    df = pd.DataFrame({
        "clip_id": raw[fcol].astype(str).map(lambda s: Path(s).stem),
        "text": raw[tcol],
        "duration": raw[dcol] if dcol else None,
        "speaker": raw[scol].astype(str) if scol else None,
        "ref": raw[fcol].astype(str).map(lambda s: Path(s).name),
    })
    df.attrs["split"] = split
    df.attrs["columns"] = list(raw.columns)
    return _finish(df)


def _download(repo: str, filename: str, tmp_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo, filename, repo_type="dataset",
                                local_dir=str(tmp_dir)))


def _extract_members(tar_path: Path, wanted: dict[str, object], corpus: str,
                     out_dir: Path, budget_s: float | None = None) -> list[Utt]:
    """Stream a tar(.gz); convert members whose file STEM is in `wanted`
    (stem -> row). Stops early once all wanted names are found or the
    duration budget is used up."""
    utts, used = [], 0.0
    remaining = dict(wanted)
    with tarfile.open(tar_path, mode="r|*") as tf:
        for m in tf:
            if not m.isfile():
                continue
            key = Path(m.name).stem
            if key not in remaining:
                continue
            r = remaining.pop(key)
            arr, sr = decode_bytes(tf.extractfile(m).read())
            out = out_dir / f"{safe_id(r.clip_id)}.flac"
            dur = to_flac(arr, sr, out)
            if not (MIN_S <= dur <= MAX_S):
                out.unlink(missing_ok=True)
                continue
            utts.append(make_utt(corpus, r.clip_id, r.speaker, out, dur, r.text))
            used += dur
            if not remaining or (budget_s is not None and used >= budget_s):
                break
    return utts


def _fetch_synmed(sel, out_dir: Path, tmp_dir: Path, keep_archives: bool) -> list[Utt]:
    split = sel.attrs.get("split", "validation")
    tar = _download(SYNMED_REPO, f"data/audio/{split}.tar.gz", tmp_dir)
    wanted = {Path(r.ref).stem: r for r in sel.itertuples()}
    try:
        return _extract_members(tar, wanted, "syn_med", out_dir)
    finally:
        if not keep_archives:
            tar.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# AfriSpeech-200 (clinical domain)
# --------------------------------------------------------------------------

def afrispeech_transcripts(split: str = "train", domain: str | None = "clinical"):
    """Downloads every accent's <split>.csv (small) and concatenates them."""
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(f for f in HfApi().list_repo_files(AFRI_REPO, repo_type="dataset")
                   if f.startswith("transcripts/") and f.endswith(f"/{split}.csv"))
    frames = []
    for f in files:
        p = hf_hub_download(AFRI_REPO, f, repo_type="dataset")
        d = pd.read_csv(p)
        d["_accent"] = f.split("/")[1]
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    tcol = pick_column(raw.columns, ["transcript", "text", "sentence"], what="text")
    pcol = pick_column(raw.columns, ["audio_paths", "audio_path", "path",
                                     "audio_id", "file_name"], what="audio path")
    dom = pick_column(raw.columns, ["domain"], required=False)
    dcol = pick_column(raw.columns, ["duration"], required=False)
    scol = pick_column(raw.columns, ["user_ids", "user_id", "speaker_id",
                                     "speaker"], required=False)
    if domain and dom:
        raw = raw[raw[dom].astype(str).str.lower() == domain]
    elif domain and not dom:
        print("WARNING: no 'domain' column; keeping all domains")
    df = pd.DataFrame({
        "clip_id": raw[pcol].astype(str).map(lambda s: Path(s).stem),
        "text": raw[tcol],
        "duration": raw[dcol] if dcol else None,
        "speaker": raw[scol].astype(str) if scol else None,
        "ref": raw[pcol].astype(str).map(lambda s: Path(s).name),
        "accent": raw["_accent"],
    })
    df.attrs["split"] = split
    df.attrs["columns"] = list(raw.columns)
    return _finish(df)


def afrispeech_tar_plan(sel, split: str = "train"):
    """Which tars to fetch, best expected yield (selected hours per GB) first."""
    import pandas as pd
    from huggingface_hub import HfApi

    api = HfApi()
    rows = []
    hours = sel.groupby("accent")["duration"].sum() / 3600
    for accent, h in hours.items():
        try:
            tree = list(api.list_repo_tree(AFRI_REPO, path_in_repo=f"audio/{accent}/{split}",
                                           repo_type="dataset"))
        except Exception:
            continue
        tars = [t for t in tree if getattr(t, "path", "").endswith((".tar.gz", ".tar"))]
        gb = sum(t.size for t in tars) / 1e9
        for t in tars:
            rows.append({"accent": accent, "tar": t.path, "gb": t.size / 1e9,
                         "accent_selected_h": h, "accent_gb": gb,
                         "yield_h_per_gb": h / max(gb, 1e-6)})
    return pd.DataFrame(rows).sort_values(["yield_h_per_gb", "accent", "tar"],
                                          ascending=[False, True, True]).reset_index(drop=True)


def _fetch_afrispeech(sel, out_dir: Path, tmp_dir: Path, keep_archives: bool,
                      target_hours: float, max_download_gb: float) -> list[Utt]:
    plan = afrispeech_tar_plan(sel, sel.attrs.get("split", "train"))
    utts: list[Utt] = []
    got_s, dl_gb = 0.0, 0.0
    for p in plan.itertuples():
        if got_s >= target_hours * 3600:
            break
        if dl_gb + p.gb > max_download_gb:
            print(f"  download budget reached ({dl_gb:.1f} GB); stopping")
            break
        rows = sel[sel["accent"] == p.accent]
        done = {u.uid for u in utts}
        wanted = {Path(r.ref).stem: r for r in rows.itertuples()
                  if f"afrispeech_{safe_id(r.clip_id)}" not in done}
        if not wanted:
            continue
        print(f"  {p.tar} ({p.gb:.2f} GB) ...", flush=True)
        tar = _download(AFRI_REPO, p.tar, tmp_dir)
        dl_gb += p.gb
        try:
            new = _extract_members(tar, wanted, "afrispeech", out_dir,
                                   budget_s=target_hours * 3600 - got_s)
        finally:
            if not keep_archives:
                tar.unlink(missing_ok=True)
        utts += new
        got_s += sum(u.duration for u in new)
        print(f"    +{len(new)} clips, total {got_s/3600:.2f} h, "
              f"downloaded {dl_gb:.1f} GB", flush=True)
    return utts


# --------------------------------------------------------------------------
# Kaggle medical speech
# --------------------------------------------------------------------------

def kaggle_credentials_ok() -> bool:
    """Any of the ways the Kaggle CLI accepts credentials: the newer API token
    (env var or ~/.kaggle/access_token) or the legacy kaggle.json / username+key."""
    kdir = Path(os.environ.get("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle")
    return bool(os.environ.get("KAGGLE_API_TOKEN")
                or (kdir / "access_token").exists()
                or (kdir / "kaggle.json").exists()
                or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")))


def kaggle_download(dest: Path = RAW / "kaggle_medspeech" / "src") -> Path:
    """`kaggle datasets download` into dest (5.9 GB zip, unzipped then deleted)."""
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.rglob("overview-of-recordings.csv")):
        return dest
    if not kaggle_credentials_ok():
        raise RuntimeError(
            "No Kaggle credentials. kaggle.com -> Settings -> API -> 'Create New "
            "Token'; notebook 01 section 4.0 prompts for it (or set KAGGLE_API_TOKEN).")
    subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_SLUG,
                    "-p", str(dest), "--unzip"], check=True)
    return dest


def kaggle_transcripts(root: Path = RAW / "kaggle_medspeech" / "src"):
    import pandas as pd
    import soundfile as sf

    csvs = list(root.rglob("overview-of-recordings.csv"))
    if not csvs:
        raise FileNotFoundError(f"overview-of-recordings.csv not under {root}; "
                                "run kaggle_download() first")
    raw = pd.read_csv(csvs[0])
    tcol = pick_column(raw.columns, ["phrase", "text", "transcript"], what="text")
    fcol = pick_column(raw.columns, ["file_name", "filename"], what="file")
    scol = pick_column(raw.columns, ["speaker_id", "speaker"], required=False)
    wavs = {p.name: p for p in root.rglob("*.wav")}
    durs, refs = [], []
    for f in raw[fcol].astype(str):
        p = wavs.get(Path(f).name)
        refs.append(str(p) if p else None)
        try:
            durs.append(sf.info(str(p)).duration if p else None)
        except Exception:
            durs.append(None)
    df = pd.DataFrame({"clip_id": raw[fcol].astype(str).map(lambda s: Path(s).stem),
                       "text": raw[tcol], "duration": durs,
                       "speaker": raw[scol].astype(str) if scol else None,
                       "ref": refs})
    for c in ("prompt", "overall_quality_of_the_audio", "audio_clipping",
              "background_noise_audible", "quiet_speaker"):
        if c in raw.columns:
            df[c] = raw[c].values
    df = df[df["ref"].notna()]
    return _finish(df)


def _fetch_kaggle(sel, out_dir: Path) -> list[Utt]:
    import soundfile as sf
    utts = []
    for r in sel.itertuples():
        a, sr = sf.read(r.ref, dtype="float32", always_2d=False)
        out = out_dir / f"{safe_id(r.clip_id)}.flac"
        dur = to_flac(a, sr, out)
        if MIN_S <= dur <= MAX_S:
            utts.append(make_utt("kaggle_medspeech", r.clip_id, r.speaker, out, dur, r.text))
    return utts


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def fetch_audio(corpus: str, sel, *, tmp_dir: Path | None = None,
                keep_archives: bool = False, target_hours: float | None = None,
                max_download_gb: float = 40.0) -> Path:
    """Convert the selected clips to FLAC and write the manifest fragment.

    Re-running replaces the corpus's fragment (and reuses FLACs already on
    disk only implicitly -- they are simply overwritten)."""
    if corpus not in CORPORA:
        raise ValueError(f"corpus must be one of {CORPORA}")
    out_dir = RAW / corpus / "audio"
    tmp_dir = tmp_dir or Path(os.path.expanduser("~/scratch/tmp_downloads"))
    if corpus == "multimed_en":
        utts = _fetch_multimed(sel, out_dir)
    elif corpus == "syn_med":
        utts = _fetch_synmed(sel, out_dir, tmp_dir, keep_archives)
    elif corpus == "afrispeech":
        th = target_hours if target_hours is not None else sel["duration"].sum() / 3600
        utts = _fetch_afrispeech(sel, out_dir, tmp_dir, keep_archives, th, max_download_gb)
    else:
        utts = _fetch_kaggle(sel, out_dir)
    p = write_fragment(corpus, utts)
    (FRAGMENTS / "unfiltered" / f"{corpus}.jsonl").unlink(missing_ok=True)  # stale now
    h = sum(u.duration for u in utts) / 3600
    print(f"{corpus}: {len(utts)} clips, {h:.2f} h -> {p}")
    return p


def disk_usage(path: Path) -> float:
    """GB used under path (for the notebook's storage report)."""
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


# --------------------------------------------------------------------------
# optional quality filter (GPU)
# --------------------------------------------------------------------------

def whisper_wer_filter(fragment: Path, max_wer: float = 0.6,
                       model_name: str = "openai/whisper-small",
                       batch_size: int = 16) -> dict:
    """Drop clips whose transcript does not match the audio.

    Off-the-shelf Whisper transcribes every clip; a clip with WER above
    `max_wer` (default 60%) almost always has a wrong transcript, silence or
    a broken file -- the Kaggle set documents both. The threshold is loose on
    purpose: a strict one would keep only what Whisper already handles and
    throw away exactly the hard medical words we want to train on.

    The original fragment is kept once as unfiltered/<corpus>.jsonl and the
    dropped clips are listed in <corpus>.dropped.tsv for inspection."""
    import jiwer
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from ..normalize import normalize_for_scoring
    from .dataset import load_segment
    from .segment import read_manifest

    fragment = Path(fragment)
    backup = fragment.parent / "unfiltered" / fragment.name
    if not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(fragment, backup)
    utts = read_manifest(backup)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    proc = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=dtype).to(device).eval()
    hyps: list[str] = []
    for i in range(0, len(utts), batch_size):
        b = utts[i:i + batch_size]
        audio = [load_segment(u.audio_path, u.start, u.end) for u in b]
        feats = proc.feature_extractor(audio, sampling_rate=SR,
                                       return_tensors="pt").input_features
        with torch.no_grad():
            ids = model.generate(feats.to(device, dtype), language="en",
                                 task="transcribe", max_new_tokens=200)
        hyps += proc.batch_decode(ids, skip_special_tokens=True)
        if (i // batch_size) % 50 == 0:
            print(f"  {i + len(b)}/{len(utts)}", flush=True)

    keep, dropped = [], []
    for u, h in zip(utts, hyps):
        ref, hyp = normalize_for_scoring(u.text), normalize_for_scoring(h)
        w = jiwer.wer(ref, hyp) if ref else 1.0
        (keep if w <= max_wer else dropped).append((u, h, w))
    write_fragment(fragment.stem, [u for u, _, _ in keep], fragment.parent)
    with open(fragment.with_suffix(".dropped.tsv"), "w", encoding="utf-8") as fh:
        fh.write("uid\twer\tref\thyp\n")
        for u, h, w in sorted(dropped, key=lambda x: -x[2]):
            fh.write(f"{u.uid}\t{w:.2f}\t{u.text}\t{h}\n")
    kept_h = sum(u.duration for u, _, _ in keep) / 3600
    return {"corpus": fragment.stem, "clips": len(utts), "kept": len(keep),
            "dropped": len(dropped), "kept_hours": round(kept_h, 2),
            "median_wer_kept": round(sorted(w for *_, w in keep)[len(keep) // 2], 3) if keep else None}
