"""HF cache goes to ~/scratch on PACE, never a literal '~' directory."""

import os

from sunoasr.env import configure_hf_cache

VARS = ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "HF_ASSETS_CACHE")


def _clean(monkeypatch, home):
    monkeypatch.setenv("HOME", str(home))
    for v in VARS:
        monkeypatch.delenv(v, raising=False)


def test_pace_scratch_used_and_expanded(tmp_path, monkeypatch):
    _clean(monkeypatch, tmp_path)
    (tmp_path / "scratch").mkdir()
    monkeypatch.chdir(tmp_path)
    root = configure_hf_cache()
    assert root == tmp_path / "scratch" / "huggingface_cache"
    assert root.is_dir()
    assert os.environ["HF_HUB_CACHE"] == str(root / "hub")
    assert os.environ["HF_DATASETS_CACHE"] == str(root / "datasets")
    assert not (tmp_path / "~").exists()


def test_existing_hf_home_respected(tmp_path, monkeypatch):
    _clean(monkeypatch, tmp_path)
    (tmp_path / "scratch").mkdir()
    monkeypatch.setenv("HF_HOME", str(tmp_path / "mine"))
    monkeypatch.setenv("HF_HUB_CACHE", "/elsewhere/hub")
    assert configure_hf_cache() == tmp_path / "mine"
    assert os.environ["HF_HUB_CACHE"] == "/elsewhere/hub"
    assert os.environ["HF_ASSETS_CACHE"] == str(tmp_path / "mine" / "assets")


def test_no_scratch_leaves_defaults(tmp_path, monkeypatch):
    _clean(monkeypatch, tmp_path)
    assert configure_hf_cache() is None
    assert "HF_HOME" not in os.environ
