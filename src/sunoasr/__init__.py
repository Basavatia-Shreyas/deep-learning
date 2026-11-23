"""suno-asr: patient-conditioned contextual biasing for clinical ASR."""

# Must run before anything imports transformers / huggingface_hub.
from .env import configure_hf_cache as _configure_hf_cache

_configure_hf_cache()
