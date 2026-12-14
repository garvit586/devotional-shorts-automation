from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

_CONFIG_PATH = Path(__file__).parent / "settings.yaml"
_ENV_PATH = Path(__file__).parent.parent / ".env"


@lru_cache(maxsize=1)
def load_settings() -> dict:
    load_dotenv(_ENV_PATH)

    with _CONFIG_PATH.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Overlay secrets from environment / .env
    _overlay(cfg, "gemini.api_key", "GEMINI_API_KEY")
    _overlay(cfg, "image.azure_openai.api_key", "OPENAI_API_KEY")
    _overlay(cfg, "image.azure_openai.api_base", "OPENAI_API_BASE")
    _overlay(cfg, "image.azure_openai.api_version", "OPENAI_API_VERSION")
    _overlay(cfg, "image.azure_openai.model", "OPENAI_MODEL")
    # Bhajan pipeline — uses direct OpenAI API (same OPENAI_API_KEY, no base URL needed)
    _overlay(cfg, "bhajan.openai.api_key", "OPENAI_API_KEY")
    _overlay(cfg, "bhajan.pexels.api_key", "PEXELS_API_KEY")
    _overlay(cfg, "meditation.pexels.api_key", "PEXELS_API_KEY")
    _overlay(cfg, "meditation.pixabay.api_key", "PIXABAY_API_KEY")
    # Machine-specific paths (set in .env so settings.yaml stays OS-agnostic)
    _overlay(cfg, "paths.ffmpeg",          "FFMPEG_PATH")
    _overlay(cfg, "paths.ffprobe",         "FFPROBE_PATH")
    _overlay(cfg, "paths.fonts.devanagari", "FONT_DEVANAGARI")
    _overlay(cfg, "bhajan.music.server_dir", "ACESTEP_SERVER_DIR")

    return cfg


def get(key: str, default=None):
    """Dot-path access into loaded settings, e.g. get('ace_step.api_url')."""
    cfg = load_settings()
    parts = key.split(".")
    node = cfg
    for p in parts:
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


# ── helpers ───────────────────────────────────────────────────────────────────

def _overlay(cfg: dict, dot_path: str, env_var: str) -> None:
    val = os.environ.get(env_var, "")
    if not val:
        return
    parts = dot_path.split(".")
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = val
