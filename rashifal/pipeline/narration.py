"""
rashifal/pipeline/narration.py

Generates Hindi TTS audio for the video script: one file for the hook, one per
rashi line, one for the cta — 14 files total, each independently cached. Reuses
_call_edge_tts from pipeline/narration/cosy.py verbatim (generic text -> wav bytes).
"""

from __future__ import annotations

import logging
from pathlib import Path

from config.loader import get
from pipeline.narration.cosy import _call_edge_tts
from rashifal.pipeline.data import rashi_by_name
from rashifal.pipeline.models import RashifalPaths, RashifalScript

log = logging.getLogger(__name__)


def generate_all_narration(
    script: RashifalScript,
    paths: RashifalPaths,
    force: bool = False,
) -> dict[str, Path]:
    voice = get("rashifal.narration.voice", "hi-IN-SwaraNeural")
    rate = get("rashifal.narration.rate", "+0%")
    paths.ensure()

    out: dict[str, Path] = {}

    def _generate(key: str, text: str) -> None:
        wav_path = paths.narration_wav(key)
        if not force and wav_path.exists():
            log.info("Cache hit — narration exists for %s", key)
            out[key] = wav_path
            return
        log.info("Generating narration for %s: %s", key, text[:60])
        audio_bytes = _call_edge_tts(text, voice, rate=rate)
        wav_path.write_bytes(audio_bytes)
        out[key] = wav_path

    _generate("hook", script.hook)
    for line in script.rashis:
        rashi = rashi_by_name(line.rashi)
        _generate(rashi.key, line.text)
    _generate("cta", script.cta)

    return out
