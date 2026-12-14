"""
pipeline/narration/cosy.py

Generates Hindi narration audio.
Active backend: edge-tts (Microsoft Edge TTS, free, native Hindi voices).

Voice options — set cosyvoice.edge_tts_voice in settings.yaml:
  hi-IN-SwaraNeural   (female, default)
  hi-IN-MadhurNeural  (male)

edge-tts outputs MP3; this module converts to WAV via FFmpeg so the
rest of the pipeline (which expects narration.wav) is unchanged.
"""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
import wave
from pathlib import Path

from config.loader import get
from pipeline.models import GeneratedContent, Verse, VersePaths

log = logging.getLogger(__name__)


# ── edge-tts helpers ──────────────────────────────────────────────────────────

def _get_ffmpeg() -> str:
    """Return FFmpeg path for the current OS (Windows native or WSL)."""
    import sys
    configured = get("paths.ffmpeg", "ffmpeg")
    if sys.platform == "win32":
        return configured  # already a Windows path, use as-is
    # WSL: convert C:/... → /mnt/c/...
    s = configured.replace("\\", "/")
    m = re.match(r"^([a-zA-Z]):/?(.*)", s)
    return f"/mnt/{m.group(1).lower()}/{m.group(2)}" if m else s


def _call_edge_tts(text: str, voice: str, rate: str = "+0%") -> bytes:
    """Generate speech with edge-tts, return WAV bytes (48 kHz stereo).

    rate: edge-tts speaking-rate offset (e.g. "+20%") — Hindi voices speak
    noticeably slower than word-count estimates assume, so callers producing
    fast-paced content (e.g. rashifal) may want to speed this up.
    """
    import asyncio
    import edge_tts

    # edge-tts saves MP3 natively; we convert to WAV for the rest of the pipeline
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tmp_mp3 = Path(f.name)

    async def _gen() -> None:
        comm = edge_tts.Communicate(text, voice=voice, rate=rate)
        await comm.save(str(tmp_mp3))

    asyncio.run(_gen())

    tmp_wav = tmp_mp3.with_suffix(".wav")
    ffmpeg = _get_ffmpeg()
    try:
        subprocess.run(
            [ffmpeg, "-y", "-i", str(tmp_mp3),
             "-ar", "48000", "-ac", "2", "-acodec", "pcm_s16le",
             str(tmp_wav)],
            check=True,
            capture_output=True,
        )
        return tmp_wav.read_bytes()
    finally:
        tmp_mp3.unlink(missing_ok=True)
        tmp_wav.unlink(missing_ok=True)


# ── Main narration generator ──────────────────────────────────────────────────

class CosyVoiceNarration:
    def __init__(self) -> None:
        self._enabled = get("cosyvoice.enabled", False)
        self._voice = get("cosyvoice.edge_tts_voice", "hi-IN-SwaraNeural")
        self._target_duration = get("cosyvoice.target_duration", 17)

    def generate(
        self,
        verse: Verse,
        content: GeneratedContent,
        paths: VersePaths,
        force: bool = False,
    ) -> Path:
        out = paths.narration_audio
        if not force and out.exists():
            log.info("Cache hit — narration exists for %s", verse.id)
            return out

        paths.ensure()

        if not self._enabled:
            log.warning(
                "Narration disabled — writing %ds silence for %s. "
                "Set cosyvoice.enabled = true in settings.yaml.",
                self._target_duration,
                verse.id,
            )
            _write_silence(out, duration_seconds=self._target_duration)
            return out

        log.info("Generating Hindi narration for %s via edge-tts (%s)", verse.id, self._voice)
        audio_bytes = _call_edge_tts(content.narration_script, self._voice)
        out.write_bytes(audio_bytes)
        log.info("Narration saved: %s (%d KB)", out, len(audio_bytes) // 1024)
        return out


# ── Silence WAV generator ─────────────────────────────────────────────────────

def _write_silence(path: Path, duration_seconds: float, sample_rate: int = 48000) -> None:
    num_samples = int(sample_rate * duration_seconds)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00" * num_samples * 2 * 2)
    log.debug("Silence WAV written: %s (%.1fs)", path.name, duration_seconds)


# ── Hook audio generator ──────────────────────────────────────────────────────

def generate_hook_audio(
    verse: Verse,
    content: GeneratedContent,
    paths: VersePaths,
    force: bool = False,
) -> Path:
    """Generate TTS audio for the hook line (1-3s clip shown at start of Short)."""
    out = paths.hook_audio
    if not force and out.exists():
        log.info("Cache hit — hook audio exists for %s", verse.id)
        return out

    if not content.hook_line:
        log.warning("No hook_line for %s — writing silence", verse.id)
        _write_silence(out, duration_seconds=2.0)
        return out

    voice = get("cosyvoice.edge_tts_voice", "hi-IN-SwaraNeural")
    log.info("Generating hook audio for %s: %s", verse.id, content.hook_line[:60])
    audio_bytes = _call_edge_tts(content.hook_line, voice)
    out.write_bytes(audio_bytes)
    log.info("Hook audio saved: %s", out.name)
    return out


# ── Convenience functions ─────────────────────────────────────────────────────

def generate_narration(
    verse: Verse,
    content: GeneratedContent,
    paths: VersePaths,
    force: bool = False,
) -> Path:
    return CosyVoiceNarration().generate(verse, content, paths, force=force)
