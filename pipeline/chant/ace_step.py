"""
pipeline/chant/ace_step.py

Generates a short (5-8s) Sanskrit Vedic chant via the ACE-Step 1.5 local API.

Prerequisites:
  Start ACE-Step server before running:
    cd ACE-Step-1.5 && start_api_server.bat
  Default API: http://localhost:8001
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from config.loader import get
from pipeline.models import Verse, VersePaths

log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_CAPTION = get(
    "ace_step.caption",
    (
        "Vedic chant, Sanskrit mantra, traditional Indian devotional, "
        "tanpura drone, tabla gentle beat, harmonium, male single voice chanting, "
        "sacred meditative temple atmosphere, slow 80 BPM, ancient spiritual, "
        "authentic North Indian classical, reverberant, no modern instruments"
    ),
)


# ── ACE-Step client ───────────────────────────────────────────────────────────

class AceStepChant:
    def __init__(self) -> None:
        self._api_url = get("ace_step.api_url", "http://localhost:8001").rstrip("/")
        self._duration = get("ace_step.audio_duration", 8)
        self._bpm = get("ace_step.bpm", 80)
        self._key_scale = get("ace_step.key_scale", "C Major")
        self._time_sig = str(get("ace_step.time_signature", "4"))
        self._steps = get("ace_step.inference_steps", 20)
        self._model = get("ace_step.model", "acestep-v15-turbo")
        self._fmt = get("ace_step.audio_format", "mp3")
        self._poll_interval = get("ace_step.poll_interval", 8)

    # ── Public ────────────────────────────────────────────────────────────────

    def generate(self, verse: Verse, paths: VersePaths, force: bool = False) -> Path:
        """Generate chant.mp3 for the verse. Returns path. Uses cache if exists."""
        out = paths.chant_audio
        if not force and out.exists():
            log.info("Cache hit — chant exists for %s", verse.id)
            return out

        self._check_api()

        lyrics = _build_lyrics(verse)
        log.info("Submitting chant task for %s (%ds)", verse.id, self._duration)

        task_id = self._submit(lyrics)
        log.info("Task ID: %s — polling every %ds", task_id, self._poll_interval)

        result = self._poll(task_id)
        audio_bytes = self._download(result)

        paths.ensure()
        out.write_bytes(audio_bytes)
        log.info("Chant saved: %s (%d KB)", out, len(audio_bytes) // 1024)
        return out

    # ── Private ───────────────────────────────────────────────────────────────

    def _check_api(self) -> None:
        try:
            with urllib.request.urlopen(f"{self._api_url}/health", timeout=5) as r:
                r.read()
        except Exception as exc:
            raise RuntimeError(
                f"ACE-Step API not reachable at {self._api_url}.\n"
                f"Start it: cd ACE-Step-1.5 && start_api_server.bat\n"
                f"Error: {exc}"
            ) from exc

    def _submit(self, lyrics: str) -> str:
        payload = {
            "prompt": _CAPTION,
            "lyrics": lyrics,
            "vocal_language": "hi",
            "audio_duration": self._duration,
            "bpm": self._bpm,
            "key_scale": self._key_scale,
            "time_signature": self._time_sig,
            "inference_steps": self._steps,
            "batch_size": 1,
            "thinking": False,
            "model": self._model,
            "audio_format": self._fmt,
        }
        resp = _post(self._api_url, "release_task", payload)
        task_id = resp.get("data", {}).get("task_id")
        if not task_id:
            raise RuntimeError(f"No task_id returned from ACE-Step: {resp}")
        return task_id

    def _poll(self, task_id: str) -> dict:
        while True:
            resp = _post(self._api_url, "query_result", {"task_id_list": [task_id]})
            items = resp.get("data", [])
            if not items:
                log.debug("No result yet — waiting %ds", self._poll_interval)
                time.sleep(self._poll_interval)
                continue

            item = items[0]
            status = item.get("status")

            if status == 1:
                result_list = json.loads(item.get("result", "[]"))
                if not result_list:
                    raise RuntimeError("ACE-Step returned empty result list")
                return result_list[0]
            elif status == 2:
                raise RuntimeError(f"ACE-Step task failed: {item}")
            else:
                log.info("Generating chant… (waiting %ds)", self._poll_interval)
                time.sleep(self._poll_interval)

    def _download(self, result: dict) -> bytes:
        file_url = (
            result.get("file")
            or result.get("audio_url")
            or result.get("url")
            or ""
        )
        if not file_url:
            raise RuntimeError(f"No file URL in ACE-Step result: {list(result.keys())}")

        url = f"{self._api_url}{file_url}" if file_url.startswith("/") else file_url
        log.info("Downloading chant from %s", url[:80])
        with urllib.request.urlopen(url, timeout=120) as r:
            return r.read()


# ── Lyrics builder ────────────────────────────────────────────────────────────

def _build_lyrics(verse: Verse) -> str:
    script = get("ace_step.lyrics_script", "devanagari")

    if script == "transliteration":
        text = re.sub(r"\|\|\d+-\d+\|\|", "", verse.transliteration)  # strip ||1-1||
        text = re.sub(r"\s*\.\s*$", "", text, flags=re.MULTILINE)     # strip trailing .
        text = text.strip()
    else:
        text = re.sub(r"\|\|\d+-\d+\|\|", "", verse.sanskrit)         # strip ||1-2||
        text = re.sub(r"\|", "", text)                                 # strip | separators
        text = text.strip()

    return (
        "[Verse]\n"
        f"{text}\n"
    )


# ── HTTP helpers ──────────────────────────────────────────────────────────────

def _post(base_url: str, endpoint: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/{endpoint}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


# ── Convenience function ──────────────────────────────────────────────────────

def generate_chant(verse: Verse, paths: VersePaths, force: bool = False) -> Path:
    """Top-level helper used by main.py."""
    return AceStepChant().generate(verse, paths, force=force)
