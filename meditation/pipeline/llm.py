from __future__ import annotations

import json
import logging

from config.loader import get
from meditation.pipeline.models import MeditationMeta, MeditationPaths

log = logging.getLogger(__name__)

_PROMPT = """\
You are writing YouTube metadata for a healing music channel.

Track details:
  Title hint : {title}
  Style      : {style}
  Mood       : {mood}
  Frequency  : {hz}
  Duration   : {duration} hours
  Tags hint  : {tags}

Return a JSON object with these exact keys:
{{
  "title"          : "YouTube title (max 90 chars). Include frequency (e.g. 432Hz) if applicable, raga/instrument name, and benefit (e.g. Stress Relief, Deep Sleep, Morning Calm). Add | at end with channel-style suffix.",
  "description"    : "YouTube description (250-350 words). First paragraph: what this music is and its benefits. Second: the raga/instrument details and how it was created. Third: listening tips (headphones, quiet space, morning/night). End with a call to subscribe and turn on notifications. Write in a warm, spiritual tone. Mix Hindi words naturally (like 'Shanti', 'Ananda', 'Sukoon').",
  "tags"           : ["list", "of", "15-20", "SEO", "tags"],
  "pinned_comment" : "One warm comment to pin (50-80 chars). Hindi or mixed. E.g. 'Suno aur sukoon pao 🙏 Like share karen'"
}}

Return only the JSON object, no markdown.
"""


def generate_metadata(
    meta: MeditationMeta, paths: MeditationPaths, force: bool = False
) -> dict:
    if not force and paths.metadata_json.exists():
        data = json.loads(paths.metadata_json.read_text(encoding="utf-8"))
        log.info("Cache hit — metadata for %s", meta.name)
        return data

    try:
        import google.generativeai as genai
    except ImportError:
        raise ImportError("pip install google-generativeai")

    genai.configure(api_key=get("gemini.api_key", ""))
    model = genai.GenerativeModel(get("gemini.model", "gemini-2.5-flash"))

    hz_str = f"{int(meta.target_hz)}Hz" if meta.target_hz else "standard tuning"
    prompt = _PROMPT.format(
        title=meta.title or meta.name,
        style=meta.style,
        mood=meta.mood,
        hz=hz_str,
        duration=meta.duration_hours,
        tags=", ".join(meta.tags) if meta.tags else "healing music meditation",
    )

    log.info("Generating metadata for %s via Gemini…", meta.name)
    response = model.generate_content(
        prompt,
        generation_config={
            "temperature": 0.7,
            "max_output_tokens": get("gemini.max_output_tokens", 8192),
        },
    )
    text = response.text.strip()

    # Strip markdown fences if present
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 3:
            text = parts[1]
            if text.startswith("json"):
                text = text[4:]
        text = text.strip()

    # Find JSON object boundaries (handles leading/trailing stray text)
    start = text.find("{")
    end = text.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError(
            f"No JSON object in Gemini response (response may have been cut off).\n"
            f"First 300 chars: {text[:300]}"
        )
    json_str = text[start:end]

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Gemini returned invalid JSON: {exc}\nExtracted: {json_str[:300]}"
        ) from exc

    paths.ensure()
    paths.metadata_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Metadata saved: %s", paths.metadata_json)
    return data
