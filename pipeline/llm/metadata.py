"""
pipeline/llm/metadata.py

Generates YouTube Short metadata (title, description, tags) using Gemini.
Works for both Bhagavad Gita verses and standalone mantra shorts.

Results cached as metadata.json in the verse's generated folder.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

from google import genai
from google.genai import types

from config.loader import get
from pipeline.models import GeneratedContent, Verse, VersePaths, VideoMetadata

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a YouTube content strategist specializing in Indian spiritual and devotional content.
Generate compelling YouTube Short metadata that maximizes reach for Hindu devotional audiences.
Always respond with valid JSON only. No markdown, no explanation outside JSON."""

_VERSE_PROMPT = """Generate YouTube Short metadata for a Bhagavad Gita verse video.

Chapter {chapter}, Verse {verse}
Sanskrit: {sanskrit}
Hindi meaning: {hindi_meaning}
Narration: {narration_script}

Generate a JSON object with exactly these keys:

{{
  "title": "Hindi title ending with #Shorts. Under 70 characters total. Use one of these proven formats that get high CTR on Indian devotional content: (1) curiosity gap — 'जब [character] ने यह सुना... | Gita {chapter}.{verse} #Shorts', (2) bold truth — '[core message in 4-5 Hindi words] | भगवद्गीता #Shorts', (3) question — 'क्या [relevant question]? | Gita {chapter}.{verse} #Shorts'. Pick the format that best fits this verse's emotion.",
  "description": "YouTube description structured as follows (write in Hindi-English mix):\\nLine 1-2: Emotional hook in Hindi that makes the reader stop scrolling.\\nLine 3: blank line\\nLine 4: 'श्लोक {chapter}.{verse}:'\\nLines 5-7: Sanskrit verse text (exact copy)\\nLine 8: blank line\\nLine 9: 'अर्थ:' followed by 2-3 sentence Hindi meaning\\nLine 10: blank line\\nLines 11-15: '💡 इस श्लोक से सीखें:' followed by 3-4 practical bullet points (use • or emoji)\\nLine 16: blank line\\nLine 17: Call to action — 'अगर यह श्लोक आपके दिल को छू गया तो Like करें ❤️ और Channel को Subscribe करें 🔔'\\nLine 18: blank line\\nLine 19: Hashtags — at least 20, include #BhagavadGita #Gita #Shorts #Krishna #Mahabharata #SanatanDharma #Motivation #Sanskrit #HinduDharma #Spiritual #GitaGyan #KrishnaQuotes #BhagavadGitaQuotes #Arjun #Vedic",
  "tags": ["20-30 tags mixing Hindi transliteration and English — include: BhagavadGita, Gita, Krishna, Arjun, Mahabharata, Sanskrit, SanatanDharma, HinduDharma, Motivation, Spiritual, Shorts, GitaVerse, BhagavadGitaInHindi, KrishnaQuotes, VedicWisdom, chapter{chapter}verse{verse}, Gita{chapter}{verse}"],
  "pinned_comment": "First pinned comment text with 25-30 hashtags for maximum discoverability — different hashtags from description, more specific ones like #GitaChapter{chapter} #Verse{verse} #DailyGita #GitaShlok etc."
}}

Rules:
- #Shorts MUST be in the title (YouTube needs this to index as a Short)
- Title must be under 70 characters including #Shorts
- Do not use clickbait or false promises
- Keep description under 450 words total

Respond with JSON only."""

_MANTRA_PROMPT = """Generate YouTube Short metadata for a Hindu mantra/shloka video.

Topic/Deity: {topic}
Mantra Text: {text}
Narration/Meaning: {narration}

Generate a JSON object with exactly these keys:

{{
  "title": "Devotional title ending with #Shorts. Under 70 characters. Use one of these formats: (1) '[Deity name] [mantra name] | [benefit in Hindi] #Shorts', (2) 'जो रोज यह मंत्र पढ़े... | [Deity] #Shorts', (3) '[powerful claim about mantra] | #Shorts'. Must end with #Shorts.",
  "description": "YouTube description structured as follows:\\nLine 1-2: Emotional/devotional hook in Hindi.\\nLine 3: blank\\nLine 4: 'मंत्र:'\\nLines 5-7: Mantra text (exact)\\nLine 8: blank\\nLine 9: 'अर्थ:' followed by Hindi meaning (2-3 sentences)\\nLine 10: blank\\nLine 11: 'लाभ / Benefits:' followed by 3-4 bullet points in Hindi\\nLine 12: blank\\nLine 13: 'जाप विधि:' — best time/method to chant (if applicable)\\nLine 14: blank\\nLine 15: CTA — 'मंत्र अच्छा लगे तो Like करें ❤️ और Channel Subscribe करें 🔔'\\nLine 16: blank\\nLine 17: 20+ hashtags",
  "tags": ["25-30 tags — include the deity name, mantra name, benefit keywords, Sanskrit, Hindu, Devotional, Shorts, Bhajan, Aarti, Mantra, Chanting, Spiritual"],
  "pinned_comment": "Pinned comment with 25-30 different hashtags for discoverability"
}}

Respond with JSON only."""


class MetadataGenerator:
    def __init__(self) -> None:
        api_key = get("gemini.api_key")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set in .env or settings.yaml")
        self._client = genai.Client(api_key=api_key)
        self._model_name = get("gemini.model", "gemini-2.5-flash")

    def for_verse(
        self, verse: Verse, content: GeneratedContent, paths: VersePaths, force: bool = False
    ) -> VideoMetadata:
        cache = paths.base_dir / "metadata.json"
        if not force and cache.exists():
            log.info("Cache hit — loading metadata.json for %s", verse.id)
            return VideoMetadata(**json.loads(cache.read_text(encoding="utf-8")))

        prompt = _VERSE_PROMPT.format(
            chapter=verse.chapter,
            verse=verse.verse,
            sanskrit=verse.sanskrit,
            hindi_meaning=content.hindi_meaning,
            narration_script=content.narration_script,
        )
        raw = self._call(prompt)
        meta = _parse(raw)
        paths.ensure()
        cache.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        log.info("Saved metadata.json for %s", verse.id)
        return meta

    def for_mantra(self, text: str, narration: str, topic: str) -> VideoMetadata:
        prompt = _MANTRA_PROMPT.format(text=text, narration=narration, topic=topic)
        return _parse(self._call(prompt))

    def _call(self, prompt: str, retries: int = 3) -> str:
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=_SYSTEM_PROMPT,
                        temperature=0.7,
                    ),
                )
                return response.text
            except Exception as exc:
                last_error = exc
                wait = 2 ** attempt
                log.warning("Gemini attempt %d/%d failed: %s — retrying in %ds", attempt, retries, exc, wait)
                time.sleep(wait)
        raise RuntimeError("Gemini metadata generation failed") from last_error


def _parse(raw: str) -> VideoMetadata:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Remove control characters that break JSON parsing (keep \n \r \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    data = json.loads(text)
    return VideoMetadata(
        title=data["title"],
        description=data["description"],
        tags=data.get("tags", []),
        category_id=get("youtube.category_id", "22"),
        pinned_comment=data.get("pinned_comment", ""),
    )


# ── Convenience functions ─────────────────────────────────────────────────────

def generate_verse_metadata(
    verse: Verse, content: GeneratedContent, paths: VersePaths, force: bool = False
) -> VideoMetadata:
    return MetadataGenerator().for_verse(verse, content, paths, force=force)


def generate_mantra_metadata(text: str, narration: str, topic: str) -> VideoMetadata:
    return MetadataGenerator().for_mantra(text, narration, topic)
