"""
rashifal/pipeline/metadata.py

Generates YouTube title/description/tags/pinned_comment for the day's combined
Rashifal Short, using the rich per-rashi content (career/money/love/health/lucky
color+number/advice) from the second Gemini call — this is where that detail
actually gets used, since the video itself only shows/narrates the short hook line
per rashi.
"""

from __future__ import annotations

import json
import logging
import re
import time

from google import genai
from google.genai import types

from config.loader import get
from pipeline.models import VideoMetadata
from rashifal.pipeline.models import RashifalPaths, RashifalRichContent

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a YouTube content strategist specializing in Hindi devotional and "
    "astrology content for the channel \"Pure Devotion\". Generate metadata that "
    "maximizes reach for a daily Rashifal (horoscope) YouTube Short. Always respond "
    "with valid JSON only. No markdown, no explanation outside JSON."
)

_PROMPT_TEMPLATE = """\
Generate YouTube Short metadata for today's combined Rashifal (all 12 zodiac signs) video.

Date: {date}

Per-rashi details for the description:
{rashi_block}

Generate a JSON object with exactly these keys:

{{
  "title": "Hindi title ending with #Shorts. Under 70 characters total. Format: 'आज का राशिफल | {date} | सभी 12 राशियों का भविष्यफल #Shorts' or similar. Must end with #Shorts.",
  "description": "YouTube description structured as:\\nLine 1-2: Hindi hook encouraging viewers to find their rashi.\\nLine 3: blank\\nThen for EACH of the 12 rashis (in the given order), one line: '{{rashi symbol/name}}: {{one-sentence recap combining the career/money/love/health highlights and advice for that rashi}}'.\\nThen a blank line, a CTA to like/subscribe, then 20+ hashtags including #Rashifal #Horoscope #Astrology #DailyRashifal #Jyotish #Rashi #PureDevotion plus each rashi's Hindi and English name as a hashtag.",
  "tags": ["25-30 tags — Rashifal, Horoscope, DailyHoroscope, Astrology, Jyotish, Rashi, PureDevotion, Shorts, plus each rashi's Hindi/English name, HinduAstrology, VedicAstrology"],
  "pinned_comment": "Pinned comment: 'आज का राशिफल कैसा लगा? अपनी राशि कमेंट में बताएं! 🙏' followed by 20+ hashtags different from the description"
}}

Rules:
- #Shorts MUST be in the title
- Do not use clickbait or false promises
- Description under 500 words total
- Respond with JSON only — no markdown fences"""


def _rashi_block(rich: RashifalRichContent) -> str:
    lines = []
    for d in rich.rashifal:
        lines.append(
            f"- {d.rashi}: career={d.career_business!r} money={d.money!r} "
            f"love/family={d.love_family!r} health={d.health_wellbeing!r} "
            f"lucky_color={d.lucky_color!r} lucky_number={d.lucky_number!r} advice={d.advice!r}"
        )
    return "\n".join(lines)


class MetadataGenerator:
    def __init__(self) -> None:
        api_key = get("gemini.api_key")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set in .env or settings.yaml")
        self._client = genai.Client(api_key=api_key)
        self._model = get("gemini.model", "gemini-2.5-flash")

    def generate(
        self, date: str, rich: RashifalRichContent, paths: RashifalPaths, force: bool = False
    ) -> VideoMetadata:
        if not force and paths.metadata_json.exists():
            log.info("Cache hit — metadata.json for %s", date)
            return VideoMetadata(**json.loads(paths.metadata_json.read_text(encoding="utf-8")))

        prompt = _PROMPT_TEMPLATE.format(date=date, rashi_block=_rashi_block(rich))
        raw = self._call_with_retry(prompt)
        meta = _parse(raw)

        paths.ensure()
        paths.metadata_json.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        log.info("Saved metadata.json for %s", date)
        return meta

    def _call_with_retry(self, prompt: str, retries: int = 3) -> str:
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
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
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    data = json.loads(text)
    return VideoMetadata(
        title=data["title"],
        description=data["description"],
        tags=data.get("tags", []),
        category_id=get("rashifal.youtube.category_id", get("youtube.category_id", "22")),
        pinned_comment=data.get("pinned_comment", ""),
    )


def generate_metadata(
    date: str, rich: RashifalRichContent, paths: RashifalPaths, force: bool = False
) -> VideoMetadata:
    return MetadataGenerator().generate(date, rich, paths, force=force)
