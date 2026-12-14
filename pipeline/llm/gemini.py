"""
pipeline/llm/gemini.py

Calls Gemini 2.5 Flash to generate per-verse content:
  - Hindi meaning (2-3 sentences)
  - Hindi narration script (15-20s of spoken audio)
  - Life lesson (1-2 sentences, Hindi)
  - 5 scene image prompts (English, for image generation)

Results are cached as content.json inside the verse's generated folder.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import google.generativeai as genai

from config.loader import get
from pipeline.models import GeneratedContent, ScenePrompt, Verse, VersePaths

log = logging.getLogger(__name__)

# ── Prompt template ───────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an expert in Bhagavad Gita, Sanskrit, and Hindi spiritual discourse.
Your task is to generate content for a YouTube Short video about a specific Bhagavad Gita verse.
Always respond with valid JSON only. No markdown, no explanation outside JSON."""

_USER_PROMPT_TEMPLATE = """Generate content for Bhagavad Gita Chapter {chapter}, Verse {verse}.

Sanskrit verse:
{sanskrit}

Transliteration:
{transliteration}

English meaning:
{english}

Generate a JSON object with exactly these keys:

{{
  "hook_line": "One single punchy Hindi sentence (max 12 words) that creates curiosity or emotion about this verse. This is shown on screen for the first 2 seconds of the Short before any other content. Use one of these formats: (1) curiosity — 'क्या आप जानते हैं [surprising fact from this verse]?', (2) emotional — '[character] ने जो कहा वो सुनकर [emotion]...', (3) bold truth — '[core message] — यही है जीवन का सत्य'. Must make the viewer want to keep watching.",
  "hindi_meaning": "2-3 sentences in Hindi explaining what this verse means. Use simple, clear Hindi that anyone can understand. Start with the core message.",
  "narration_script": "A 15-20 second Hindi narration script (about 50-70 words). Written in a warm, storytelling style as if a wise guru is speaking to a devotee. Should flow naturally when spoken aloud.",
  "life_lesson": "1-2 sentences in Hindi giving a practical lesson from this verse that applies to modern daily life.",
  "scene_prompts": [
    "Scene 1: <detailed English image prompt for an Indian epic art scene related to this verse, 1080x1920 portrait, no text>",
    "Scene 2: <detailed English image prompt>",
    "Scene 3: <detailed English image prompt>",
    "Scene 4: <detailed English image prompt>",
    "Scene 5: <detailed English image prompt>"
  ]
}}

Rules for scene_prompts:
- Each prompt must describe a specific visual scene related to the verse content
- Style: Indian epic art, Rajput miniature influence, Tanjore influence, jewel tones, cinematic lighting
- Include: specific characters, setting, mood, colors
- Always end each prompt with: no text or letters in the image
- Vary the scenes: wide shots, close-ups, emotional moments, divine imagery
- Portrait orientation (1080x1920)

Respond with JSON only."""


# ── Main client class ─────────────────────────────────────────────────────────

class GeminiLLM:
    def __init__(self) -> None:
        api_key = get("gemini.api_key")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not set. Add it to .env or config/settings.yaml"
            )
        genai.configure(api_key=api_key)
        self._model = genai.GenerativeModel(
            model_name=get("gemini.model", "gemini-2.5-flash"),
            system_instruction=_SYSTEM_PROMPT,
        )
        self._temperature = get("gemini.temperature", 0.7)
        self._max_tokens = get("gemini.max_output_tokens", 8192)

    def generate(self, verse: Verse, paths: VersePaths, force: bool = False) -> GeneratedContent:
        """Generate content for a verse. Returns cached result if content.json exists."""
        if not force and paths.content_json.exists():
            log.info("Cache hit — loading content.json for %s", verse.id)
            return _load_cached(paths.content_json, verse)

        log.info("Calling Gemini for %s (Ch%d V%d)", verse.id, verse.chapter, verse.verse)
        raw = self._call_with_retry(verse)
        content = _parse_response(raw, verse)

        paths.ensure()
        paths.content_json.write_text(
            content.model_dump_json(indent=2), encoding="utf-8"
        )
        log.info("Saved content.json for %s", verse.id)
        return content

    def _call_with_retry(self, verse: Verse, retries: int = 3) -> str:
        prompt = _USER_PROMPT_TEMPLATE.format(
            chapter=verse.chapter,
            verse=verse.verse,
            sanskrit=verse.sanskrit,
            transliteration=verse.transliteration,
            english=verse.english or "Not available",
        )
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                response = self._model.generate_content(
                    prompt,
                    generation_config=genai.GenerationConfig(
                        temperature=self._temperature,
                        # No max_output_tokens — let the model finish the JSON naturally.
                        # No response_mime_type="application/json" — JSON mode competes
                        # with Gemini 2.5 Flash's thinking tokens and cuts output short.
                        # The system prompt already enforces JSON-only output.
                    ),
                )
                return response.text
            except Exception as exc:
                last_error = exc
                wait = 2 ** attempt
                log.warning("Gemini attempt %d/%d failed: %s — retrying in %ds", attempt, retries, exc, wait)
                time.sleep(wait)
        raise RuntimeError(f"Gemini failed after {retries} attempts") from last_error


# ── Parsing helpers ───────────────────────────────────────────────────────────

def _parse_response(raw: str, verse: Verse) -> GeneratedContent:
    # Strip markdown code fences if Gemini wraps in ```json ... ```
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        log.error(
            "JSON parse failed for %s at char %d. Raw response (%d chars):\n%s",
            verse.id, exc.pos, len(text), text[:500],
        )
        raise

    scene_prompts = [
        ScenePrompt(index=i + 1, description=desc)
        for i, desc in enumerate(data.get("scene_prompts", []))
    ]

    return GeneratedContent(
        chapter=verse.chapter,
        verse=verse.verse,
        hook_line=data.get("hook_line", ""),
        hindi_meaning=data["hindi_meaning"],
        narration_script=data["narration_script"],
        life_lesson=data["life_lesson"],
        scene_prompts=scene_prompts,
    )


def _load_cached(json_path: Path, verse: Verse) -> GeneratedContent:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    return GeneratedContent(**data)


# ── Convenience function ──────────────────────────────────────────────────────

def generate_verse_content(verse: Verse, paths: VersePaths, force: bool = False) -> GeneratedContent:
    """Top-level helper used by main.py."""
    client = GeminiLLM()
    return client.generate(verse, paths, force=force)
