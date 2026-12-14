"""
bhajan/pipeline/llm.py

Calls OpenAI GPT-4o to generate all content for one bhajan:
  - 10 landscape scene image prompts
  - YouTube title, description, tags, pinned comment for the main video
  - 3 Short clip hook lines + titles (one per clip: intro / chorus / outro)

Results cached as metadata.json inside bhajan/generated/{name}/.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

from openai import OpenAI

from config.loader import get
from bhajan.pipeline.models import BhajanGeneratedContent, BhajanMeta, BhajanPaths, ScenePlan
from pipeline.composer.ffmpeg import _probe_duration

log = logging.getLogger(__name__)


def _plan_scene_counts(paths: BhajanPaths) -> tuple[int, int]:
    """Duration-driven scene count + how many should be Pexels stock."""
    seconds_per = get("bhajan.scenes.seconds_per_scene", 22)
    lo = get("bhajan.scenes.min_scenes", 3)
    hi = get("bhajan.scenes.max_scenes", 15)

    total = _probe_duration(paths.audio) if paths.audio.exists() else 0
    scene_count = max(lo, min(hi, round(total / seconds_per))) if total > 0 else lo

    # Stock scenes only make sense when a Pexels key is configured
    stock_count = 0
    if get("bhajan.pexels.api_key"):
        stock_count = round(scene_count * float(get("bhajan.scenes.stock_ratio", 0.4)))
        stock_count = min(stock_count, scene_count - 2)  # first + last stay "generate"
        stock_count = max(stock_count, 0)
    return scene_count, stock_count

_SYSTEM_PROMPT = (
    "You are a YouTube content strategist specializing in Indian devotional and bhajan content. "
    "Generate metadata for bhajan (devotional song) videos targeting Hindi-speaking audiences on YouTube. "
    "Always respond with valid JSON only. No markdown, no explanation outside JSON."
)

_PROMPT_TEMPLATE = """\
Generate content for a Bhajan YouTube video.

Bhajan: {title}
Deity: {deity}
Mood: {mood}
Language: {language}
Lyrics excerpt (may be empty): {lyrics}

Generate a JSON object with EXACTLY these keys:

{{
  "video_title": "Title for the main YouTube video (NOT a Short). Under 80 chars. \
Format examples: '{title} | {deity} Bhajan | Full Audio', 'सम्पूर्ण {title} | {deity} भक्ति गीत'. \
Do NOT include #Shorts.",

  "video_description": "Full YouTube description. Structure:\\n\
Line 1-2: Devotional hook in Hindi (2 lines, makes the devotee want to listen).\\n\
Line 3: blank\\n\
Line 4: 'भजन: {title}'\\n\
Line 5: 'देवता: {deity}'\\n\
Line 6: blank\\n\
Lines 7-12: First few lines of lyrics in Hindi (use provided lyrics if available, else write typical devotional verses for this deity).\\n\
Line 13: blank\\n\
Line 14: 'सुनें और भक्ति में लीन हो जाएं 🙏'\\n\
Line 15: blank\\n\
Line 16: 'Like करें ❤️ | Subscribe करें 🔔 | Bell icon दबाएं'\\n\
Line 17: blank\\n\
Line 18: 20+ hashtags: #{deity}, #Bhajan, #HinduDevotion, #BhaktiSangeet, #{deity}Bhajan, #Devotional, #Spiritual, #Hindi, #Kirtan, #Aarti etc.",

  "video_tags": ["25-30 tags — deity name in Hindi and English, bhajan name, \
Bhajan, Devotional, BhaktiSangeet, HinduDevotion, Spiritual, Kirtan, Aarti, Mantra, \
BhaktiMusic, IndianDevotional, HinduGod, SanatanDharma, God{deity}"],

  "video_pinned_comment": "Pinned comment: 'जय {deity}! 🙏 इस भजन को सुनकर कैसा लगा? Comment में बताएं।\\n' \
followed by 25-30 additional hashtags (different from description hashtags)",

  "short_hooks": [
    "Hook for the Short (peak/chorus clip) — 1 powerful Hindi sentence, max 12 words, \
creates curiosity or devotion. E.g. 'जो भी यह भजन सुनता है...' or 'भगवान {deity} का यह भजन...'"
  ],

  "short_titles": [
    "YouTube Short title — under 60 chars, ends with #Shorts. \
E.g. '{title} - सर्वश्रेष्ठ क्षण | {deity} #Shorts'"
  ],

  "scenes": [
    {{"type": "generate", "prompt": "ultra-detailed cinematic English image prompt for a LANDSCAPE (1920x1080) scene"}},
    {{"type": "stock", "query": "2-4 word English stock footage search"}}
  ]
}}

Scene plan rules — this is a SEQUENCED visual storyboard for the video:
- EXACTLY {scene_count} scenes, in narrative order following the arc of the lyrics \
(the video shows scene 1 first, scene {scene_count} last).
- EXACTLY {stock_count} scenes of type "stock"; all others type "generate".
- The FIRST and LAST scene must be type "generate" (deity scenes anchor the video).
- "generate" prompts: a specific divine or mythological moment featuring {deity} tied to \
that point in the lyrics — not a generic pose but a vivid scene. Include: atmospheric details \
(time of day, lighting — golden hour rays, moonlit glow, dawn mist, divine radiance); rich color \
palette (saffron, deep indigo, molten gold, jewel tones); style fusion — Raja Ravi Varma realism \
meets Tanjore gold-leaf art meets cinematic lighting; compositional specifics (foreground, \
mid-ground, background); sensory texture (silks, flowers, incense smoke, sacred rivers); \
mood of {mood}. End each with: 8K, ultra-detailed, no text or letters, no watermarks.
- "stock" queries: generic devotional ambience ONLY that real stock footage will have — \
e.g. 'ganga aarti flames', 'temple bells', 'diya oil lamps', 'himalaya sunrise', 'incense smoke', \
'marigold flowers', 'flowing river dawn'. NEVER deity figures, statues, or specific gods \
(stock results for those are unreliable). 2-4 English words each.
- Use stock scenes as atmospheric transitions BETWEEN generated deity scenes, not clustered together.

Other rules:
- short_hooks: in Hindi, emotionally resonant, short
- short_titles: end with #Shorts, under 60 chars each
- Respond with JSON only — no markdown fences"""


class BhajanLLM:
    def __init__(self) -> None:
        api_key = get("bhajan.openai.api_key")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not set. Add it to .env:\n  OPENAI_API_KEY=sk-..."
            )
        self._client = OpenAI(api_key=api_key)
        self._model  = get("bhajan.openai.llm_model", "gpt-4o")

    def generate(
        self,
        meta: BhajanMeta,
        paths: BhajanPaths,
        force: bool = False,
    ) -> BhajanGeneratedContent:
        if not force and paths.metadata_json.exists():
            log.info("Cache hit — metadata.json for %s", meta.name)
            data = json.loads(paths.metadata_json.read_text(encoding="utf-8"))
            return BhajanGeneratedContent(**data)

        scene_count, stock_count = _plan_scene_counts(paths)
        log.info(
            "Calling %s for bhajan: %s (%d scenes, %d stock)",
            self._model, meta.name, scene_count, stock_count,
        )
        prompt = _PROMPT_TEMPLATE.format(
            title=meta.title or meta.name.replace("_", " ").title(),
            deity=meta.deity or "not specified — infer the deity's name from the title and lyrics",
            mood=meta.mood,
            language=meta.language,
            lyrics=meta.lyrics[:600] if meta.lyrics else "Not provided",
            scene_count=scene_count,
            stock_count=stock_count,
        )
        raw = self._call_with_retry(prompt)
        content = _parse(raw, meta.name)
        paths.ensure()
        paths.metadata_json.write_text(content.model_dump_json(indent=2), encoding="utf-8")
        log.info("Saved metadata.json for %s", meta.name)
        return content

    def _call_with_retry(self, prompt: str, retries: int = 3) -> str:
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user",   "content": prompt},
                    ],
                    temperature=0.7,
                )
                return response.choices[0].message.content
            except Exception as exc:
                last_error = exc
                wait = 2 ** attempt
                log.warning(
                    "OpenAI attempt %d/%d failed: %s — retrying in %ds",
                    attempt, retries, exc, wait,
                )
                time.sleep(wait)
        raise RuntimeError("OpenAI LLM failed after all retries") from last_error


def _parse(raw: str, name: str) -> BhajanGeneratedContent:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        log.error(
            "JSON parse failed for %s at char %d. Raw (%d chars):\n%s",
            name, exc.pos, len(text), text[:500],
        )
        raise

    scenes = [
        ScenePlan(
            type=s.get("type", "generate"),
            prompt=s.get("prompt", ""),
            query=s.get("query", ""),
        )
        for s in data.get("scenes", [])
        if isinstance(s, dict)
    ]
    # scene_prompts kept in sync for legacy callers / old caches
    scene_prompts = data.get("scene_prompts") or [
        s.prompt for s in scenes if s.type == "generate" and s.prompt
    ]

    return BhajanGeneratedContent(
        name=name,
        video_title=data["video_title"],
        video_description=data["video_description"],
        video_tags=data.get("video_tags", []),
        video_pinned_comment=data.get("video_pinned_comment", ""),
        short_hooks=data.get("short_hooks", []),
        short_titles=data.get("short_titles", []),
        scene_prompts=scene_prompts,
        scenes=scenes,
    )


def generate_bhajan_content(
    meta: BhajanMeta,
    paths: BhajanPaths,
    force: bool = False,
) -> BhajanGeneratedContent:
    return BhajanLLM().generate(meta, paths, force=force)
