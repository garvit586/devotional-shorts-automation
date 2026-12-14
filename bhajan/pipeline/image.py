"""
bhajan/pipeline/image.py

Generates landscape scene images for the bhajan video using OpenAI DALL-E 3.
Direct OpenAI API — only OPENAI_API_KEY needed, no Azure base URL.

Output: bhajan/generated/{name}/scene_01.png  (landscape 1792×1024)
"""

from __future__ import annotations

import base64
import logging
import time
import urllib.request
from pathlib import Path

from openai import OpenAI

from config.loader import get
from bhajan.pipeline.models import BhajanGeneratedContent, BhajanMeta, BhajanPaths

log = logging.getLogger(__name__)

_STYLE_SUFFIX = (
    "Indian classical devotional art, temple art style, jewel tones, "
    "cinematic lighting, divine atmosphere, no text or letters in the image"
)


def generate_images(
    meta: BhajanMeta,
    content: BhajanGeneratedContent,
    paths: BhajanPaths,
    force: bool = False,
) -> list[Path]:
    api_key = get("bhajan.openai.api_key")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set. Add it to .env:\n  OPENAI_API_KEY=sk-...")

    client    = OpenAI(api_key=api_key)
    model     = get("bhajan.openai.image_model",   "dall-e-3")
    size      = get("bhajan.openai.image_size",    "1792x1024")
    quality   = get("bhajan.openai.image_quality", "standard")
    rate_wait = get("bhajan.image.rate_limit_wait", 7)

    # Scene-plan mode: generate at each "generate" scene's sequence index so the
    # composer can interleave with stock scenes. Legacy mode (old caches with no
    # scene plan): first images_per_video prompts at indices 1..n.
    if content.scenes:
        jobs = [
            (i, s.prompt)
            for i, s in enumerate(content.scenes, start=1)
            if s.type == "generate" and s.prompt
        ]
    else:
        n = get("bhajan.image.images_per_video", 1)
        jobs = list(enumerate(content.scene_prompts[:n], start=1))

    saved: list[Path] = []
    total = len(jobs)

    for done, (i, prompt_text) in enumerate(jobs, start=1):
        out = paths.scene_image(i)

        if not force and out.exists():
            log.info("Cache hit — scene %d for %s", i, meta.name)
            saved.append(out)
            continue

        full_prompt = prompt_text.strip()
        if "no text" not in full_prompt.lower():
            full_prompt = f"{full_prompt}, {_STYLE_SUFFIX}"

        log.info("Generating image %d/%d (scene %d) for %s…", done, total, i, meta.name)
        img_bytes = _generate_with_retry(client, model, full_prompt, size, quality)
        out.write_bytes(img_bytes)
        log.info("Saved scene %d: %s (%d KB)", i, out.name, len(img_bytes) // 1024)
        saved.append(out)

        if done < total:
            log.debug("Rate-limit pause %ds", rate_wait)
            time.sleep(rate_wait)

    return saved


def _generate_with_retry(
    client: OpenAI,
    model: str,
    prompt: str,
    size: str,
    quality: str,
    retries: int = 3,
) -> bytes:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = client.images.generate(
                model=model,
                prompt=prompt,
                size=size,        # type: ignore[arg-type]
                quality=quality,  # type: ignore[arg-type]
                n=1,
            )
            item = response.data[0]
            # gpt-image-1 returns b64_json; dall-e-3 returns a URL
            if item.b64_json:
                return base64.b64decode(item.b64_json)
            with urllib.request.urlopen(item.url, timeout=60) as r:
                return r.read()
        except Exception as exc:
            last_error = exc
            wait = 15 * attempt
            log.warning(
                "DALL-E attempt %d/%d failed: %s — retrying in %ds",
                attempt, retries, exc, wait,
            )
            time.sleep(wait)
    raise RuntimeError("DALL-E image generation failed after all retries") from last_error
