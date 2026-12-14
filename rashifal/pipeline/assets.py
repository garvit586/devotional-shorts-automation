"""
rashifal/pipeline/assets.py

One-off step (not part of the daily pipeline): generates a pool of 5 zodiac-art
images per rashi (60 images total), reused every day thereafter. Re-running is
idempotent — existing files are skipped unless --force.

Reuses AzureOpenAIBackend from pipeline/image/generator.py verbatim (it's already
a generic prompt -> image bytes backend).
"""

from __future__ import annotations

import logging
import time

from config.loader import get
from pipeline.image.generator import AzureOpenAIBackend
from rashifal.pipeline.data import load_rashis
from rashifal.pipeline.models import RashifalPaths

log = logging.getLogger(__name__)

_STYLE_SUFFIX = get(
    "rashifal.image.style_suffix",
    "vedic astrology art, zodiac symbol, cosmic starry background, "
    "Indian miniature painting influence, jewel tones, mystical, "
    "no text or letters in the image",
)


def _prompt_for(rashi_name_english: str, symbol: str, variant: int) -> str:
    variants = [
        "wide symbolic composition, glowing celestial background",
        "close-up devotional portrait style, divine light rays",
        "cosmic starfield backdrop, constellation lines forming the symbol",
        "temple-art influenced scene evoking the sign's element and mood",
        "night-sky composition with the zodiac symbol as a radiant emblem",
    ]
    variant_hint = variants[(variant - 1) % len(variants)]
    return (
        f"Vedic zodiac symbol art for {rashi_name_english} ({symbol}), {variant_hint}, "
        f"{_STYLE_SUFFIX}"
    )


def build_rashi_assets(force: bool = False) -> dict[str, list]:
    paths = RashifalPaths(date="_assets")  # date unused — assets are not date-scoped
    n_per_rashi = get("rashifal.image.images_per_rashi", 5)
    rate_limit_wait = get("rashifal.image.rate_limit_wait", 7)

    backend = AzureOpenAIBackend()
    saved: dict[str, list] = {}

    rashis = load_rashis()
    for rashi in rashis:
        saved[rashi.key] = []
        for i in range(1, n_per_rashi + 1):
            out_path = paths.rashi_asset(rashi.key, i)

            if not force and out_path.exists():
                log.info("Cache hit — %s image %d/%d exists", rashi.key, i, n_per_rashi)
                saved[rashi.key].append(out_path)
                continue

            out_path.parent.mkdir(parents=True, exist_ok=True)
            prompt = _prompt_for(rashi.name_english, rashi.symbol, i)
            log.info("Generating %s image %d/%d…", rashi.key, i, n_per_rashi)
            img_bytes = backend.generate(prompt)
            out_path.write_bytes(img_bytes)
            log.info("Saved %s (%d KB)", out_path.name, len(img_bytes) // 1024)
            saved[rashi.key].append(out_path)

            time.sleep(rate_limit_wait)

    return saved
