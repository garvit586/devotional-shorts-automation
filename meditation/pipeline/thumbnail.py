"""
meditation/pipeline/thumbnail.py

YouTube thumbnail: Indian spiritual art illustration + text overlay.

Steps:
  1. Generate illustration via OpenAI gpt-image-2 (requires OPENAI_API_KEY)
  2. Composite title / subtitle / badge text using PIL
  3. Output: meditation/generated/<name>/thumbnail.jpg (1280×720)

Falls back to stock visual if AI generation is unavailable.
"""
from __future__ import annotations

import base64
import logging
import textwrap
import urllib.request
from pathlib import Path
from typing import Optional

from config.loader import get
from meditation.pipeline.models import MeditationMeta, MeditationPaths

log = logging.getLogger(__name__)

_W, _H = 1280, 720

_INDIAN_KEYWORDS = {
    "flute", "bansuri", "sitar", "veena", "tabla", "sarod", "santoor",
    "raag", "raga", "bhajan", "aarti", "mantra", "krishna", "radha",
    "shiva", "devi", "durga", "ganesh", "hanuman", "bhairavi", "tansen",
    "devotional", "classical indian", "indian classical",
    "singing bowl", "bowl", "tibetan",
}

_INSTRUMENT_MAP: dict[str, str] = {
    "flute":      "Indian classical musician playing bansuri bamboo flute, seated cross-legged on river bank",
    "bamboo":     "Indian classical musician playing bansuri bamboo flute, seated cross-legged on river bank",
    "bansuri":    "Indian classical musician playing bansuri bamboo flute, seated cross-legged on river bank",
    "sitar":      "Indian sitarist playing sitar in a garden near ancient temple",
    "veena":      "Indian woman playing Saraswati veena, classical devotional pose",
    "bowl":       "Tibetan singing bowls and crystal bowls arranged on lotus leaves, peaceful altar",
    "singing":    "Tibetan singing bowls and crystal bowls arranged beautifully, soft candlelight",
    "tabla":      "Indian tabla player in classical devotional setting with incense",
    "piano":      "grand piano in a lush garden with soft golden light streaming through trees",
    "krishna":    "Lord Krishna playing flute surrounded by peacocks and lotus flowers in Vrindavan",
    "bhairavi":   "Indian woman in white saree playing bansuri flute at dawn with peacocks",
    "raag":       "Indian classical sitarist playing raga at sunrise near a temple",
}

_NATURE_KEYWORDS = {
    "night":     "moonlit {scene}, fireflies glowing, soft starry sky, silver moonlight on water",
    "morning":   "misty {scene} at golden sunrise, soft rays of light through trees, dew drops",
    "forest":    "enchanted ancient forest with tall trees, soft filtered sunlight, moss and ferns",
    "rain":      "peaceful rain falling on a still lake, gentle ripples, misty mountains beyond",
    "river":     "crystal clear mountain river flowing over smooth stones, lush green banks",
    "ocean":     "calm ocean at dusk, gentle waves, pastel pink and orange horizon",
    "mountain":  "majestic mountain peaks at dawn, misty valleys, golden light on snow caps",
    "stars":     "vast starry night sky reflected in a still lake, Milky Way, soft blue light",
    "sleep":     "tranquil moonlit landscape, soft clouds, sleeping nature, deep peaceful night",
    "dream":     "dreamlike misty landscape with soft pastel colors, floating lights, magical atmosphere",
}


def _is_indian_classical(meta: MeditationMeta) -> bool:
    combined = (meta.style + " " + meta.name + " " + meta.title).lower()
    return any(kw in combined for kw in _INDIAN_KEYWORDS)


def _build_nature_prompt(meta: MeditationMeta) -> str:
    """Build a cinematic nature landscape prompt from the track's search_query and mood."""
    base_scene = meta.search_query or f"{meta.mood} {meta.style} peaceful landscape"
    combined = (meta.name + " " + base_scene + " " + meta.mood).lower()

    # Find the most relevant nature atmosphere
    atmosphere = ""
    for kw, template in _NATURE_KEYWORDS.items():
        if kw in combined:
            atmosphere = template.format(scene=base_scene)
            break
    if not atmosphere:
        atmosphere = f"serene {base_scene}"

    hz_note = f", {int(meta.target_hz)} Hz healing frequency vibes" if meta.target_hz else ""
    return (
        f"Cinematic photorealistic landscape photography. {atmosphere}{hz_note}. "
        "Ultra-detailed, magical atmosphere, professional nature photography. "
        "Soft dreamy lighting, rich colors, visually stunning and immersive. "
        "No text, no words, no people, no letters anywhere in the image. "
        "Wide 16:9 landscape format."
    )


def _build_indian_prompt(meta: MeditationMeta) -> str:
    """Build an Indian spiritual art prompt for classical music tracks."""
    combined = (meta.style + " " + meta.name).lower()
    instrument = "Indian classical musician playing bansuri bamboo flute, seated peacefully by a lotus pond"
    for kw, desc in _INSTRUMENT_MAP.items():
        if kw in combined:
            instrument = desc
            break
    hz_note = f", {int(meta.target_hz)} Hz healing frequency resonance" if meta.target_hz else ""
    return (
        f"Indian classical spiritual art painting. {instrument}{hz_note}. "
        "Peacocks in the background. Sacred lotus flowers floating on calm water. "
        "Ancient stone temple partially visible. Soft golden dawn sky with pink and "
        "orange clouds. Rajput miniature painting influence, Tanjore painting style details. "
        "Rich jewel tones — deep teal, gold, saffron, ivory, crimson. "
        "No text, no words, no letters anywhere in the image. "
        "Landscape format, highly detailed, vibrant, photorealistic spiritual illustration."
    )


def build_image_prompt(meta: MeditationMeta) -> str:
    """Choose Indian spiritual art or cinematic nature scene based on track type."""
    if _is_indian_classical(meta):
        return _build_indian_prompt(meta)
    return _build_nature_prompt(meta)


def generate_ai_illustration(meta: MeditationMeta, paths: MeditationPaths) -> Optional[Path]:
    """Generate an Indian spiritual illustration via OpenAI. Returns path or None."""
    raw = paths.generated_dir / "_thumbnail_raw.jpg"
    if raw.exists():
        return raw

    api_key = get("bhajan.openai.api_key", "") or get("image.azure_openai.api_key", "")
    if not api_key:
        log.error(
            "AI illustration skipped — OPENAI_API_KEY not set in .env.\n"
            "Add it to .env:  OPENAI_API_KEY=sk-..."
        )
        return None

    try:
        from openai import OpenAI
    except ImportError:
        log.error("openai package not installed — run: pip install openai")
        return None

    prompt = build_image_prompt(meta)
    model = get("bhajan.openai.image_model", "gpt-image-2")
    log.info("Generating Indian spiritual illustration via OpenAI %s…", model)
    log.info("Prompt: %s", prompt[:120])

    client = OpenAI(api_key=api_key)
    resp = client.images.generate(
        model=model,
        prompt=prompt,
        n=1,
        size="1536x1024",
    )
    item = resp.data[0]
    if getattr(item, "b64_json", None):
        img_bytes = base64.b64decode(item.b64_json)
    else:
        with urllib.request.urlopen(item.url) as r:
            img_bytes = r.read()
    raw.write_bytes(img_bytes)
    log.info("AI illustration saved: %s (%d KB)", raw.name, len(img_bytes) // 1024)
    return raw


def _add_text_overlay(src: Path, dst: Path, title: str, meta: MeditationMeta) -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageFilter
    except ImportError:
        log.warning("Pillow not installed — thumbnail saved without text. pip install pillow")
        import shutil
        shutil.copy2(src, dst)
        return

    img = Image.open(src).convert("RGB").resize((_W, _H), Image.LANCZOS)
    indian = _is_indian_classical(meta)

    # ── Color palette: warm gold for Indian, cool silver-white for nature ──
    title_color  = (255, 222, 100) if indian else (235, 248, 255)
    sub_color    = (220, 190, 120) if indian else (165, 205, 235)
    line_color   = (200, 155,  45) if indian else ( 85, 148, 215)
    glow_color   = (255, 175,  25) if indian else ( 90, 155, 255)
    shadow_rgb   = ( 18,   8,   2) if indian else (  0,   8,  28)

    # ── Gradient: rich dark at bottom (text area) + subtle top vignette ──
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ov = ImageDraw.Draw(overlay)
    grad_h = 340
    for y in range(_H - grad_h, _H):
        frac = (y - (_H - grad_h)) / grad_h
        alpha = int(240 * frac ** 0.55)
        ov.line([(0, y), (_W, y)], fill=(*shadow_rgb, alpha))
    for y in range(70):
        ov.line([(0, y), (_W, y)], fill=(0, 0, 0, int(85 * (1 - y / 70))))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    # ── Fonts: Palatino → Georgia → Arial (descending elegance) ──
    def _font(*paths: str, size: int):
        for p in paths:
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
        return ImageFont.load_default()

    f_title = _font("C:/Windows/Fonts/palab.ttf",
                    "C:/Windows/Fonts/georgiab.ttf",
                    "C:/Windows/Fonts/arialbd.ttf", size=74)
    f_sub   = _font("C:/Windows/Fonts/palai.ttf",
                    "C:/Windows/Fonts/georgiai.ttf",
                    "C:/Windows/Fonts/arial.ttf",   size=32)
    f_badge = _font("C:/Windows/Fonts/arial.ttf",  size=23)

    # ── Parse title ──
    short = title.split("│")[0].split("|")[0].strip()
    if " — " in short:
        heading, subtitle_raw = short.split(" — ", 1)
    elif " - " in short:
        heading, subtitle_raw = short.split(" - ", 1)
    else:
        heading, subtitle_raw = short, ""
    heading = heading.strip()
    subtitle_raw = subtitle_raw.strip()

    if not subtitle_raw:
        parts = []
        if meta.style and meta.style.lower() not in ("ambient", "none", ""):
            parts.append(meta.style.replace("-", " ").title())
        first_mood = (meta.mood or "").split(",")[0].strip().title()
        if first_mood and first_mood.lower() not in ("calming", ""):
            parts.append(first_mood)
        if meta.target_hz:
            parts.append(f"{int(meta.target_hz)} Hz")
        subtitle_raw = "  ·  ".join(parts) if parts else "Healing Music  ·  Deep Relaxation"

    title_lines = textwrap.wrap(heading.upper(), width=22)[:2]

    # ── Measure heights before drawing (use a temp draw on blank) ──
    dummy_img  = Image.new("RGB", (1, 1))
    dummy_draw = ImageDraw.Draw(dummy_img)
    line_hs = [dummy_draw.textbbox((0, 0), ln, font=f_title)[3]
               - dummy_draw.textbbox((0, 0), ln, font=f_title)[1]
               for ln in title_lines]
    title_block_h = sum(line_hs) + (len(title_lines) - 1) * 12

    # Layout from bottom up
    BOTTOM_PAD = 30
    badge_y  = _H - BOTTOM_PAD - 24
    sub_y    = badge_y - 18 - 34
    sep_y    = sub_y  - 18
    title_y  = sep_y  - 14 - title_block_h

    # ── Glow layer (blurred copy of title) ──
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd   = ImageDraw.Draw(glow)
    yc = title_y
    for i, line in enumerate(title_lines):
        gd.text((_W // 2, yc), line, font=f_title, fill=(*glow_color, 100), anchor="mt")
        yc += line_hs[i] + 12
    glow = glow.filter(ImageFilter.GaussianBlur(14))
    img  = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")

    draw = ImageDraw.Draw(img)

    # ── Title ──
    yc = title_y
    for i, line in enumerate(title_lines):
        draw.text((_W // 2 + 3, yc + 3), line, font=f_title,
                  fill=(*shadow_rgb, 200), anchor="mt")
        draw.text((_W // 2, yc), line, font=f_title, fill=title_color, anchor="mt")
        yc += line_hs[i] + 12

    # ── Thin separator with centre dot ──
    sw = 200
    draw.line([(_W // 2 - sw, sep_y), (_W // 2 + sw, sep_y)],
              fill=(*line_color, 210), width=1)
    draw.ellipse([_W // 2 - 3, sep_y - 3, _W // 2 + 3, sep_y + 3],
                 fill=(*line_color, 230))

    # ── Subtitle ──
    sub_txt = textwrap.shorten(subtitle_raw, width=52, placeholder="…")
    draw.text((_W // 2, sub_y), sub_txt, font=f_sub, fill=sub_color, anchor="mt")

    # ── Badge ──
    parts = []
    if meta.target_hz:
        parts.append(f"{int(meta.target_hz)} Hz")
    parts.append(f"{meta.duration_hours:.0f} hrs")
    draw.text((_W // 2, badge_y), "  ·  ".join(parts),
              font=f_badge, fill=(145, 148, 160), anchor="mt")

    img.save(dst, "JPEG", quality=95)
    log.info("Thumbnail saved: %s", dst.name)


def generate_thumbnail(
    meta: MeditationMeta,
    paths: MeditationPaths,
    metadata: dict,
    force: bool = False,
) -> Optional[Path]:
    """Generate thumbnail with AI illustration + text overlay.

    Returns path to thumbnail.jpg, or None if no base image was available.
    """
    if not force and paths.thumbnail.exists():
        log.info("Cache hit — thumbnail for %s", meta.name)
        return paths.thumbnail

    paths.ensure()
    title = metadata.get("title", meta.title or meta.name)

    # 1. Try AI illustration
    base = generate_ai_illustration(meta, paths)

    # 2. Fall back to stock photo
    if base is None and paths.visual_photo.exists():
        base = paths.visual_photo

    # 3. Extract a frame from stock video
    if base is None and paths.visual_video.exists():
        base = paths.generated_dir / "_thumbnail_frame.jpg"
        _extract_video_frame(paths.visual_video, base)
        if not base.exists():
            base = None

    if base is None:
        log.warning("No base image for thumbnail — skipping")
        return None

    _add_text_overlay(base, paths.thumbnail, title, meta)
    return paths.thumbnail


def _extract_video_frame(video: Path, dst: Path) -> None:
    import subprocess
    ffmpeg = get("paths.ffmpeg", "ffmpeg")
    subprocess.run(
        [ffmpeg, "-y", "-ss", "5", "-i", str(video),
         "-frames:v", "1", "-q:v", "2", str(dst)],
        capture_output=True,
    )
