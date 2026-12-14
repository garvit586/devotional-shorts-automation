from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from pathlib import Path

from config.loader import get
from meditation.pipeline.models import MeditationMeta, MeditationPaths

log = logging.getLogger(__name__)


# ── Pexels ────────────────────────────────────────────────────────────────────

def _pexels_video(query: str, dst: Path) -> bool:
    key = get("meditation.pexels.api_key", "") or get("pexels.api_key", "")
    if not key:
        return False
    try:
        params = urllib.parse.urlencode({"query": query, "per_page": 10, "orientation": "landscape"})
        req = urllib.request.Request(
            f"https://api.pexels.com/videos/search?{params}",
            headers={"Authorization": key},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        videos = data.get("videos", [])
        if not videos:
            return False
        # Pick the video file closest to 1920px wide
        for v in videos:
            files = v.get("video_files", [])
            files_mp4 = [f for f in files if f.get("file_type") == "video/mp4"]
            if not files_mp4:
                continue
            best = min(files_mp4, key=lambda f: abs(f.get("width", 0) - 1920))
            url = best.get("link", "")
            if not url:
                continue
            with urllib.request.urlopen(url, timeout=60) as r:
                dst.write_bytes(r.read())
            log.info("Pexels video: %s → %s", v.get("url", ""), dst.name)
            return True
    except Exception as exc:
        log.warning("Pexels video fetch failed: %s", exc)
    return False


def _pexels_photo(query: str, dst: Path) -> bool:
    key = get("meditation.pexels.api_key", "") or get("pexels.api_key", "")
    if not key:
        return False
    try:
        params = urllib.parse.urlencode({"query": query, "per_page": 5, "orientation": "landscape"})
        req = urllib.request.Request(
            f"https://api.pexels.com/v1/search?{params}",
            headers={"Authorization": key},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        photos = data.get("photos", [])
        if not photos:
            return False
        url = photos[0]["src"].get("large2x") or photos[0]["src"].get("original", "")
        if not url:
            return False
        with urllib.request.urlopen(url, timeout=60) as r:
            dst.write_bytes(r.read())
        log.info("Pexels photo → %s", dst.name)
        return True
    except Exception as exc:
        log.warning("Pexels photo fetch failed: %s", exc)
    return False


# ── Pixabay ───────────────────────────────────────────────────────────────────

def _pixabay_video(query: str, dst: Path) -> bool:
    key = get("meditation.pixabay.api_key", "")
    if not key:
        return False
    try:
        params = urllib.parse.urlencode({
            "key": key, "q": query, "video_type": "film",
            "per_page": 10, "min_width": 1280,
        })
        with urllib.request.urlopen(
            f"https://pixabay.com/api/videos/?{params}", timeout=15
        ) as resp:
            data = json.loads(resp.read())
        hits = data.get("hits", [])
        if not hits:
            return False
        # Pick largest available width ≤ 1920
        for hit in hits:
            videos = hit.get("videos", {})
            for size in ("large", "medium", "small"):
                v = videos.get(size, {})
                url = v.get("url", "")
                if url:
                    with urllib.request.urlopen(url, timeout=60) as r:
                        dst.write_bytes(r.read())
                    log.info("Pixabay video (%s) → %s", size, dst.name)
                    return True
    except Exception as exc:
        log.warning("Pixabay video fetch failed: %s", exc)
    return False


def _pixabay_photo(query: str, dst: Path) -> bool:
    key = get("meditation.pixabay.api_key", "")
    if not key:
        return False
    try:
        params = urllib.parse.urlencode({
            "key": key, "q": query, "image_type": "photo",
            "orientation": "horizontal", "per_page": 5, "min_width": 1280,
        })
        with urllib.request.urlopen(
            f"https://pixabay.com/api/?{params}", timeout=15
        ) as resp:
            data = json.loads(resp.read())
        hits = data.get("hits", [])
        if not hits:
            return False
        url = hits[0].get("largeImageURL", "")
        if not url:
            return False
        with urllib.request.urlopen(url, timeout=60) as r:
            dst.write_bytes(r.read())
        log.info("Pixabay photo → %s", dst.name)
        return True
    except Exception as exc:
        log.warning("Pixabay photo fetch failed: %s", exc)
    return False


# ── Public entry point ────────────────────────────────────────────────────────

def fetch_visual(meta: MeditationMeta, paths: MeditationPaths, force: bool = False) -> str:
    """Fetch a visual asset (video preferred, photo fallback).

    Returns: "video" | "photo" | "none"

    Manual override: place visual.mp4 or visual.jpg in meditation/input/<name>/
    and it will be copied to generated/ automatically.
    """
    import shutil

    # Check for manually placed visual in input dir (user's source folder)
    for fname, dst, kind in [
        ("visual.mp4", paths.visual_video, "video"),
        ("visual.jpg", paths.visual_photo, "photo"),
        ("visual.png", paths.visual_photo, "photo"),
    ]:
        src = paths.input_dir / fname
        if src.exists():
            paths.ensure()
            shutil.copy2(src, dst)
            log.info("Using manual visual from input: %s", fname)
            return kind

    if not force:
        if paths.visual_video.exists():
            log.info("Cache hit — visual video for %s", meta.name)
            return "video"
        if paths.visual_photo.exists():
            log.info("Cache hit — visual photo for %s", meta.name)
            return "photo"

    paths.ensure()
    query = meta.search_query or f"{meta.style} meditation nature peaceful"

    # Priority: Pexels video → Pixabay video → Pexels photo → Pixabay photo → AI illustration
    if _pexels_video(query, paths.visual_video):
        return "video"
    if _pixabay_video(query, paths.visual_video):
        return "video"
    if _pexels_photo(query, paths.visual_photo):
        return "photo"
    if _pixabay_photo(query, paths.visual_photo):
        return "photo"

    # Last resort: generate Indian spiritual art via OpenAI
    log.info("Stock visuals unavailable — generating AI illustration…")
    from meditation.pipeline.thumbnail import generate_ai_illustration
    try:
        raw = generate_ai_illustration(meta, paths)
    except Exception as exc:
        log.error("AI illustration failed: %s", exc)
        raw = None

    if raw is not None:
        import shutil
        shutil.copy2(raw, paths.visual_photo)
        log.info("AI illustration ready as visual background: %s", paths.visual_photo.name)
        return "photo"

    log.error(
        "No visual available for %r.\n"
        "Options:\n"
        "  1. Add OPENAI_API_KEY to .env for AI-generated Indian art\n"
        "  2. Add PEXELS_API_KEY to .env for stock footage\n"
        "  3. Place visual.mp4 or visual.jpg in meditation/input/%s/",
        query, meta.name,
    )
    return "none"
