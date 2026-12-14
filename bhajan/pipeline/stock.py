"""
bhajan/pipeline/stock.py

Fetches ambience B-roll from Pexels for "stock" scenes in the scene plan.

Prefers video clips (real moving footage between the AI-generated Ken Burns
stills) and falls back to photos. Free API — key from PEXELS_API_KEY in .env.

Output (per stock scene index i):
  bhajan/generated/{name}/scene_{i:02d}_stock.mp4   (video, preferred)
  bhajan/generated/{name}/scene_{i:02d}_stock.jpg   (photo fallback)

Stdlib only (urllib) — no new dependencies.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from pathlib import Path

from config.loader import get
from bhajan.pipeline.models import BhajanGeneratedContent, BhajanMeta, BhajanPaths

log = logging.getLogger(__name__)

_PHOTO_API = "https://api.pexels.com/v1/search"
_VIDEO_API = "https://api.pexels.com/videos/search"


def _api_get(url: str, params: dict, api_key: str) -> dict:
    full = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers={"Authorization": api_key})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def _pick_video_file(video: dict) -> str | None:
    """Prefer an HD landscape mp4 close to 1920 wide (avoid 4K downloads)."""
    files = [
        f for f in video.get("video_files", [])
        if f.get("file_type") == "video/mp4"
        and (f.get("width") or 0) >= (f.get("height") or 0)  # landscape
    ]
    if not files:
        return None
    files.sort(key=lambda f: abs((f.get("width") or 0) - 1920))
    return files[0].get("link")


def _fetch_video(query: str, api_key: str, used_ids: set) -> tuple[str, int] | None:
    data = _api_get(_VIDEO_API, {
        "query": query, "orientation": "landscape", "per_page": 8,
    }, api_key)
    for video in data.get("videos", []):
        if video["id"] in used_ids:
            continue
        if (video.get("duration") or 0) < 5:  # too short to fill a scene slot
            continue
        link = _pick_video_file(video)
        if link:
            return link, video["id"]
    return None


def _fetch_photo(query: str, api_key: str, used_ids: set) -> tuple[str, int] | None:
    data = _api_get(_PHOTO_API, {
        "query": query, "orientation": "landscape", "per_page": 8,
    }, api_key)
    for photo in data.get("photos", []):
        if photo["id"] in used_ids:
            continue
        src = photo.get("src", {})
        link = src.get("large2x") or src.get("large") or src.get("original")
        if link:
            return link, photo["id"]
    return None


def fetch_stock_scenes(
    meta: BhajanMeta,
    content: BhajanGeneratedContent,
    paths: BhajanPaths,
    force: bool = False,
) -> list[Path]:
    """Download stock media for every "stock" scene in content.scenes.

    Returns the saved paths. Scenes whose query finds nothing are logged and
    skipped — the video composer simply spreads the remaining visuals wider.
    """
    stock_scenes = [
        (i, s) for i, s in enumerate(content.scenes, start=1) if s.type == "stock"
    ]
    if not stock_scenes:
        return []

    api_key = get("bhajan.pexels.api_key", "")
    if not api_key:
        log.warning("PEXELS_API_KEY not set — skipping %d stock scenes", len(stock_scenes))
        return []

    prefer_videos = get("bhajan.pexels.prefer_videos", True)
    saved: list[Path] = []
    used_ids: set = set()

    for idx, scene in stock_scenes:
        video_out = paths.scene_stock_video(idx)
        photo_out = paths.scene_stock_photo(idx)
        if not force and (video_out.exists() or photo_out.exists()):
            log.info("Cache hit — stock scene %d for %s", idx, meta.name)
            saved.append(video_out if video_out.exists() else photo_out)
            continue

        query = scene.query.strip() or "temple diya lamp"
        try:
            hit = _fetch_video(query, api_key, used_ids) if prefer_videos else None
            if hit:
                link, media_id = hit
                log.info("Stock scene %d: video for %r…", idx, query)
                _download(link, video_out)
                used_ids.add(media_id)
                saved.append(video_out)
                continue

            hit = _fetch_photo(query, api_key, used_ids)
            if hit:
                link, media_id = hit
                log.info("Stock scene %d: photo for %r…", idx, query)
                _download(link, photo_out)
                used_ids.add(media_id)
                saved.append(photo_out)
                continue

            log.warning("Stock scene %d: nothing found for %r — skipping", idx, query)
        except Exception as exc:
            log.warning("Stock scene %d (%r) failed: %s — skipping", idx, query, exc)

    return saved
