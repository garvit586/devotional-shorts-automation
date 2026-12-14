"""
bhajan/pipeline/upload.py

Uploads bhajan content to YouTube in the correct order:
  1. Main video first  → get video_id + URL
  2. 3 Shorts next     → each description links back to the main video

Reuses pipeline/upload/youtube.py upload() and credential handling verbatim.
Upload state is saved to bhajan/generated/{name}/upload.json so re-runs skip
already-uploaded items.
"""

from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path

from config.loader import get
from pipeline.upload.schedule import now_local, publish_time
from bhajan.pipeline.models import BhajanGeneratedContent, BhajanMeta, BhajanPaths, ClipSpec
from pipeline.models import VideoMetadata
from pipeline.upload.youtube import upload

log = logging.getLogger(__name__)


def _read_log(paths: BhajanPaths) -> dict:
    if paths.upload_log.exists():
        return json.loads(paths.upload_log.read_text(encoding="utf-8"))
    return {}


def _write_log(paths: BhajanPaths, data: dict) -> None:
    paths.upload_log.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _shorts_day(index: int) -> datetime.date:
    """Short N releases N days after the main video, one per day."""
    main = publish_time("bhajan") or now_local()
    return main.date() + datetime.timedelta(days=index)


# ── Main video ─────────────────────────────────────────────────────────────────

def upload_video(
    meta: BhajanMeta,
    content: BhajanGeneratedContent,
    paths: BhajanPaths,
    force: bool = False,
) -> str:
    log_data = _read_log(paths)
    cached_url = log_data.get("video_url", "")
    if not force and cached_url:
        log.info("Main video already uploaded for %s → %s", meta.name, cached_url)
        return cached_url

    if not paths.full_video.exists():
        raise FileNotFoundError(
            f"Full video not found: {paths.full_video} — run compose step first"
        )

    video_meta = VideoMetadata(
        title=content.video_title[:100],
        description=content.video_description,
        tags=content.video_tags[:30],
        category_id=get("youtube.category_id", "27"),
        pinned_comment=content.video_pinned_comment,
    )

    thumbnail_path = paths.thumbnail if paths.thumbnail.exists() else None

    log.info("Uploading main video for %s…", meta.name)
    url = upload(
        paths.full_video, video_meta,
        privacy=get("bhajan.youtube.privacy", None),
        playlist_id=get("bhajan.youtube.playlist_id", "") or "",
        thumbnail_path=thumbnail_path,
        publish_at=publish_time("bhajan"),
    )

    log_data["video_url"] = url
    _write_log(paths, log_data)
    log.info("Main video uploaded: %s", url)
    return url


# ── 3 Shorts ──────────────────────────────────────────────────────────────────

def upload_shorts(
    meta: BhajanMeta,
    content: BhajanGeneratedContent,
    clips: list[ClipSpec],
    paths: BhajanPaths,
    video_url: str,
    force: bool = False,
) -> list[str]:
    log_data = _read_log(paths)
    urls: list[str] = []

    for clip in clips:
        key = f"short_{clip.index:02d}_url"
        if not force and log_data.get(key):
            log.info("Short %d already uploaded: %s", clip.index, log_data[key])
            urls.append(log_data[key])
            continue

        short_path = paths.short_video(clip.index)
        if not short_path.exists():
            raise FileNotFoundError(
                f"Short {clip.index} not found: {short_path} — run shorts step first"
            )

        # Title from LLM, fallback to generic
        title = (
            content.short_titles[clip.index - 1]
            if clip.index <= len(content.short_titles)
            else f"{meta.title or meta.name} | {clip.label.title()} | #Shorts"
        )

        # Description: link back to main video as the very first line
        link_line = f"🎵 पूरा भजन यहाँ सुनें: {video_url}\n\n" if video_url else ""
        description = link_line + content.video_description

        short_meta = VideoMetadata(
            title=title[:100],
            description=description,
            tags=content.video_tags[:30],
            category_id=get("youtube.category_id", "27"),
            pinned_comment=content.video_pinned_comment,
        )

        log.info(
            "Uploading short %d (%s) for %s…", clip.index, clip.label, meta.name
        )
        url = upload(
            short_path, short_meta,
            privacy=get("bhajan.youtube.privacy", None),
            playlist_id=get("bhajan.youtube.playlist_id", "") or "",
            publish_at=publish_time("bhajan_shorts", day=_shorts_day(clip.index)),
        )
        urls.append(url)

        log_data[key] = url
        _write_log(paths, log_data)
        log.info("Short %d uploaded: %s", clip.index, url)

    return urls
