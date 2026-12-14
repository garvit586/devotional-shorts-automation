"""
rashifal/pipeline/upload.py

Uploads the day's combined Short to YouTube. Reuses pipeline/upload/youtube.py's
upload() verbatim (same OAuth/credential handling as Gita and bhajan), targeting
a separate rashifal.youtube.playlist_id so it doesn't land in the Gita playlist.
"""

from __future__ import annotations

import datetime
import json
import logging

from config.loader import get
from pipeline.models import VideoMetadata
from pipeline.upload.schedule import publish_time
from pipeline.upload.youtube import upload
from rashifal.pipeline.models import RashifalPaths

log = logging.getLogger(__name__)


def upload_short(
    date: str,
    metadata: VideoMetadata,
    paths: RashifalPaths,
    force: bool = False,
) -> str:
    if not force and paths.upload_log.exists():
        data = json.loads(paths.upload_log.read_text(encoding="utf-8"))
        url = data.get("video_url", "")
        if url:
            log.info("Already uploaded %s -> %s", date, url)
            return url

    if not paths.short_video.exists():
        raise FileNotFoundError(f"short.mp4 not found: {paths.short_video} — run compose step first")

    # NOTE: pass "" as-is here, do NOT convert to None. upload()'s playlist_id=None
    # means "no override — fall back to the global youtube.playlist_id" (the Gita
    # playlist). Passing "" explicitly tells it "no playlist for this upload" instead.
    playlist_id = get("rashifal.youtube.playlist_id", "")
    thumbnail_path = paths.thumbnail if paths.thumbnail.exists() else None
    # Release the evening before — viewers check the horoscope first thing next morning
    eve = datetime.date.fromisoformat(date) - datetime.timedelta(days=1)
    log.info("Uploading Rashifal short for %s…", date)
    url = upload(
        paths.short_video, metadata, playlist_id=playlist_id,
        thumbnail_path=thumbnail_path, publish_at=publish_time("rashifal", day=eve),
    )

    paths.upload_log.write_text(
        json.dumps({"date": date, "video_url": url}, indent=2), encoding="utf-8"
    )
    log.info("Uploaded %s -> %s", date, url)
    return url
