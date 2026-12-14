from __future__ import annotations

import json
import logging

from config.loader import get
from meditation.pipeline.models import MeditationMeta, MeditationPaths
from pipeline.models import VideoMetadata
from pipeline.upload.schedule import publish_time
from pipeline.upload.youtube import upload

log = logging.getLogger(__name__)


def _read_log(paths: MeditationPaths) -> dict:
    if paths.upload_log.exists():
        return json.loads(paths.upload_log.read_text(encoding="utf-8"))
    return {}


def _write_log(paths: MeditationPaths, data: dict) -> None:
    paths.upload_log.write_text(json.dumps(data, indent=2), encoding="utf-8")


def upload_video(
    meta: MeditationMeta,
    paths: MeditationPaths,
    metadata: dict,
    force: bool = False,
) -> str:
    log_data = _read_log(paths)
    cached = log_data.get("video_url", "")
    if not force and cached:
        log.info("Already uploaded %s → %s", meta.name, cached)
        return cached

    if not paths.final_video.exists():
        raise FileNotFoundError(f"Final video not found: {paths.final_video}")

    video_meta = VideoMetadata(
        title=metadata.get("title", meta.title or meta.name)[:100],
        description=metadata.get("description", ""),
        tags=metadata.get("tags", [])[:30],
        category_id=get("youtube.category_id", "27"),
        pinned_comment=metadata.get("pinned_comment", ""),
    )

    thumbnail_path = paths.thumbnail if paths.thumbnail.exists() else None

    log.info("Uploading %s to YouTube…", meta.name)
    url = upload(
        paths.final_video,
        video_meta,
        privacy=get("meditation.youtube.privacy", None),
        playlist_id=get("meditation.youtube.playlist_id", "") or "",
        thumbnail_path=thumbnail_path,
        publish_at=publish_time("meditation"),
    )

    log_data["video_url"] = url
    _write_log(paths, log_data)
    log.info("Uploaded: %s", url)
    return url
