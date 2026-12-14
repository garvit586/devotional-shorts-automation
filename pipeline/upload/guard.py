"""
pipeline/upload/guard.py

Duplicate-upload protection. Checks the live channel uploads list (includes
private/scheduled videos) instead of a local ledger, so it stays correct when
pipelines run on more than one machine. Costs ~1 quota unit per 50 videos.
"""
from __future__ import annotations

import re
from typing import Optional

_KEEP = re.compile(r"[^\wऀ-ॿ]+")


def normalize_title(title: str) -> str:
    t = title.lower().replace("#shorts", "").replace("#short", "")
    return _KEEP.sub("", t)


def list_channel_uploads(youtube) -> list[dict]:
    """All uploads on the authenticated channel: [{id, title}], newest first."""
    ch = youtube.channels().list(mine=True, part="contentDetails").execute()
    uploads = ch["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
    out: list[dict] = []
    token = None
    while True:
        r = youtube.playlistItems().list(
            playlistId=uploads, part="snippet", maxResults=50, pageToken=token,
        ).execute()
        for it in r["items"]:
            sn = it["snippet"]
            out.append({"id": sn["resourceId"]["videoId"], "title": sn["title"]})
        token = r.get("nextPageToken")
        if not token:
            return out


def find_existing_upload(youtube, title: str) -> Optional[str]:
    key = normalize_title(title)
    for v in list_channel_uploads(youtube):
        if normalize_title(v["title"]) == key:
            return v["id"]
    return None
