"""
pipeline/upload/youtube.py

Uploads a Short MP4 to YouTube using the YouTube Data API v3.

One-time setup:
  1. console.cloud.google.com → Enable YouTube Data API v3
  2. Create OAuth 2.0 credentials (Desktop app) → download client_secrets.json
  3. Place client_secrets.json in the project root
  4. First run opens browser for authorization → saves youtube_token.json

Install:
  pip install google-api-python-client google-auth-oauthlib

Config (settings.yaml):
  youtube:
    client_secrets: "client_secrets.json"
    token_file: "youtube_token.json"
    category_id: "22"       # 22=People & Blogs, 27=Education
    privacy: "private"      # private | public | unlisted
    made_for_kids: false
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

from config.loader import get
from pipeline.models import VideoMetadata, Verse, VersePaths
from pipeline.upload.guard import find_existing_upload
from pipeline.upload.schedule import publish_time

log = logging.getLogger(__name__)

_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",  # needed for posting comments
]


def _do_oauth(secrets_path: Path) -> "Credentials":
    """Full OAuth flow with PKCE, bound explicitly to 127.0.0.1 (avoids IPv6 issues on Windows)."""
    import base64, hashlib, json, os, socket, webbrowser
    import urllib.parse
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import requests as _requests
    from google.oauth2.credentials import Credentials

    secrets = json.loads(secrets_path.read_text(encoding="utf-8"))
    info    = secrets.get("installed") or secrets.get("web")

    # PKCE
    cv = base64.urlsafe_b64encode(os.urandom(32)).rstrip(b"=").decode()
    cc = base64.urlsafe_b64encode(hashlib.sha256(cv.encode()).digest()).rstrip(b"=").decode()

    # OS-assigned free port on IPv4 loopback
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    redirect_uri = f"http://127.0.0.1:{port}"

    auth_url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode({
        "client_id":             info["client_id"],
        "redirect_uri":          redirect_uri,
        "response_type":         "code",
        "scope":                 " ".join(_SCOPES),
        "access_type":           "offline",
        "prompt":                "consent",
        "code_challenge":        cc,
        "code_challenge_method": "S256",
    })

    result: dict = {}

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            result["code"] = q.get("code", [None])[0]
            result["error"] = q.get("error", [None])[0]
            body = b"<html><body><h2>Authorization complete! You may close this tab.</h2></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *_): pass  # silence access log

    server = HTTPServer(("127.0.0.1", port), _Handler)
    print("\n" + "="*60)
    print("YOUTUBE AUTHORIZATION REQUIRED")
    print("="*60)
    print(f"\nCopy and paste this URL into your browser:\n\n{auth_url}\n")
    print(f"(Waiting for callback on http://127.0.0.1:{port} …)")
    print("="*60 + "\n")
    try:
        webbrowser.open(auth_url)
    except Exception:
        pass  # user can open the URL manually
    server.handle_request()   # blocks until the browser calls back
    server.server_close()

    if result.get("error"):
        raise RuntimeError(f"OAuth error: {result['error']}")
    if not result.get("code"):
        raise RuntimeError("OAuth: no code received from browser callback")

    resp = _requests.post(info["token_uri"], data={
        "code":          result["code"],
        "client_id":     info["client_id"],
        "client_secret": info["client_secret"],
        "redirect_uri":  redirect_uri,
        "grant_type":    "authorization_code",
        "code_verifier": cv,
    })
    resp.raise_for_status()
    tok = resp.json()

    return Credentials(
        token=tok["access_token"],
        refresh_token=tok.get("refresh_token"),
        token_uri=info["token_uri"],
        client_id=info["client_id"],
        client_secret=info["client_secret"],
        scopes=_SCOPES,
    )


def _get_credentials():
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request

    secrets_path = Path(get("youtube.client_secrets", "client_secrets.json"))
    token_path   = Path(get("youtube.token_file", "youtube_token.json"))

    if not secrets_path.exists():
        raise FileNotFoundError(
            f"client_secrets.json not found at {secrets_path}.\n"
            "Download it from console.cloud.google.com → APIs & Services → Credentials."
        )

    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), _SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            creds = _do_oauth(secrets_path)
        token_path.write_text(creds.to_json(), encoding="utf-8")
        log.info("YouTube token saved: %s", token_path)

    return creds


def upload(
    video_path: Path,
    meta: VideoMetadata,
    playlist_id: str | None = None,
    thumbnail_path: Path | None = None,
    privacy: str | None = None,
    publish_at: dt.datetime | None = None,
    allow_duplicate: bool = False,
) -> str:
    """Upload video_path to YouTube. Returns the YouTube video URL.

    playlist_id overrides the global youtube.playlist_id setting — lets other
    verticals (e.g. rashifal) target their own playlist without disturbing
    existing callers that don't pass it.

    thumbnail_path, if given, is set as the video's custom thumbnail. Requires
    the channel to be phone-verified — silently logs a warning and continues
    the upload if the API rejects it (e.g. channel not verified).

    privacy overrides the global youtube.privacy setting per vertical
    (e.g. bhajan uploads unlisted for review while Gita stays public).

    publish_at schedules a public video: it uploads as private and YouTube
    flips it public at that time. Ignored for unlisted/private uploads.

    A video whose normalized title already exists on the channel is not
    re-uploaded; the existing URL is returned instead (allow_duplicate=True
    bypasses this).
    """
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if privacy is None:
        privacy = get("youtube.privacy", "private")
    kids     = get("youtube.made_for_kids", False)

    log.info("Uploading %s to YouTube (%s) …", video_path.name, privacy)

    creds   = _get_credentials()
    youtube = build("youtube", "v3", credentials=creds)

    if not allow_duplicate:
        existing = find_existing_upload(youtube, meta.title)
        if existing:
            log.warning("Duplicate title already on channel (%s) — skipping upload: %s",
                        existing, meta.title)
            return f"https://www.youtube.com/shorts/{existing}"

    status = {"privacyStatus": privacy, "selfDeclaredMadeForKids": kids}
    scheduled = publish_at is not None and privacy == "public"
    if scheduled:
        status["privacyStatus"] = "private"
        status["publishAt"] = publish_at.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        log.info("Scheduling public release at %s", publish_at.isoformat())

    body = {
        "snippet": {
            "title":       meta.title[:100],
            "description": meta.description,
            "tags":        meta.tags[:30],
            "categoryId":  meta.category_id,
            "defaultLanguage": get("youtube.default_language", "hi"),
        },
        "status": status,
    }

    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        resumable=True,
        chunksize=5 * 1024 * 1024,   # 5 MB chunks
    )

    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            pct = int(status.progress() * 100)
            log.info("Upload progress: %d%%", pct)

    video_id  = response["id"]
    video_url = f"https://www.youtube.com/shorts/{video_id}"
    log.info("Upload complete: %s", video_url)

    # Set custom thumbnail if provided
    if thumbnail_path is not None:
        try:
            youtube.thumbnails().set(
                videoId=video_id,
                media_body=MediaFileUpload(str(thumbnail_path), mimetype="image/jpeg"),
            ).execute()
            log.info("Thumbnail set for %s", video_id)
        except Exception as exc:
            log.warning("Could not set thumbnail (channel may need phone verification): %s", exc)

    # Add to playlist if configured
    if playlist_id is None:
        playlist_id = get("youtube.playlist_id", "")
    if playlist_id:
        try:
            youtube.playlistItems().insert(
                part="snippet",
                body={
                    "snippet": {
                        "playlistId": playlist_id,
                        "resourceId": {
                            "kind": "youtube#video",
                            "videoId": video_id,
                        },
                    }
                },
            ).execute()
            log.info("Added to playlist %s", playlist_id)
        except Exception as exc:
            log.warning("Could not add to playlist: %s", exc)

    # Comments can't be posted on a private video — queue until it goes public
    if meta.pinned_comment:
        if scheduled:
            _queue_comment(video_id, meta.pinned_comment, publish_at)
        else:
            try:
                _post_comment(youtube, video_id, meta.pinned_comment)
                log.info("Pinned comment posted for %s", video_id)
            except Exception as exc:
                log.warning("Could not post pinned comment: %s", exc)

    return video_url


# ── Deferred comments for scheduled videos ────────────────────────────────────

def _pending_path() -> Path:
    return Path(get("paths.outputs_dir", "outputs")) / "pending_comments.json"


def _post_comment(youtube, video_id: str, text: str) -> None:
    youtube.commentThreads().insert(
        part="snippet",
        body={"snippet": {
            "videoId": video_id,
            "topLevelComment": {"snippet": {"textOriginal": text}},
        }},
    ).execute()


def _queue_comment(video_id: str, text: str, publish_at: dt.datetime) -> None:
    p = _pending_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    items = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    items.append({"video_id": video_id, "text": text,
                  "publish_at": publish_at.isoformat(), "attempts": 0})
    p.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Comment queued for %s (posts after %s)", video_id, publish_at.isoformat())


def flush_pending_comments(max_attempts: int = 5) -> int:
    """Post queued comments whose video is now public. Returns number posted."""
    p = _pending_path()
    if not p.exists():
        return 0
    items = json.loads(p.read_text(encoding="utf-8"))
    now = dt.datetime.now(dt.timezone.utc)
    due = [i for i in items if dt.datetime.fromisoformat(i["publish_at"]) <= now]
    if not due:
        return 0

    from googleapiclient.discovery import build
    youtube = build("youtube", "v3", credentials=_get_credentials())
    posted = 0
    keep: list[dict] = [i for i in items if i not in due]
    for item in due:
        try:
            _post_comment(youtube, item["video_id"], item["text"])
            posted += 1
            log.info("Deferred comment posted for %s", item["video_id"])
        except Exception as exc:
            item["attempts"] += 1
            log.warning("Deferred comment failed for %s (attempt %d): %s",
                        item["video_id"], item["attempts"], exc)
            if item["attempts"] < max_attempts:
                keep.append(item)
    p.write_text(json.dumps(keep, ensure_ascii=False, indent=2), encoding="utf-8")
    return posted


# ── Convenience function ──────────────────────────────────────────────────────

def _with_verse_ref(title: str, verse: Verse) -> str:
    """Ensure the title names its verse — makes titles specific and unique per verse."""
    ref = f"{verse.chapter}.{verse.verse}"
    if ref in title:
        return title
    tag = " #Shorts" if "#shorts" in title.lower() else ""
    base = title[: title.lower().rfind("#shorts")].rstrip() if tag else title
    return f"{base} | Gita {ref}{tag}"[:100]


def upload_short(
    verse: Verse,
    meta: VideoMetadata,
    paths: VersePaths,
    force: bool = False,
) -> str:
    """Upload the short for a verse. Returns YouTube URL. Skips if already uploaded."""
    upload_log = paths.base_dir / "upload.json"

    if not force and upload_log.exists():
        import json
        data = json.loads(upload_log.read_text(encoding="utf-8"))
        url = data.get("youtube_url", "")
        log.info("Already uploaded %s → %s", verse.id, url)
        return url

    out_dir = Path(get("paths.outputs_dir", "outputs")) / "shorts"
    video   = out_dir / f"short_{verse.id}.mp4"
    meta    = meta.model_copy(update={"title": _with_verse_ref(meta.title, verse)})
    url     = upload(video, meta, publish_at=publish_time("gita"))

    import json
    upload_log.write_text(
        json.dumps({"verse_id": verse.id, "youtube_url": url}, indent=2),
        encoding="utf-8",
    )
    return url
