"""
bhajan/pipeline/music.py

ACE-Step 1.5 client for the bhajan review-queue workflow.

Talks to the locally running ACE-Step REST API (config: bhajan.music.api_url)
to turn lyrics + a style prompt into sung bhajan audio. If the server is not
running, it is started from bhajan.music.server_dir via `uv run acestep-api`.

Only stdlib is used (urllib) — no new dependencies in the project venv.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from config.loader import get

log = logging.getLogger(__name__)


# ── Low-level HTTP helpers ─────────────────────────────────────────────────────

def _api_url() -> str:
    return get("bhajan.music.api_url", "http://127.0.0.1:8001")


def _post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        _api_url() + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def _healthy(timeout: int = 5) -> bool:
    try:
        with urllib.request.urlopen(_api_url() + "/health", timeout=timeout) as resp:
            json.loads(resp.read())
        return True
    except Exception:
        return False


# ── Server lifecycle ──────────────────────────────────────────────────────────

def ensure_server(startup_wait_minutes: int = 10) -> None:
    """Make sure the ACE-Step API is reachable; start it if it isn't.

    Model loading takes a minute or two on first request; a fresh install
    downloading weights can take much longer, hence the generous wait.
    """
    if _healthy():
        log.info("ACE-Step API already running at %s", _api_url())
        return

    server_dir = Path(get("bhajan.music.server_dir", ""))
    if not server_dir.is_dir():
        raise RuntimeError(
            f"ACE-Step server dir not found: {server_dir} — check bhajan.music.server_dir"
        )

    uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv.exe")
    if not Path(uv).exists():
        raise RuntimeError("uv not found — install it or start the ACE-Step API manually")

    env = os.environ.copy()
    env["ACESTEP_LM_MODEL_PATH"] = get("bhajan.music.lm_model", "acestep-5Hz-lm-1.7B")

    server_log = server_dir / "api_server.log"
    log.info("Starting ACE-Step API server (log: %s)…", server_log)
    with open(server_log, "ab") as logf:
        subprocess.Popen(
            [uv, "run", "acestep-api"],
            cwd=str(server_dir),
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

    deadline = time.monotonic() + startup_wait_minutes * 60
    while time.monotonic() < deadline:
        if _healthy():
            log.info("ACE-Step API is up at %s", _api_url())
            return
        time.sleep(5)

    raise RuntimeError(
        f"ACE-Step API did not become healthy within {startup_wait_minutes} min — "
        f"check {server_log}"
    )


# ── Generation ────────────────────────────────────────────────────────────────

def generate_takes(
    lyrics: str,
    styles: dict[str, str],
    out_dir: Path,
    duration_seconds: float | None = None,
) -> list[dict]:
    """Generate takes_per_style takes for each style into out_dir.

    Files are named take1_<style>.mp3, take2_<style>.mp3, … numbered
    sequentially across styles so `approve <name> <N>` is unambiguous.
    A takes.json manifest (style, prompt, file) is written alongside.

    Duration is normally left unset so the LM ends the song when the lyrics
    end (a fixed duration makes it loop verses to fill time).
    """
    takes_per_style = int(get("bhajan.music.takes_per_style", 2))
    audio_format = get("bhajan.music.audio_format", "mp3")
    poll_interval = int(get("bhajan.music.poll_interval", 20))
    timeout_minutes = int(get("bhajan.music.timeout_minutes", 90))

    out_dir.mkdir(parents=True, exist_ok=True)

    tasks: dict[str, str] = {}  # task_id → style key
    for style_key, style_prompt in styles.items():
        payload = {
            "prompt": style_prompt,
            "lyrics": lyrics,
            "vocal_language": get("bhajan.music.vocal_language", "hi"),
            "thinking": True,
            "batch_size": takes_per_style,
            "audio_format": audio_format,
        }
        if duration_seconds:
            payload["audio_duration"] = duration_seconds
        resp = _post("/release_task", payload)
        task_id = resp["data"]["task_id"]
        tasks[task_id] = style_key
        log.info("Submitted style %r → task %s", style_key, task_id)

    manifest: list[dict] = []
    take_no = 0
    pending = set(tasks)
    deadline = time.monotonic() + timeout_minutes * 60

    while pending and time.monotonic() < deadline:
        time.sleep(poll_interval)
        resp = _post("/query_result", {"task_id_list": list(pending)})
        for entry in resp["data"]:
            task_id, status = entry["task_id"], entry["status"]
            if status == 0:
                continue
            pending.discard(task_id)
            style_key = tasks[task_id]
            if status == 2:
                log.error("Generation FAILED for style %r", style_key)
                continue
            for item in json.loads(entry["result"]):
                take_no += 1
                dest = out_dir / f"take{take_no}_{style_key}.{audio_format}"
                with urllib.request.urlopen(_api_url() + item["file"], timeout=300) as r:
                    dest.write_bytes(r.read())
                manifest.append({
                    "take": take_no,
                    "style": style_key,
                    "prompt": styles[style_key],
                    "file": dest.name,
                    "seed": item.get("seed_value", ""),
                })
                log.info("Saved %s", dest.name)

    if pending:
        raise TimeoutError(
            f"{len(pending)} generation task(s) still pending after {timeout_minutes} min"
        )

    (out_dir / "takes.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
