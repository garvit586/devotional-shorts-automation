"""
scheduler/run.py

Runs the next Bhagavad Gita Short pipeline, then advances the verse counter.
Called by Windows Task Scheduler 3x/day (6 AM, 1 PM, 8 PM IST). Only produces
a Short on schedule.gita.days, at most once per day; the upload is scheduled
for schedule.gita.time. Every run also posts queued comments for videos that
have gone public.

Usage:
    python scheduler/run.py
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

_ROOT  = Path(__file__).parent.parent
_STATE = Path(__file__).parent / "state.json"
_LOG   = Path(__file__).parent / "scheduler.log"

sys.path.insert(0, str(_ROOT))
os.chdir(_ROOT)  # token / outputs paths are project-relative; Task Scheduler starts elsewhere
from config.loader import get  # noqa: E402
from pipeline.upload.schedule import is_publish_day, now_local  # noqa: E402
from pipeline.upload.youtube import flush_pending_comments  # noqa: E402


def _open_log_handler(retries: int = 5, delay: float = 1.0) -> logging.FileHandler:
    """The log file can be transiently locked (AV scan, overlapping run) —
    retry instead of letting that crash the whole scheduled run."""
    for attempt in range(1, retries + 1):
        try:
            return logging.FileHandler(_LOG, encoding="utf-8")
        except PermissionError:
            if attempt == retries:
                raise
            time.sleep(delay)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        _open_log_handler(),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("scheduler")

VERSES_PER_CHAPTER = {
    1: 47, 2: 72, 3: 43, 4: 42, 5: 29,
    6: 47, 7: 30, 8: 28, 9: 34, 10: 42,
    11: 55, 12: 20, 13: 35, 14: 27, 15: 20,
    16: 24, 17: 28, 18: 78,
}


def read_state() -> dict:
    return json.loads(_STATE.read_text(encoding="utf-8"))


def write_state(state: dict) -> None:
    _STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def next_verse(chapter: int, verse: int) -> tuple[int, int]:
    if verse < VERSES_PER_CHAPTER.get(chapter, 47):
        return chapter, verse + 1
    next_ch = chapter + 1
    return (next_ch, 1) if next_ch <= 18 else (1, 1)


def main() -> None:
    try:
        n = flush_pending_comments()
        if n:
            log.info("Posted %d deferred comment(s)", n)
    except Exception as exc:
        log.warning("Deferred comment flush failed: %s", exc)

    # Task Scheduler still fires 3x/day; Gita publishes only on schedule.gita.days, once per day
    today = now_local().date().isoformat()
    if not is_publish_day("gita"):
        log.info("Not a Gita publish day (%s) — skipping", get("schedule.gita.days"))
        return
    state = read_state()
    if state.get("last_run") == today:
        log.info("Gita Short already produced today — skipping")
        return

    chapter, verse = state["chapter"], state["verse"]
    log.info("▶ Running: python main.py --chapter %d --verse %d", chapter, verse)

    result = subprocess.run(
        [sys.executable, str(_ROOT / "main.py"),
         "--chapter", str(chapter), "--verse", str(verse)],
        cwd=str(_ROOT),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )

    log.info(result.stdout[-3000:] if result.stdout else "")

    if result.returncode != 0:
        log.error("Pipeline failed:\n%s", result.stderr[-1000:])
        sys.exit(1)

    nch, nv = next_verse(chapter, verse)
    write_state({"chapter": nch, "verse": nv, "last_run": today})
    log.info("✓ Done. Next → Ch%d V%d", nch, nv)


if __name__ == "__main__":
    main()
