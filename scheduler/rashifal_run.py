"""
scheduler/rashifal_run.py

Runs the Rashifal pipeline for TOMORROW's date; the upload is scheduled to go
public at schedule.rashifal.time this evening. If today's video was never
uploaded, it is produced first and published immediately. Called by Windows
Task Scheduler once/day (morning).

Usage:
    python scheduler/rashifal_run.py
"""

from __future__ import annotations

import datetime
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).parent.parent
_LOG = Path(__file__).parent / "rashifal_scheduler.log"

sys.path.insert(0, str(_ROOT))
os.chdir(_ROOT)  # token / outputs paths are project-relative; Task Scheduler starts elsewhere
from pipeline.upload.schedule import now_local  # noqa: E402
from pipeline.upload.youtube import flush_pending_comments  # noqa: E402
from rashifal.pipeline.models import RashifalPaths  # noqa: E402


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
log = logging.getLogger("rashifal_scheduler")


def _run_for(date: str) -> bool:
    log.info("Running: python rashifal/main.py --date %s", date)
    result = subprocess.run(
        [sys.executable, str(_ROOT / "rashifal" / "main.py"), "--date", date],
        cwd=str(_ROOT),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    log.info(result.stdout[-3000:] if result.stdout else "")
    if result.returncode != 0:
        log.error("Rashifal pipeline failed for %s:\n%s", date, result.stderr[-1000:])
        return False
    return True


def main() -> None:
    try:
        n = flush_pending_comments()
        if n:
            log.info("Posted %d deferred comment(s)", n)
    except Exception as exc:
        log.warning("Deferred comment flush failed: %s", exc)

    today = now_local().date()
    tomorrow = today + datetime.timedelta(days=1)
    ok = True

    # Catch-up: today's video missing (first run after the switch, or a failed day)
    if not (_ROOT / RashifalPaths(date=today.isoformat()).upload_log).exists():
        ok &= _run_for(today.isoformat())

    # Main job: tomorrow's rashifal, released at schedule.rashifal.time tonight
    ok &= _run_for(tomorrow.isoformat())

    if not ok:
        sys.exit(1)
    log.info("Done.")


if __name__ == "__main__":
    main()
