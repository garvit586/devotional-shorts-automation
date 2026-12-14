"""
compile_chapter.py — Concatenate all verse Shorts into a full chapter video.

Usage:
  python compile_chapter.py --chapter 1
  python compile_chapter.py --chapter 1 --force   # re-concat even if output exists

Expects:
  outputs/shorts/short_ch01_v01.mp4
  outputs/shorts/short_ch01_v02.mp4
  ...

Output:
  outputs/chapters/chapter1_complete.mp4
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from config.loader import get, load_settings
from pipeline.composer.ffmpeg import _ffmpeg, _ffprobe, _win

log = logging.getLogger("compile_chapter")


def _setup_logging() -> None:
    level = getattr(logging, get("logging.level", "INFO"))
    fmt   = get("logging.format", "%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    logging.basicConfig(level=level, format=fmt, handlers=[logging.StreamHandler(sys.stdout)])


def _probe_duration(path: Path) -> float:
    r = subprocess.run(
        [_ffprobe(), "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", _win(path)],
        capture_output=True, text=True,
    )
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def _collect_shorts(chapter: int) -> list[Path]:
    shorts_dir = Path(get("paths.outputs_dir", "outputs")) / "shorts"
    pattern = f"short_ch{chapter:02d}_v*.mp4"
    found = sorted(shorts_dir.glob(pattern))
    return found


def compile_chapter(chapter: int, force: bool = False) -> Path | None:
    chapters_dir = Path(get("paths.outputs_dir", "outputs")) / "chapters"
    chapters_dir.mkdir(parents=True, exist_ok=True)
    out = chapters_dir / f"chapter{chapter}_complete.mp4"

    if not force and out.exists():
        log.info("Chapter video already exists: %s", out)
        return out

    shorts = _collect_shorts(chapter)
    if not shorts:
        log.error(
            "No shorts found for chapter %d. "
            "Run: python main.py --chapter %d  first.",
            chapter, chapter,
        )
        return None

    print(f"\n{'='*60}")
    print(f"  Compiling Chapter {chapter} — {len(shorts)} verse Shorts")
    print(f"{'='*60}")
    for s in shorts:
        dur = _probe_duration(s)
        print(f"  + {s.name}  ({dur:.1f}s)")

    # Write concat list
    concat_list = chapters_dir / f"chapter{chapter}_concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{_win(s)}'" for s in shorts),
        encoding="utf-8",
    )

    print(f"\n  Concatenating {len(shorts)} clips…")
    result = subprocess.run(
        [
            _ffmpeg(), "-y",
            "-f", "concat", "-safe", "0",
            "-i", _win(concat_list),
            "-c", "copy",
            "-movflags", "+faststart",
            _win(out),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )

    concat_list.unlink(missing_ok=True)  # clean up temp file

    if result.returncode != 0:
        log.error("Concat failed (rc=%d): %s", result.returncode, result.stderr[-400:])
        return None

    total_dur = _probe_duration(out)
    print(f"\n{'='*60}")
    print(f"  Chapter {chapter} video ready!")
    print(f"  Output:   {out}")
    print(f"  Duration: {total_dur/60:.1f} minutes  ({total_dur:.0f}s)")
    print(f"  Verses:   {len(shorts)}")
    print(f"{'='*60}\n")
    return out


def main() -> None:
    _setup_logging()
    load_settings()

    parser = argparse.ArgumentParser(description="Compile all verse Shorts into a chapter video")
    parser.add_argument("--chapter", type=int, required=True, help="Chapter number")
    parser.add_argument("--force", action="store_true", help="Recompile even if output exists")
    args = parser.parse_args()

    result = compile_chapter(args.chapter, force=args.force)
    sys.exit(0 if result else 1)


if __name__ == "__main__":
    main()
