"""
bhajan/approve.py — Step 2 of the review-queue workflow.

Promotes the chosen take from bhajan/review/{name}/ into bhajan/input/{name}/
and immediately runs the full bhajan pipeline (LLM → images → video → upload).

Uploads go out UNLISTED (bhajan.youtube.privacy) — review the result on
YouTube, then make it public in YouTube Studio.

Usage (from project root):
  python -m bhajan.approve hanuman-chalisa 3
  python -m bhajan.approve hanuman-chalisa 3 --no-run   # stage only, run later
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import shutil
import subprocess

REVIEW_ROOT = Path("bhajan") / "review"
INPUT_ROOT = Path("bhajan") / "input"


def main() -> None:
    parser = argparse.ArgumentParser(description="Approve a bhajan take and run the pipeline")
    parser.add_argument("name", help="Bhajan name (folder in bhajan/review/)")
    parser.add_argument("take", type=int, help="Take number to approve (see takes.json)")
    parser.add_argument(
        "--no-run", action="store_true",
        help="Only stage the audio into bhajan/input/, don't run the pipeline",
    )
    args = parser.parse_args()

    review_dir = REVIEW_ROOT / args.name
    matches = sorted(review_dir.glob(f"take{args.take}_*.*")) if review_dir.exists() else []
    matches = [m for m in matches if m.suffix != ".json"]
    if not matches:
        available = sorted(p.name for p in review_dir.glob("take*.*")) \
            if review_dir.exists() else []
        raise SystemExit(
            f"Take {args.take} not found in {review_dir}\n"
            f"Available: {', '.join(available) or '(none — run bhajan.generate first)'}"
        )
    chosen = matches[0]

    input_dir = INPUT_ROOT / args.name
    input_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(chosen, input_dir / "audio.mp3")
    meta_src = review_dir / "meta.yaml"
    if meta_src.exists():
        shutil.copy2(meta_src, input_dir / "meta.yaml")

    print(f"Approved {chosen.name} → {input_dir / 'audio.mp3'}")

    if args.no_run:
        print(f"Staged only. Run when ready:\n  python bhajan/main.py --bhajan {args.name}")
        return

    print("Running full bhajan pipeline (uploads will be UNLISTED for review)…\n")
    result = subprocess.run(
        [sys.executable, str(Path("bhajan") / "main.py"), "--bhajan", args.name],
    )
    if result.returncode == 0:
        print("\nPipeline finished. Review the unlisted videos on YouTube, "
              "then make them public in YouTube Studio.")
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
