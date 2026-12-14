"""
Fetch all 18 chapters of Bhagavad Gita from the gita/gita GitHub dataset.
No API key required — downloads static JSON files from GitHub.

Usage:
  python fetch_gita_data.py              # all 18 chapters
  python fetch_gita_data.py --chapters 2 3   # specific chapters only
  python fetch_gita_data.py --force      # re-generate even if file exists

Output: data/chapter1.json … data/chapter18.json
"""

import io
import json
import sys
import argparse
import requests
from pathlib import Path
from collections import defaultdict

# Force UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DATA_DIR = Path("data")
VERSE_URL = "https://raw.githubusercontent.com/gita/gita/master/data/verse.json"
TRANS_URL = "https://raw.githubusercontent.com/gita/gita/master/data/translation.json"

VERSE_COUNTS = {
    1: 47, 2: 72, 3: 43, 4: 42, 5: 29, 6: 47,
    7: 30, 8: 28, 9: 34, 10: 42, 11: 55, 12: 20,
    13: 35, 14: 27, 15: 20, 16: 24, 17: 28, 18: 78,
}


def download(url: str, label: str) -> list:
    print(f"Downloading {label}...")
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    data = r.json()
    print(f"  Got {len(data)} records.")
    return data


def build_chapter_files(verses: list, translations: list, chapters: list, force: bool):
    # Index Hindi translations by verse_id (pick first/shortest Hindi translation)
    hindi_by_verse = {}
    english_by_verse = {}
    for t in translations:
        vid = t.get("verse_id")
        lang = t.get("lang", "")
        desc = t.get("description", "").strip()
        if lang == "hindi" and vid not in hindi_by_verse:
            hindi_by_verse[vid] = desc
        if lang == "english" and vid not in english_by_verse:
            english_by_verse[vid] = desc

    # Group verses by chapter
    by_chapter = defaultdict(list)
    for v in verses:
        by_chapter[v["chapter_number"]].append(v)

    DATA_DIR.mkdir(exist_ok=True)

    for ch in chapters:
        out = DATA_DIR / f"chapter{ch}.json"
        if out.exists() and not force:
            print(f"Chapter {ch} — already exists, skipping (use --force to overwrite).")
            continue

        ch_verses = sorted(by_chapter.get(ch, []), key=lambda v: v["verse_number"])
        if not ch_verses:
            print(f"Chapter {ch} — no data found!")
            continue

        slokas = []
        for v in ch_verses:
            vid = v["id"]
            sanskrit = v.get("text", "").strip()
            transliteration = v.get("transliteration", "").strip()
            hindi = hindi_by_verse.get(vid, "")
            english = english_by_verse.get(vid, "")
            slokas.append({
                "chapter": ch,
                "verse": v["verse_number"],
                "sanskrit": sanskrit,
                "transliteration": transliteration,
                "hindi": hindi,
                "english": english,
            })

        out.write_text(json.dumps(slokas, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Chapter {ch} — saved {len(slokas)} verses -> {out}")

        # Preview first verse
        if slokas:
            s = slokas[0]
            print(f"  Sanskrit:   {s['sanskrit'][:80]}")
            print(f"  Translit.:  {s['transliteration'][:80]}")
            print(f"  Hindi:      {s['hindi'][:80]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chapters", nargs="+", type=int,
                        default=list(range(2, 19)),
                        help="Chapters to generate (default: 2-18, skips ch1 which exists)")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing chapter files")
    args = parser.parse_args()

    verses = download(VERSE_URL, "verse.json (all 701 verses)")
    translations = download(TRANS_URL, "translation.json (all translations)")

    print()
    build_chapter_files(verses, translations, args.chapters, args.force)
    print("\nDone.")


if __name__ == "__main__":
    main()
