"""
bhajan/pipeline/align.py

Whisper word-level alignment of the generated bhajan audio against the known
lyrics, producing start/end timestamps for every verse (stanza).

Used by the clip detector to cut Shorts on complete doha/chaupai boundaries
instead of mid-verse, and doubles as a sung-lyrics quality check.

Pipeline:
  1. faster-whisper transcribes the audio with word timestamps (cached to
     alignment.json — transcription is the expensive part).
  2. Lyrics are split into verses (blank-line stanzas; [section] tags dropped).
  3. Both sides are normalized to a rough phonetic Latin form (Devanagari is
     transliterated), then a dynamic-programming alignment maps every expected
     lyric word to a transcribed word.
  4. Each verse gets a time span + match confidence; low-confidence verses are
     dropped so the detector can fall back gracefully.
"""

from __future__ import annotations

import json
import logging
import re
from difflib import SequenceMatcher
from pathlib import Path

from pydantic import BaseModel

from config.loader import get
from bhajan.pipeline.models import BhajanMeta, BhajanPaths

log = logging.getLogger(__name__)


class VerseSpan(BaseModel):
    index: int              # 1-based verse (stanza) number
    text: str               # first line of the verse, for logs/captions
    start_seconds: float
    end_seconds: float
    match_ratio: float      # fraction of the verse's words that aligned

    @property
    def duration(self) -> float:
        return self.end_seconds - self.start_seconds


# ── Text normalization ─────────────────────────────────────────────────────────

# Rough Devanagari → Latin map — for fuzzy matching only, not display.
_DEV_MAP = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
    "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ं": "n", "ः": "h", "ँ": "n", "्": "",
}

_FOLDS = [("aa", "a"), ("ee", "i"), ("ii", "i"), ("oo", "u"), ("uu", "u"),
          ("w", "v"), ("ph", "f")]


def _normalize(word: str) -> str:
    out = []
    for ch in word:
        if ch in _DEV_MAP:
            out.append(_DEV_MAP[ch])
        elif ch.isascii() and ch.isalpha():
            out.append(ch.lower())
    s = "".join(out)
    for a, b in _FOLDS:
        s = s.replace(a, b)
    return s


def parse_verses(lyrics: str) -> list[list[str]]:
    """Split lyrics into stanzas (word lists). [section] tags are dropped."""
    text = re.sub(r"^\s*\[[^\]]*\]\s*$", "", lyrics, flags=re.MULTILINE)
    verses = []
    for block in re.split(r"\n\s*\n", text):
        words = block.split()
        if words:
            verses.append(words)
    return verses


# ── Transcription (cached) ─────────────────────────────────────────────────────

def _alignment_cache(paths: BhajanPaths) -> Path:
    return paths.generated_dir / "alignment.json"


def transcribe_words(paths: BhajanPaths, force: bool = False) -> list[dict]:
    """Word-level transcription: [{"text", "start", "end"}, …]. Cached."""
    cache = _alignment_cache(paths)
    if not force and cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        if data.get("words"):
            log.info("Cache hit — alignment.json for %s", paths.name)
            return data["words"]

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ImportError(
            "faster-whisper is required for verse alignment. "
            "Run: pip install faster-whisper"
        ) from exc

    model_size = get("bhajan.align.whisper_model", "small")
    device = get("bhajan.align.device", "auto")

    # CUDA errors (missing cuBLAS/cuDNN DLLs) surface during transcription, not
    # model load — so the whole transcribe must be inside the fallback loop.
    # vad_filter stays OFF: VAD treats sung vocals over instruments as
    # non-speech and silently drops whole verses.
    attempts = [(device, "default")] if device != "cpu" else []
    attempts.append(("cpu", "int8"))

    words: list[dict] | None = None
    for dev, ctype in attempts:
        try:
            log.info(
                "Transcribing %s with faster-whisper (%s on %s)…",
                paths.audio.name, model_size, dev,
            )
            model = WhisperModel(model_size, device=dev, compute_type=ctype)
            segments, _info = model.transcribe(
                str(paths.audio), language="hi", word_timestamps=True, vad_filter=False,
            )
            words = [
                {"text": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)}
                for seg in segments
                for w in (seg.words or [])
                if w.word.strip()
            ]
            break
        except Exception as exc:
            log.warning("Whisper on %r failed: %s", dev, exc)
    if words is None:
        raise RuntimeError("faster-whisper transcription failed on all devices")
    log.info("Transcribed %d words", len(words))

    paths.ensure()
    cache.write_text(json.dumps({"words": words}, ensure_ascii=False, indent=2),
                     encoding="utf-8")
    return words


# ── DP alignment ───────────────────────────────────────────────────────────────

def _align_words(
    expected: list[str], transcribed: list[str]
) -> list[tuple[int, int]]:
    """Global alignment (Needleman-Wunsch style) between two word sequences.

    Returns matched (expected_idx, transcribed_idx) pairs where similarity was
    good enough to count as the same word.
    """
    exp = [_normalize(w) for w in expected]
    trs = [_normalize(w) for w in transcribed]
    n, m = len(exp), len(trs)
    GAP = -0.4

    # score[i][j]: best score for exp[:i] vs trs[:j]
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    move = [[0] * (m + 1) for _ in range(n + 1)]  # 1=diag 2=up(skip exp) 3=left(skip trs)
    for i in range(1, n + 1):
        score[i][0] = i * GAP
        move[i][0] = 2
    for j in range(1, m + 1):
        score[0][j] = j * GAP
        move[0][j] = 3

    for i in range(1, n + 1):
        e = exp[i - 1]
        for j in range(1, m + 1):
            sim = SequenceMatcher(None, e, trs[j - 1]).ratio() if e and trs[j - 1] else 0.0
            diag = score[i - 1][j - 1] + (sim if sim >= 0.5 else sim - 0.5)
            up = score[i - 1][j] + GAP
            left = score[i][j - 1] + GAP
            best = max(diag, up, left)
            score[i][j] = best
            move[i][j] = 1 if best == diag else (2 if best == up else 3)

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        mv = move[i][j]
        if mv == 1:
            e, t = exp[i - 1], trs[j - 1]
            if e and t and SequenceMatcher(None, e, t).ratio() >= 0.5:
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif mv == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def align_verses(
    meta: BhajanMeta, paths: BhajanPaths, force: bool = False
) -> list[VerseSpan]:
    """Timestamp every verse of the lyrics in the audio. Returns only verses
    whose word-match confidence clears bhajan.align.min_verse_match."""
    lyrics = (meta.gen_lyrics or meta.lyrics or "").strip()
    if not lyrics:
        log.info("No lyrics in meta — verse alignment unavailable")
        return []

    verses = parse_verses(lyrics)
    if not verses:
        return []

    words = transcribe_words(paths, force=force)
    if not words:
        return []

    # Flatten expected words, remembering verse ownership
    expected: list[str] = []
    verse_of: list[int] = []
    for vi, vwords in enumerate(verses):
        expected.extend(vwords)
        verse_of.extend([vi] * len(vwords))

    pairs = _align_words(expected, [w["text"] for w in words])
    min_match = float(get("bhajan.align.min_verse_match", 0.5))

    spans: list[VerseSpan] = []
    last_end = 0.0
    for vi, vwords in enumerate(verses):
        matched = [(ei, ti) for ei, ti in pairs if verse_of[ei] == vi]
        ratio = len(matched) / len(vwords)
        if ratio < min_match:
            log.warning(
                "Verse %d (%r…) matched only %.0f%% — dropped",
                vi + 1, " ".join(vwords[:4]), ratio * 100,
            )
            continue
        start = max(0.0, words[matched[0][1]]["start"] - 0.2)
        end = words[matched[-1][1]]["end"] + 0.4
        if start < last_end:          # keep spans monotonic
            start = last_end
        if end <= start:
            continue
        last_end = end
        spans.append(VerseSpan(
            index=vi + 1,
            text=" ".join(vwords[:6]),
            start_seconds=round(start, 2),
            end_seconds=round(end, 2),
            match_ratio=round(ratio, 3),
        ))

    log.info("Aligned %d/%d verses", len(spans), len(verses))
    return spans
