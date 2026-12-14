"""
bhajan/pipeline/detector.py

Picks the best Short clip window from the bhajan audio.

Preferred: verse-aligned — Whisper timestamps every doha/chaupai (align.py),
then the clip is the highest-energy run of COMPLETE consecutive verses that
fits the Short length limits. No more cuts in the middle of a chaupai.

Fallback (no lyrics / low alignment confidence): the original librosa RMS
sliding-window peak, with start/end snapped to nearby energy valleys so the
cut at least lands on a musical phrase boundary.

Results cached as clips.json so detection only runs once per bhajan.
"""

from __future__ import annotations

import json
import logging

import numpy as np

from config.loader import get
from bhajan.pipeline.models import BhajanMeta, BhajanPaths, ClipSpec

log = logging.getLogger(__name__)

_DEFAULT_CLIP_DUR = 32   # seconds — fallback mode only


def detect_clips(
    paths: BhajanPaths,
    meta: BhajanMeta | None = None,
    force: bool = False,
) -> list[ClipSpec]:
    if not force and paths.clips_json.exists():
        log.info("Cache hit — clips.json for %s", paths.name)
        raw = json.loads(paths.clips_json.read_text(encoding="utf-8"))
        return [ClipSpec(**c) for c in raw]

    try:
        import librosa
    except ImportError as exc:
        raise ImportError(
            "librosa is required for clip detection. "
            "Run: pip install librosa soundfile"
        ) from exc

    log.info("Loading audio for clip detection: %s", paths.audio)
    y, sr = librosa.load(str(paths.audio), sr=22050, mono=True)
    total = len(y) / sr
    hop = 512
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    frame_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    log.info("Audio total duration: %.1fs", total)

    clip = None
    if meta is not None and get("bhajan.align.enabled", True):
        try:
            clip = _verse_aligned_clip(meta, paths, rms, frame_times, force=force)
        except ImportError as exc:
            log.warning("%s — falling back to energy detection", exc)
        except Exception as exc:
            log.warning(
                "Verse alignment failed (%s) — falling back to energy detection", exc
            )

    if clip is None:
        clip = _energy_clip(rms, frame_times, total)

    clips = [clip]
    log.info(
        "Clip — %s: %.1f–%.1fs (%.1fs)",
        clip.label, clip.start_seconds,
        clip.start_seconds + clip.duration_seconds, clip.duration_seconds,
    )

    paths.ensure()
    paths.clips_json.write_text(
        json.dumps([c.model_dump() for c in clips], indent=2),
        encoding="utf-8",
    )
    return clips


# ── Verse-aligned selection ────────────────────────────────────────────────────

def _mean_rms(rms: np.ndarray, frame_times: np.ndarray, start: float, end: float) -> float:
    a = int(np.searchsorted(frame_times, start))
    b = max(a + 1, int(np.searchsorted(frame_times, end)))
    return float(np.mean(rms[a:b]))


def _verse_aligned_clip(
    meta: BhajanMeta,
    paths: BhajanPaths,
    rms: np.ndarray,
    frame_times: np.ndarray,
    force: bool = False,
) -> ClipSpec | None:
    from bhajan.pipeline.align import align_verses

    spans = align_verses(meta, paths, force=force)
    if not spans:
        return None

    lo = float(get("bhajan.align.clip_min_seconds", 20))
    hi = float(get("bhajan.align.clip_max_seconds", 58))

    # Best-energy run of consecutive aligned verses within [lo, hi]
    best: tuple[float, float, float, str] | None = None  # (energy, start, end, text)
    for i in range(len(spans)):
        for j in range(i, len(spans)):
            # runs must be consecutive verses — a dropped verse breaks the run
            if spans[j].index - spans[i].index != j - i:
                break
            start, end = spans[i].start_seconds, spans[j].end_seconds
            dur = end - start
            if dur > hi:
                break
            if dur < lo:
                continue
            energy = _mean_rms(rms, frame_times, start, end)
            if best is None or energy > best[0]:
                best = (energy, start, end, spans[i].text)

    if best is None:
        log.warning(
            "No run of complete verses fits %d–%ds — falling back", int(lo), int(hi)
        )
        return None

    energy, start, end, text = best
    log.info(
        "Verse-aligned clip: %.1f–%.1fs starting at %r (RMS %.4f)",
        start, end, text, energy,
    )
    return ClipSpec(
        index=1, label="verses",
        start_seconds=round(start, 2),
        duration_seconds=round(end - start, 2),
    )


# ── Fallback: energy peak + valley snapping ───────────────────────────────────

def _snap_to_valley(
    t: float, rms: np.ndarray, frame_times: np.ndarray, radius: float = 4.0
) -> float:
    """Move boundary t to the lowest-energy moment within ±radius seconds —
    a musical gap between phrases, so the cut doesn't land mid-phrase."""
    a = int(np.searchsorted(frame_times, max(0.0, t - radius)))
    b = int(np.searchsorted(frame_times, t + radius))
    if b <= a:
        return t
    return float(frame_times[a + int(np.argmin(rms[a:b]))])


def _energy_clip(rms: np.ndarray, frame_times: np.ndarray, total: float) -> ClipSpec:
    clip_dur = float(get("bhajan.clip_duration_seconds", _DEFAULT_CLIP_DUR))
    hop_dur = frame_times[1] - frame_times[0] if len(frame_times) > 1 else 0.023
    frames_per_clip = max(1, int(clip_dur / hop_dur))

    search_start = clip_dur + 5.0
    search_end = total - clip_dur - 5.0
    start = search_start if search_end > search_start else 0.0

    if search_end > search_start:
        f_start = int(np.searchsorted(frame_times, search_start))
        f_end = int(np.searchsorted(frame_times, search_end))
        best_score, best_frame = -1.0, f_start
        for f in range(f_start, max(f_start + 1, f_end - frames_per_clip + 1)):
            score = float(np.mean(rms[f: f + frames_per_clip]))
            if score > best_score:
                best_score, best_frame = score, f
        start = float(frame_times[min(best_frame, len(frame_times) - 1)])
        log.info("Energy window at %.1fs (RMS %.4f)", start, best_score)

    # Snap both boundaries to nearby energy valleys
    end = min(start + clip_dur, total)
    s2 = _snap_to_valley(start, rms, frame_times)
    e2 = _snap_to_valley(end, rms, frame_times)
    min_dur = get("composer.short.min_duration", 25)
    max_dur = get("composer.short.max_duration", 60)
    if min_dur <= (e2 - s2) <= max_dur:
        start, end = s2, e2
        log.info("Snapped to valleys: %.1f–%.1fs", start, end)

    return ClipSpec(
        index=1, label="chorus",
        start_seconds=round(start, 2),
        duration_seconds=round(end - start, 2),
    )
