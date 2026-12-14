from __future__ import annotations

import logging
import math
import subprocess
from pathlib import Path

from config.loader import get
from meditation.pipeline.models import MeditationMeta, MeditationPaths

log = logging.getLogger(__name__)

NATURE_SOUNDS_DIR = Path("meditation/nature_sounds")


def _ffmpeg(args: list[str]) -> None:
    cmd = [get("paths.ffmpeg", "ffmpeg")] + args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed:\n{result.stderr[-2000:]}")


def _nature_path(sound: str) -> Path | None:
    """Find a nature sound file by category name."""
    if sound == "none" or not sound:
        return None
    folder = NATURE_SOUNDS_DIR / sound
    if folder.exists():
        files = list(folder.glob("*.mp3")) + list(folder.glob("*.wav"))
        if files:
            return files[0]
    direct = NATURE_SOUNDS_DIR / f"{sound}.mp3"
    if direct.exists():
        return direct
    log.warning("Nature sound %r not found in %s — skipping mix", sound, NATURE_SOUNDS_DIR)
    return None


def pitch_shift(src: Path, dst: Path, target_hz: float, source_hz: float = 440.0) -> None:
    """Pitch-shift audio to target_hz while keeping the same tempo."""
    ratio = target_hz / source_hz
    # asetrate changes pitch + speed; atempo corrects speed back to normal
    sr = get("meditation.audio.sample_rate", 44100)
    _ffmpeg([
        "-y", "-i", str(src),
        "-af", f"asetrate={sr}*{ratio},aresample={sr},atempo={1/ratio}",
        str(dst),
    ])
    log.info("Pitch shifted %s → %.0fHz → %s", src.name, target_hz, dst.name)


def mix_nature(music: Path, nature: Path, dst: Path, nature_db: float = -18.0) -> None:
    """Mix quiet nature sounds under the music track (music length wins)."""
    _ffmpeg([
        "-y",
        "-i", str(music),
        "-stream_loop", "-1", "-i", str(nature),
        "-filter_complex",
        f"[1:a]volume={nature_db}dB[nat];[0:a][nat]amix=inputs=2:duration=first[out]",
        "-map", "[out]",
        "-c:a", "libmp3lame", "-b:a", "192k",
        str(dst),
    ])


def _get_duration(src: Path) -> float:
    """Return audio duration in seconds via ffprobe."""
    ffprobe = get("paths.ffprobe", "ffprobe")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(src)],
        capture_output=True, text=True,
    )
    return float(result.stdout.strip())


def loop_to_duration(src: Path, dst: Path, duration_seconds: int) -> None:
    """Loop src audio to duration_seconds with crossfade at each boundary.

    Ambient tracks typically fade out to silence at the end — any loop
    technique that replays the file will include that silence.  The fix is
    to overlap the tail of one copy with the head of the next using
    acrossfade, so the transition is always smooth regardless of the source.
    """
    crossfade = get("meditation.audio.crossfade_seconds", 4.0)
    audio_dur = _get_duration(src)
    effective_dur = max(audio_dur - crossfade, 1.0)
    # ceil ensures we always reach the target; no -t so the last copy plays in full
    n_copies = min(math.ceil(duration_seconds / effective_dur), 60)

    # Build: [0:a][1:a]acrossfade=d=4[cf1]; [cf1][2:a]acrossfade=d=4[cf2]; ...
    inputs: list[str] = []
    for _ in range(n_copies):
        inputs += ["-i", str(src)]

    filters: list[str] = []
    prev = "[0:a]"
    for i in range(1, n_copies):
        label = f"[cf{i}]"
        filters.append(
            f"{prev}[{i}:a]acrossfade=d={crossfade}:c1=tri:c2=tri{label}"
        )
        prev = label

    _ffmpeg([
        "-y", *inputs,
        "-filter_complex", ";".join(filters),
        "-map", prev,
        "-c:a", "libmp3lame", "-b:a", "192k",
        str(dst),
    ])
    actual_dur = _get_duration(dst)
    log.info(
        "Crossfade-looped %s (%dx) → %.1f min (target %.1f min) → %s",
        src.name, n_copies, actual_dur / 60, duration_seconds / 60, dst.name,
    )


def process_audio(meta: MeditationMeta, paths: MeditationPaths, force: bool = False) -> Path:
    """Full audio processing chain: optional pitch shift → nature mix → loop."""
    if not force and paths.loop_audio.exists():
        log.info("Cache hit — loop_audio for %s", meta.name)
        return paths.loop_audio

    if not paths.audio.exists():
        raise FileNotFoundError(f"Audio not found: {paths.audio}")

    paths.ensure()
    duration_sec = int(meta.duration_hours * 3600)
    tmp = paths.generated_dir / "_tmp_audio.mp3"
    current = paths.audio

    # Step 1: pitch shift if requested
    if meta.target_hz and meta.target_hz != 440.0:
        shifted = paths.generated_dir / "_shifted.mp3"
        pitch_shift(current, shifted, meta.target_hz)
        current = shifted

    # Step 2: mix nature sounds if requested
    nature = _nature_path(meta.nature_sound)
    if nature:
        mixed = paths.generated_dir / "_mixed.mp3"
        # Mix: loop both, cut to one pass of music, then loop that combined track
        _ffmpeg([
            "-y", "-i", str(current),
            "-stream_loop", "-1", "-i", str(nature),
            "-filter_complex",
            f"[1:a]volume={get('meditation.audio.nature_db', -18)}dB[nat];"
            f"[0:a][nat]amix=inputs=2:duration=first[out]",
            "-map", "[out]",
            "-c:a", "libmp3lame", "-b:a", "192k",
            str(mixed),
        ])
        current = mixed
        log.info("Mixed nature sound: %s", nature.name)

    # Step 3: loop to full duration
    loop_to_duration(current, paths.loop_audio, duration_sec)

    # Cleanup temp files
    for f in [tmp, paths.generated_dir / "_shifted.mp3", paths.generated_dir / "_mixed.mp3"]:
        if f.exists() and f != paths.loop_audio:
            try:
                f.unlink()
            except Exception:
                pass

    log.info("Audio ready: %s (%.1f hrs)", paths.loop_audio.name, meta.duration_hours)
    return paths.loop_audio
