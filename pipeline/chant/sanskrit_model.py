"""
pipeline/chant/sanskrit_model.py

Generates Sanskrit chant audio using rverma0631/Sanskrit_TTS (HuggingFace)
then mixes with tanpura drone + reverb via FFmpeg.

Drop-in replacement for ace_step.py — same generate_chant() interface.
"""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config.loader import get
from pipeline.models import Verse, VersePaths

log = logging.getLogger(__name__)

# ── Model singleton ───────────────────────────────────────────────────────────

_model     = None
_tokenizer = None
_snac      = None


def _load_models():
    global _model, _tokenizer, _snac
    if _model is not None:
        return _model, _tokenizer, _snac

    model_id = get("sanskrit_tts.model_id", "rverma0631/Sanskrit_TTS")
    device   = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Loading Sanskrit TTS model %s on %s …", model_id, device)

    _model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    _model.eval()
    _tokenizer = AutoTokenizer.from_pretrained(model_id)

    from snac import SNAC
    snac_id = get("sanskrit_tts.snac_model_id", "hubertsiuzdak/snac_24khz")
    log.info("Loading SNAC codec %s …", snac_id)
    _snac = SNAC.from_pretrained(snac_id).eval().to("cpu")

    log.info("Sanskrit TTS models ready (device=%s)", device)
    return _model, _tokenizer, _snac


# ── Audio synthesis ───────────────────────────────────────────────────────────

def _redistribute_codes(code_list: list, snac_model) -> torch.Tensor:
    layer_1, layer_2, layer_3 = [], [], []
    for i in range((len(code_list) + 1) // 7):
        layer_1.append(code_list[7*i])
        layer_2.append(code_list[7*i+1] - 4096)
        layer_3.append(code_list[7*i+2] - 2*4096)
        layer_3.append(code_list[7*i+3] - 3*4096)
        layer_2.append(code_list[7*i+4] - 4*4096)
        layer_3.append(code_list[7*i+5] - 5*4096)
        layer_3.append(code_list[7*i+6] - 6*4096)
    codes = [
        torch.tensor(layer_1).unsqueeze(0),
        torch.tensor(layer_2).unsqueeze(0),
        torch.tensor(layer_3).unsqueeze(0),
    ]
    return snac_model.decode(codes)


def _synthesize_wav(text: str, max_new_tokens: int | None = None) -> tuple[np.ndarray, int]:
    """Run Sanskrit TTS inference. Returns (audio_array, sample_rate)."""
    model, tokenizer, snac = _load_models()
    device = next(model.parameters()).device

    voice  = get("sanskrit_tts.voice_id", 1070)
    prompt = f"{voice}: {text}"

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    start_tok = torch.tensor([[128259]], dtype=torch.int64)
    end_toks   = torch.tensor([[128009, 128260]], dtype=torch.int64)
    input_ids  = torch.cat([start_tok, input_ids, end_toks], dim=1).to(device)
    attn_mask  = torch.ones_like(input_ids)

    tokens = max_new_tokens or get("sanskrit_tts.max_new_tokens", 2400)
    log.info("Generating Sanskrit TTS (%d chars, max_new_tokens=%d) …", len(text), tokens)
    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            repetition_penalty=1.1,
            eos_token_id=128258,
            use_cache=True,
        )

    indices = (generated == 128257).nonzero(as_tuple=True)
    if len(indices[1]) > 0:
        generated = generated[:, indices[1][-1].item() + 1:]

    row = generated[0]
    row = row[row != 128258]
    row_len = (row.size(0) // 7) * 7
    code_list = [t.item() - 128266 for t in row[:row_len]]

    audio = _redistribute_codes(code_list, snac)
    audio_np = audio.detach().squeeze().cpu().numpy()
    return _apply_chant_style(audio_np, 24000)


def _apply_chant_style(audio_np: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Slow tempo + pitch shift to match Vedic chanting style."""
    try:
        import librosa
        tempo_rate = get("sanskrit_tts.tempo_rate", 0.80)   # 0.80 = 20% slower
        pitch_steps = get("sanskrit_tts.pitch_steps", -2)   # semitones lower

        audio_np = audio_np.astype(np.float32)
        if tempo_rate != 1.0:
            audio_np = librosa.effects.time_stretch(audio_np, rate=tempo_rate)
        if pitch_steps != 0:
            audio_np = librosa.effects.pitch_shift(audio_np, sr=sr, n_steps=pitch_steps)
        log.info("Chant style applied: tempo=%.2f, pitch=%+d semitones", tempo_rate, pitch_steps)
    except ImportError:
        log.warning("librosa not installed — skipping chant style. pip install librosa")
    return audio_np, sr


# ── FFmpeg mix ────────────────────────────────────────────────────────────────

def _get_ffmpeg() -> str:
    import sys
    cfg = get("paths.ffmpeg", "ffmpeg")
    if sys.platform == "win32":
        return cfg
    s = cfg.replace("\\", "/")
    m = re.match(r"^([a-zA-Z]):/?(.*)", s)
    return f"/mnt/{m.group(1).lower()}/{m.group(2)}" if m else s


def _mix_chant(tts_wav: Path, out_mp3: Path) -> None:
    """Mix TTS voice with tanpura drone + reverb, save as MP3."""
    ffmpeg  = _get_ffmpeg()
    tanpura = Path(get("paths.assets_dir", "assets")) / "music" / "tanpura.mp3"
    vol     = get("sanskrit_tts.voice_volume", 2.5)

    if tanpura.exists():
        filter_complex = (
            f"[0:a]volume={vol},aecho=0.8:0.9:40|60:0.3|0.2[voice];"
            f"[1:a]volume=0.2,aloop=loop=-1:size=2147483647[drone];"
            f"[voice][drone]amix=inputs=2:duration=first:normalize=0[out]"
        )
        cmd = [
            ffmpeg, "-y",
            "-i", str(tts_wav),
            "-i", str(tanpura),
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-ar", "44100", "-ac", "2",
            "-q:a", "2",
            str(out_mp3),
        ]
        log.info("Mixing TTS + tanpura drone …")
    else:
        log.warning("Tanpura drone not found at %s — reverb only", tanpura)
        filter_complex = f"[0:a]volume={vol},aecho=0.8:0.9:40|60:0.3|0.2[out]"
        cmd = [
            ffmpeg, "-y",
            "-i", str(tts_wav),
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-ar", "44100", "-ac", "2",
            "-q:a", "2",
            str(out_mp3),
        ]

    subprocess.run(cmd, check=True, capture_output=True)


# ── Sanskrit text cleaner ─────────────────────────────────────────────────────

def _clean_sanskrit(verse: Verse) -> str:
    text = verse.sanskrit
    text = re.sub(r"\|\|\d+-\d+\|\|", "", text)   # remove ||1-1|| markers
    text = re.sub(r"।।[\d\.\-]+।।", "", text)      # remove ।।1.1।। markers (ch2+ format)
    text = re.sub(r"\|", "", text)                  # remove single | separators
    text = text.replace("\n", " ")                  # newlines → space (model stops at \n)
    return " ".join(text.split())                   # normalize whitespace


# ── Main chant generator ──────────────────────────────────────────────────────

def _expected_min_seconds(text: str) -> float:
    """Minimum acceptable chant duration based on text length.
    Sanskrit chanting is ~2 syllables/sec; each char ≈ 0.5 syllables.
    A 40-char verse should produce at least 8s of audio.
    """
    return max(4.0, len(text) * 0.20)


class SanskritTTSChant:
    def generate(self, verse: Verse, paths: VersePaths, force: bool = False) -> Path:
        out = paths.chant_audio
        if not force and out.exists():
            log.info("Cache hit — chant exists for %s", verse.id)
            return out

        paths.ensure()
        text = _clean_sanskrit(verse)
        log.info("Generating Sanskrit chant for %s …", verse.id)

        max_tokens = get("sanskrit_tts.max_new_tokens", 2400)
        min_secs   = _expected_min_seconds(text)
        # Accept anything within 10% of the target instead of a hard cutoff —
        # more max_new_tokens doesn't reliably produce longer audio (the model
        # stops at its own EOS token regardless of budget), so a near-miss like
        # 15.1s vs a 15.8s target isn't worth an extra ~60-90s GPU retry for.
        accept_secs = min_secs * 0.90

        for attempt in range(1, 4):          # up to 3 tries
            audio_np, sr = _synthesize_wav(text, max_new_tokens=max_tokens)
            duration = len(audio_np) / sr

            if duration >= accept_secs:
                log.info("Chant duration %.1fs — OK (target %.1fs)", duration, min_secs)
                break

            log.warning(
                "Chant too short: %.1fs < %.1fs (90%% of %.1fs target) for %d-char text "
                "(attempt %d/3) — retrying with %d tokens …",
                duration, accept_secs, min_secs, len(text), attempt, int(max_tokens * 1.5),
            )
            max_tokens = int(max_tokens * 1.5)
        else:
            log.error(
                "Chant still too short (%.1fs) after 3 attempts for %s.",
                duration, verse.id,
            )

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_wav = Path(f.name)
        sf.write(str(tmp_wav), audio_np, sr)

        try:
            _mix_chant(tmp_wav, out)
        finally:
            tmp_wav.unlink(missing_ok=True)

        log.info("Chant saved: %s (%.1fs, %d KB)", out, duration, out.stat().st_size // 1024)
        return out


# ── Convenience function (same interface as ace_step.py) ─────────────────────

def generate_chant(verse: Verse, paths: VersePaths, force: bool = False) -> Path:
    return SanskritTTSChant().generate(verse, paths, force=force)
