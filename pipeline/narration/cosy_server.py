"""
pipeline/narration/cosy_server.py

Lightweight FastAPI server wrapping CosyVoice 2 for Hindi TTS narration.
Run this from CosyVoice's own venv (NOT the pipeline venv):

  (CosyVoice checked out next to this repo)
  cd ..\\CosyVoice
  venv\\Scripts\\python.exe ..\\devotional-shorts-automation\\pipeline\\narration\\cosy_server.py

  OR on WSL/Linux:
  cd ../CosyVoice
  venv/bin/python ../devotional-shorts-automation/pipeline/narration/cosy_server.py

Server starts on http://0.0.0.0:9880
Test: curl http://localhost:9880/health
"""

from __future__ import annotations

import io
import logging
import os
import sys
import wave
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

# ── CUDA_HOME: satisfy transformers' nvcc check using fake nvcc ───────────────
# transformers checks that CUDA_HOME/bin/nvcc exists at import time.
# CosyVoice uses pre-compiled CUDA ops so no real compilation happens.
_FAKE_NVCC = Path.home() / ".local" / "cuda-fake" / "bin" / "nvcc"
if not _FAKE_NVCC.exists():
    _FAKE_NVCC.parent.mkdir(parents=True, exist_ok=True)
    _FAKE_NVCC.write_text(
        "#!/bin/bash\necho 'nvcc: NVIDIA (R) Cuda compiler driver'\n"
        "echo 'release 12.1, V12.1.105'\n"
    )
    _FAKE_NVCC.chmod(0o755)
os.environ.setdefault("CUDA_HOME", str(_FAKE_NVCC.parent.parent))

# ── CosyVoice path setup ──────────────────────────────────────────────────────
COSY_ROOT = Path(__file__).parent.parent.parent.parent / "CosyVoice"
# Resolve: <repo>/pipeline/narration/cosy_server.py → ../../../../CosyVoice
if not COSY_ROOT.exists():
    COSY_ROOT = Path(__file__).resolve().parent.parent.parent.parent / "CosyVoice"

for p in [str(COSY_ROOT), str(COSY_ROOT / "third_party" / "Matcha-TTS")]:
    if p not in sys.path:
        sys.path.insert(0, p)

MODEL_DIR = str(COSY_ROOT / "pretrained_models" / "CosyVoice2-0.5B")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("cosy_server")

# ── Model (loaded once at startup) ───────────────────────────────────────────

_model = None

def _get_model():
    global _model
    if _model is None:
        log.info("Loading CosyVoice2 model from %s ...", MODEL_DIR)
        from cosyvoice.cli.cosyvoice import AutoModel
        _model = AutoModel(model_dir=MODEL_DIR)
        log.info("Model loaded. Sample rate: %d Hz", _model.sample_rate)
        spks = _model.list_available_spks()
        log.info("Available SFT speakers: %s", spks)
    return _model


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(title="CosyVoice 2 TTS Server", version="1.0")


class TTSRequest(BaseModel):
    text: str
    speaker: str = "中文女"    # SFT built-in speaker
    reference_audio: str = ""  # path to WAV for cross-lingual voice cloning
    language: str = "hi"


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_DIR}


@app.post("/tts", response_class=Response)
def tts(req: TTSRequest):
    """Generate speech via cross-lingual synthesis. Returns WAV audio bytes."""
    try:
        import torch, torchaudio
        model = _get_model()
        chunks = []

        # Pick reference audio: explicit > bundled asset
        ref_audio = req.reference_audio
        if not ref_audio or not Path(ref_audio).exists():
            ref_audio = str(COSY_ROOT / "asset" / "zero_shot_prompt.wav")

        if not Path(ref_audio).exists():
            raise HTTPException(
                status_code=500,
                detail=f"Reference audio not found: {ref_audio}. "
                       "Place a WAV file at CosyVoice/asset/zero_shot_prompt.wav"
            )

        log.info("inference_cross_lingual — ref=%s, text=%d chars", Path(ref_audio).name, len(req.text))
        for result in model.inference_cross_lingual(req.text, ref_audio, stream=False):
            chunks.append(result["tts_speech"])

        if not chunks:
            raise HTTPException(status_code=500, detail="CosyVoice returned no audio")

        audio = torch.cat(chunks, dim=-1)
        buf = io.BytesIO()
        torchaudio.save(buf, audio, model.sample_rate, format="wav")
        wav_bytes = buf.getvalue()

        duration = audio.shape[-1] / model.sample_rate
        log.info("Generated %.1fs of audio for %d chars", duration, len(req.text))
        return Response(content=wav_bytes, media_type="audio/wav")

    except Exception as exc:
        log.error("TTS failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    port = int(os.environ.get("COSY_PORT", 9880))
    log.info("Starting CosyVoice 2 TTS server on port %d", port)
    log.info("CosyVoice root: %s", COSY_ROOT)
    log.info("Model dir: %s", MODEL_DIR)
    uvicorn.run(app, host="0.0.0.0", port=port)
