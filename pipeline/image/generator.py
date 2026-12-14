"""
pipeline/image/generator.py

Generates 5 scene images per verse using AI-generated prompts from the LLM step.

Backends:
  - AzureOpenAIBackend  → active now (gpt-image-2-1)
  - FluxBackend         → stub, swap in when FLUX.1 Dev is running

Backend is selected from config: image.backend = "azure_openai" | "flux"
Output: generated/chNN/vNN/scene_01.png … scene_05.png  (1080x1920 portrait)
"""

from __future__ import annotations

import base64
import json
import logging
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path

from config.loader import get
from pipeline.models import GeneratedContent, ScenePrompt, Verse, VersePaths

log = logging.getLogger(__name__)

# Style suffix appended to every scene prompt
_STYLE_SUFFIX = (
    "Indian epic art, Rajput miniature influence, Tanjore influence, "
    "high detail, cinematic lighting, jewel tones, no text or letters in the image"
)


# ── Abstract backend ──────────────────────────────────────────────────────────

class ImageBackend(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> bytes:
        """Generate one image and return raw PNG/JPEG bytes."""


# ── OpenAI image backend (direct API + Azure) ─────────────────────────────────

class AzureOpenAIBackend(ImageBackend):
    def __init__(self) -> None:
        self._api_key = get("image.azure_openai.api_key", "")
        self._api_base = get("image.azure_openai.api_base", "").rstrip("/")
        self._model = get("image.azure_openai.model", "gpt-image-2")
        self._quality = get("image.azure_openai.quality", "low")
        self._size = get("image.azure_openai.size", "1024x1536")

        if not self._api_key or not self._api_base:
            raise ValueError("Set OPENAI_API_KEY and OPENAI_API_BASE in .env")

        # Detect direct OpenAI vs Azure by base URL
        self._is_azure = "azure" in self._api_base or "cognitiveservices" in self._api_base

    def generate(self, prompt: str, retries: int = 3) -> bytes:
        if self._is_azure:
            api_version = get("image.azure_openai.api_version", "2024-02-01")
            url = (
                f"{self._api_base}/openai/deployments/{self._model}"
                f"/images/generations?api-version={api_version}"
            )
            headers = {"Content-Type": "application/json", "api-key": self._api_key}
            payload = json.dumps({"prompt": prompt, "n": 1, "size": self._size}).encode()
        else:
            url = f"{self._api_base}/v1/images/generations"
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"}
            payload = json.dumps({"model": self._model, "prompt": prompt, "n": 1, "size": self._size, "quality": self._quality}).encode()

        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            req = urllib.request.Request(url, data=payload, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    result = json.loads(r.read())
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code >= 500 and attempt < retries:
                    wait = 15 * attempt
                    log.warning("OpenAI HTTP %d (attempt %d/%d) — retrying in %ds",
                                exc.code, attempt, retries, wait)
                    time.sleep(wait)
                    last_error = exc
                    continue
                raise RuntimeError(f"OpenAI HTTP {exc.code}: {body[:400]}") from exc

            items = result.get("data", [])
            if not items:
                raise RuntimeError(f"No data in OpenAI response: {list(result.keys())}")

            item = items[0]
            if item.get("b64_json"):
                return base64.b64decode(item["b64_json"])
            if item.get("url"):
                with urllib.request.urlopen(item["url"], timeout=60) as r:
                    return r.read()

            raise RuntimeError(f"No image data in response item: {list(item.keys())}")

        raise RuntimeError("OpenAI image generation failed after all retries") from last_error


# ── FLUX backend (stub) ───────────────────────────────────────────────────────

class FluxBackend(ImageBackend):
    """
    Stub for FLUX.1 Dev via a local ComfyUI or diffusers API server.
    Set up steps:
      1. Install FLUX.1 Dev weights locally
      2. Start ComfyUI or a diffusers FastAPI wrapper on port 7860
      3. Set image.backend = "flux" in config/settings.yaml
      4. Implement the POST call below matching your server's API
    """

    def __init__(self) -> None:
        self._api_url = get("image.flux.api_url", "http://localhost:7860").rstrip("/")
        self._steps = get("image.flux.steps", 30)
        self._guidance = get("image.flux.guidance_scale", 3.5)
        self._width = get("image.width", 1080)
        self._height = get("image.height", 1920)

    def generate(self, prompt: str) -> bytes:
        raise NotImplementedError(
            "FluxBackend is not yet implemented. "
            "Set up FLUX.1 Dev server and implement the API call here, "
            "or switch image.backend back to 'azure_openai' in settings.yaml."
        )


# ── Backend factory ───────────────────────────────────────────────────────────

def _get_backend() -> ImageBackend:
    backend = get("image.backend", "azure_openai")
    if backend == "azure_openai":
        return AzureOpenAIBackend()
    if backend == "flux":
        return FluxBackend()
    raise ValueError(f"Unknown image backend: {backend!r}. Choose 'azure_openai' or 'flux'.")


# ── Main image generator ──────────────────────────────────────────────────────

class ImageGenerator:
    def __init__(self) -> None:
        self._backend = _get_backend()
        self._rate_limit_wait = 7  # seconds between requests (API rate limit)

    def generate_all(
        self,
        verse: Verse,
        content: GeneratedContent,
        paths: VersePaths,
        force: bool = False,
    ) -> list[Path]:
        """Generate scene images for a verse (count set by image.images_per_verse)."""
        paths.ensure()
        saved: list[Path] = []
        limit = get("image.images_per_verse", 5)
        scenes = content.scene_prompts[:limit]

        for scene in scenes:
            out_path = paths.scene_image(scene.index)

            if not force and out_path.exists():
                log.info("Cache hit — scene %d/%d exists for %s", scene.index, limit, verse.id)
                saved.append(out_path)
                continue

            prompt = _build_prompt(scene)
            log.info(
                "Generating scene %d/%d for %s — %s…",
                scene.index,
                limit,
                verse.id,
                scene.description[:60],
            )

            img_bytes = self._backend.generate(prompt)
            out_path.write_bytes(img_bytes)
            log.info(
                "Saved scene %d: %s (%d KB)",
                scene.index,
                out_path.name,
                len(img_bytes) // 1024,
            )
            saved.append(out_path)

            # Rate-limit pause between images (skip after last)
            if scene.index < len(content.scene_prompts):
                log.debug("Rate-limit pause %ds", self._rate_limit_wait)
                time.sleep(self._rate_limit_wait)

        return saved

    def generate_one(
        self,
        verse: Verse,
        scene: ScenePrompt,
        paths: VersePaths,
        force: bool = False,
    ) -> Path:
        """Generate a single scene image."""
        paths.ensure()
        out_path = paths.scene_image(scene.index)

        if not force and out_path.exists():
            log.info("Cache hit — scene %d exists for %s", scene.index, verse.id)
            return out_path

        prompt = _build_prompt(scene)
        log.info("Generating scene %d for %s", scene.index, verse.id)
        img_bytes = self._backend.generate(prompt)
        out_path.write_bytes(img_bytes)
        log.info("Saved: %s (%d KB)", out_path.name, len(img_bytes) // 1024)
        return out_path


# ── Prompt builder ────────────────────────────────────────────────────────────

def _build_prompt(scene: ScenePrompt) -> str:
    desc = scene.description.strip()
    # Avoid duplicate style suffix if LLM already included it
    if "no text or letters" not in desc.lower():
        desc = f"{desc}, {_STYLE_SUFFIX}"
    return desc


# ── Convenience function ──────────────────────────────────────────────────────

def generate_images(
    verse: Verse,
    content: GeneratedContent,
    paths: VersePaths,
    force: bool = False,
) -> list[Path]:
    """Top-level helper used by main.py."""
    return ImageGenerator().generate_all(verse, content, paths, force=force)
