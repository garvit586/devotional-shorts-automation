from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


# ── Bhajan input metadata (from meta.yaml or inferred from folder name) ────────

class BhajanMeta(BaseModel):
    name: str                   # folder name — used as unique ID
    title: str = ""             # display title (e.g. "Hanuman Chalisa")
    deity: str = ""             # deity name (e.g. "Hanuman", "Krishna")
    mood: str = "devotional"    # mood/style hint for Gemini
    language: str = "Hindi"
    lyrics: str = ""            # optional — partial or full lyrics (plain, for LLM)
    gen_lyrics: str = ""        # optional — full lyrics with [verse] tags (as sung);
                                # used for verse alignment / ACE-Step generation


# ── Detected clip from the bhajan audio ───────────────────────────────────────

class ClipSpec(BaseModel):
    index: int                  # 1, 2, 3
    label: str                  # "intro" | "chorus" | "outro"
    start_seconds: float
    duration_seconds: float
    hook_text: str = ""         # LLM-generated overlay text for this Short


# ── File paths for one bhajan (all relative to project root) ──────────────────

class BhajanPaths(BaseModel):
    name: str
    root: Path = Field(default_factory=lambda: Path("bhajan"))

    @property
    def input_dir(self) -> Path:
        return self.root / "input" / self.name

    @property
    def audio(self) -> Path:
        return self.input_dir / "audio.mp3"

    @property
    def meta_yaml(self) -> Path:
        return self.input_dir / "meta.yaml"

    @property
    def generated_dir(self) -> Path:
        return self.root / "generated" / self.name

    @property
    def metadata_json(self) -> Path:
        return self.generated_dir / "metadata.json"

    @property
    def clips_json(self) -> Path:
        return self.generated_dir / "clips.json"

    def scene_image(self, index: int) -> Path:
        return self.generated_dir / f"scene_{index:02d}.png"

    def scene_stock_video(self, index: int) -> Path:
        return self.generated_dir / f"scene_{index:02d}_stock.mp4"

    def scene_stock_photo(self, index: int) -> Path:
        return self.generated_dir / f"scene_{index:02d}_stock.jpg"

    @property
    def full_video(self) -> Path:
        return self.generated_dir / "full_video.mp4"

    def short_video(self, index: int) -> Path:
        return self.generated_dir / f"short_{index:02d}.mp4"

    @property
    def thumbnail(self) -> Path:
        return self.generated_dir / "thumbnail.jpg"

    @property
    def upload_log(self) -> Path:
        return self.generated_dir / "upload.json"

    def ensure(self) -> None:
        self.generated_dir.mkdir(parents=True, exist_ok=True)

    model_config = {"arbitrary_types_allowed": True}


# ── One planned visual scene in the video sequence ────────────────────────────

class ScenePlan(BaseModel):
    type: str = "generate"      # "generate" (AI image) | "stock" (Pexels ambience)
    prompt: str = ""            # image prompt — used when type == "generate"
    query: str = ""             # stock search query — used when type == "stock"


# ── LLM-generated content for a bhajan ───────────────────────────────────────

class BhajanGeneratedContent(BaseModel):
    name: str

    # Main video metadata
    video_title: str
    video_description: str
    video_tags: list[str] = Field(default_factory=list)
    video_pinned_comment: str = ""

    # Per-short metadata (3 shorts)
    short_hooks: list[str] = Field(default_factory=list)   # 3 overlay lines
    short_titles: list[str] = Field(default_factory=list)  # 3 YouTube titles

    # Image prompts (landscape 1792×1024, Indian devotional art)
    scene_prompts: list[str] = Field(default_factory=list)  # legacy / generate-only prompts

    # Sequenced scene plan (narrative order; mix of AI-generated + stock ambience).
    # Empty on old cached metadata.json → downstream falls back to scene_prompts.
    scenes: list[ScenePlan] = Field(default_factory=list)


# ── Pipeline status ────────────────────────────────────────────────────────────

class PipelineStatus(str, Enum):
    pending          = "pending"
    llm_done         = "llm_done"
    images_done      = "images_done"
    video_done       = "video_done"
    video_uploaded   = "video_uploaded"
    clips_detected   = "clips_detected"
    shorts_done      = "shorts_done"
    shorts_uploaded  = "shorts_uploaded"
    failed           = "failed"


# ── Top-level spec (one bhajan end-to-end) ────────────────────────────────────

class BhajanSpec(BaseModel):
    meta: BhajanMeta
    paths: BhajanPaths
    content: Optional[BhajanGeneratedContent] = None
    clips: list[ClipSpec] = Field(default_factory=list)
    status: PipelineStatus = PipelineStatus.pending
    error: Optional[str] = None
    video_url: str = ""     # set after main video upload, injected into Shorts

    model_config = {"arbitrary_types_allowed": True}
