from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field
from config.loader import get


# ── Raw verse from data/chapterN.json ─────────────────────────────────────────

class Verse(BaseModel):
    chapter: int
    verse: int
    sanskrit: str
    transliteration: str
    hindi: str = ""          # raw Hindi meaning from API
    english: str = ""

    @property
    def id(self) -> str:
        return f"ch{self.chapter:02d}_v{self.verse:02d}"

    @property
    def label_hindi(self) -> str:
        hindi_digits = {"0":"०","1":"१","2":"२","3":"३","4":"४",
                        "5":"५","6":"६","7":"७","8":"८","9":"९"}
        ch = "".join(hindi_digits[c] for c in str(self.chapter))
        vs = "".join(hindi_digits[c] for c in str(self.verse))
        return f"भगवद्गीता  |  अध्याय {ch}  ·  श्लोक {vs}"


# ── LLM-generated content (Gemini output) ────────────────────────────────────

class ScenePrompt(BaseModel):
    index: int                           # 1-5
    description: str                     # full image prompt
    duration_seconds: float = 4.0        # how long this scene appears in video


class GeneratedContent(BaseModel):
    chapter: int
    verse: int
    hook_line: str = ""                  # 1 punchy Hindi line shown in first 2s
    hindi_meaning: str                   # 2-3 sentence Hindi meaning
    narration_script: str                # Hindi narration for TTS (15-20s worth)
    life_lesson: str                     # 1-2 sentence practical lesson
    scene_prompts: list[ScenePrompt] = Field(default_factory=list)  # 5 scenes

    @property
    def verse_id(self) -> str:
        return f"ch{self.chapter:02d}_v{self.verse:02d}"


# ── Paths for a single verse's generated assets ───────────────────────────────

class VersePaths(BaseModel):
    verse_id: str
    base_dir: Path

    @property
    def content_json(self) -> Path:
        return self.base_dir / "content.json"

    @property
    def hook_audio(self) -> Path:
        return self.base_dir / "hook.wav"

    @property
    def chant_audio(self) -> Path:
        return self.base_dir / "chant.mp3"

    @property
    def narration_audio(self) -> Path:
        return self.base_dir / "narration.wav"

    def scene_image(self, index: int) -> Path:
        return self.base_dir / f"scene_{index:02d}.png"

    @property
    def scene_images(self) -> list[Path]:
        limit = get("image.images_per_verse", 5)
        return [self.scene_image(i) for i in range(1, limit + 1)]

    @property
    def short_video(self) -> Path:
        return self.base_dir / "short.mp4"

    def ensure(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)

    model_config = {"arbitrary_types_allowed": True}


# ── Short video spec (input to composer) ─────────────────────────────────────

class PipelineStatus(str, Enum):
    pending = "pending"
    content_done = "content_done"
    chant_done = "chant_done"
    narration_done = "narration_done"
    images_done = "images_done"
    short_done = "short_done"
    failed = "failed"


class ShortSpec(BaseModel):
    verse: Verse
    content: GeneratedContent
    paths: VersePaths
    status: PipelineStatus = PipelineStatus.pending
    error: Optional[str] = None
    metadata: Optional[VideoMetadata] = None

    model_config = {"arbitrary_types_allowed": True}


# ── YouTube video metadata (Gemini-generated) ─────────────────────────────────

class VideoMetadata(BaseModel):
    title: str
    description: str
    tags: list[str] = Field(default_factory=list)
    category_id: str = "22"             # 22=People & Blogs, 27=Education
    pinned_comment: str = ""

    @property
    def verse_id(self) -> str:
        return ""


# ── Chapter compilation spec ──────────────────────────────────────────────────

class ChapterSpec(BaseModel):
    chapter: int
    verse_shorts: list[Path]             # ordered list of short_ch{N}_v{N}.mp4
    output_path: Path

    model_config = {"arbitrary_types_allowed": True}
