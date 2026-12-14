from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ── Static rashi reference data (data/rashis.json) ────────────────────────────

class Rashi(BaseModel):
    key: str            # "mesh", "vrishabh", ... — used for asset/audio filenames
    name_hindi: str      # "मेष"
    name_english: str    # "Aries"
    symbol: str          # "♈"


# ── Gemini call #1 — video script (drives narration + on-screen text) ────────

class RashiLine(BaseModel):
    rashi: str           # Hindi name as returned by Gemini, e.g. "मेष"
    text: str            # 12-18 word on-screen/narration line for this rashi


class RashifalScript(BaseModel):
    date: str
    hook: str
    script: str = ""     # full combined narration text — reference/caption only, not sent to TTS
    rashis: list[RashiLine] = Field(default_factory=list)
    cta: str = ""


# ── Gemini call #2 — rich per-rashi content (drives description only) ────────

class RashiDetail(BaseModel):
    rashi: str
    hook: str = ""
    script: str = ""
    career_business: str = ""
    money: str = ""
    love_family: str = ""
    health_wellbeing: str = ""
    lucky_color: str = ""
    lucky_number: str = ""
    advice: str = ""

    @field_validator("lucky_number", mode="before")
    @classmethod
    def _coerce_lucky_number(cls, v):
        # Gemini sometimes emits this as a JSON int (e.g. 9) instead of "9"
        return str(v) if isinstance(v, int) else v


class RashifalRichContent(BaseModel):
    date: str
    rashifal: list[RashiDetail] = Field(default_factory=list)


# ── Paths for one day's generated assets ──────────────────────────────────────

class RashifalPaths(BaseModel):
    date: str
    root: Path = Field(default_factory=lambda: Path("rashifal"))

    @property
    def generated_dir(self) -> Path:
        return self.root / "generated" / self.date

    @property
    def script_json(self) -> Path:
        return self.generated_dir / "script.json"

    @property
    def rich_content_json(self) -> Path:
        return self.generated_dir / "rich_content.json"

    @property
    def narration_dir(self) -> Path:
        return self.generated_dir / "narration"

    def narration_wav(self, key: str) -> Path:
        return self.narration_dir / f"{key}.wav"

    @property
    def metadata_json(self) -> Path:
        return self.generated_dir / "metadata.json"

    @property
    def short_video(self) -> Path:
        return self.generated_dir / "short.mp4"

    @property
    def thumbnail(self) -> Path:
        return self.generated_dir / "thumbnail.jpg"

    @property
    def upload_log(self) -> Path:
        return self.generated_dir / "upload.json"

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    def rashi_asset(self, key: str, index: int) -> Path:
        return self.assets_dir / key / f"img_{index:02d}.png"

    def rashi_assets(self, key: str) -> list[Path]:
        return [p for p in (self.assets_dir / key).glob("img_*.png")]

    def ensure(self) -> None:
        self.generated_dir.mkdir(parents=True, exist_ok=True)
        self.narration_dir.mkdir(parents=True, exist_ok=True)

    model_config = {"arbitrary_types_allowed": True}


# ── Pipeline status ────────────────────────────────────────────────────────────

class PipelineStatus(str, Enum):
    pending         = "pending"
    script_done     = "script_done"
    rich_done       = "rich_done"
    narration_done  = "narration_done"
    video_done      = "video_done"
    metadata_done   = "metadata_done"
    uploaded        = "uploaded"
    failed          = "failed"


# ── Top-level spec (one day's rashifal, end-to-end) ───────────────────────────

class RashifalSpec(BaseModel):
    date: str
    paths: RashifalPaths
    script: Optional[RashifalScript] = None
    rich: Optional[RashifalRichContent] = None
    status: PipelineStatus = PipelineStatus.pending
    error: Optional[str] = None
    video_url: str = ""

    model_config = {"arbitrary_types_allowed": True}
