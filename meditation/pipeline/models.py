from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel


class PipelineStatus(str, Enum):
    pending = "pending"
    visual_done = "visual_done"
    audio_done = "audio_done"
    llm_done = "llm_done"
    video_done = "video_done"
    uploaded = "uploaded"
    failed = "failed"


class MeditationMeta(BaseModel):
    name: str
    title: str = ""
    mood: str = "calming"
    style: str = "ambient"
    type: str = "ambient"           # ambient | bhajan
    target_hz: Optional[float] = None   # 432 | 528 | 741 | None = no shift
    nature_sound: str = "none"      # birds | river | rain | forest | none
    duration_hours: float = 1.5
    search_query: str = ""
    tags: list[str] = []


class MeditationPaths(BaseModel):
    name: str

    model_config = {"arbitrary_types_allowed": True}

    @property
    def input_dir(self) -> Path:
        return Path("meditation/input") / self.name

    @property
    def audio(self) -> Path:
        return self.input_dir / "audio.mp3"

    @property
    def meta_yaml(self) -> Path:
        return self.input_dir / "meta.yaml"

    @property
    def generated_dir(self) -> Path:
        return Path("meditation/generated") / self.name

    @property
    def visual_video(self) -> Path:
        return self.generated_dir / "visual.mp4"

    @property
    def visual_photo(self) -> Path:
        return self.generated_dir / "visual.jpg"

    @property
    def loop_audio(self) -> Path:
        return self.generated_dir / "loop_audio.mp3"

    @property
    def final_video(self) -> Path:
        return self.generated_dir / "final_video.mp4"

    @property
    def metadata_json(self) -> Path:
        return self.generated_dir / "metadata.json"

    @property
    def thumbnail(self) -> Path:
        return self.generated_dir / "thumbnail.jpg"

    @property
    def upload_log(self) -> Path:
        return self.generated_dir / "upload.json"

    def ensure(self) -> None:
        self.generated_dir.mkdir(parents=True, exist_ok=True)

    def visual(self) -> Optional[Path]:
        """Return whichever visual asset exists (video preferred over photo)."""
        if self.visual_video.exists():
            return self.visual_video
        if self.visual_photo.exists():
            return self.visual_photo
        return None


class MeditationSpec(BaseModel):
    meta: MeditationMeta
    paths: MeditationPaths
    status: PipelineStatus = PipelineStatus.pending
    video_url: str = ""
    error: str = ""

    model_config = {"arbitrary_types_allowed": True}
