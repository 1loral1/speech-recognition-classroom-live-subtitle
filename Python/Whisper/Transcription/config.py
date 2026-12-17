from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL_DIR = Path(__file__).parent.parent / "Model"


@dataclass(frozen=True)
class AudioConfig:
    """Configuration for microphone capture and streaming audio buffering."""

    rate: int = 16000
    chunk: int = 1024
    channels: int = 1
    sample_width: int = 2  # 16-bit PCM
    step_seconds: float = 0.2
    min_seconds: float = 0.5
    max_seconds: float = 5.0
    pause_seconds: float = 0.8
    device: int | str | None = None

    @property
    def step_frames(self) -> int:
        return int(self.step_seconds * self.rate)


@dataclass(frozen=True)
class WhisperConfig:
    """Configuration for Faster-Whisper model loading and inference."""

    model_size: str = "small"
    language: str = "id"
    compute_type: str = "int8"
    beam_size: int = 1
    repetition_penalty: float = 1.1
    vad_filter: bool = True
    device: str = "auto"  # "auto", "cuda", or "cpu"
    model_dir: Path = field(default_factory=lambda: DEFAULT_MODEL_DIR)
