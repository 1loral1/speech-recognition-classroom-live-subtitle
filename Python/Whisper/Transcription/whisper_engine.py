import logging

import numpy as np
import torch
from faster_whisper import WhisperModel

from Python.Whisper.Transcription.config import WhisperConfig

logger = logging.getLogger(__name__)


class WhisperEngine:
    """Wraps Faster-Whisper model loading and audio transcription."""

    def __init__(self, config: WhisperConfig | None = None) -> None:
        self.config = config or WhisperConfig()
        self._model: WhisperModel | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _resolve_device(self) -> str:
        if self.config.device != "auto":
            return self.config.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> None:
        """Load the Whisper model into memory if not already loaded."""
        if self._model is not None:
            return

        device = self._resolve_device()
        logger.info(
            "Loading Faster-Whisper model '%s' on %s (compute_type=%s)",
            self.config.model_size,
            device,
            self.config.compute_type,
        )
        self._model = WhisperModel(
            self.config.model_size,
            device=device,
            compute_type=self.config.compute_type,
            download_root=str(self.config.model_dir),
        )
        logger.info("Whisper model ready")

    def transcribe(
        self, audio: np.ndarray, prev_text: str = ""
    ) -> tuple[str, float]:
        """Transcribe a float32 mono audio array and return (text, last_segment_end)."""
        if self._model is None:
            self.load()

        assert self._model is not None
        segments, _ = self._model.transcribe(
            audio,
            language=self.config.language,
            vad_filter=self.config.vad_filter,
            beam_size=self.config.beam_size,
            initial_prompt=prev_text or None,
            repetition_penalty=self.config.repetition_penalty,
        )

        segment_list = list(segments)
        if not segment_list:
            return "", 0.0

        text = " ".join(seg.text.strip() for seg in segment_list).strip()
        last_end = float(segment_list[-1].end)
        return text, last_end
