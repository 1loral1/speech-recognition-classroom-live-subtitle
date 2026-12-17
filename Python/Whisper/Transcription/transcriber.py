import logging
import queue
import threading
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np
import sounddevice as sd

from Python.Whisper.Transcription.config import AudioConfig
from Python.Whisper.Transcription.whisper_engine import WhisperEngine

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_FILE = Path("./recordedAudio.wav")
CONTEXT_CHAR_LIMIT = 200


class Transcriber:
    """Captures microphone audio in a background thread and streams live transcriptions."""

    def __init__(
        self,
        engine: WhisperEngine,
        on_text: Callable[[str], None],
        audio_config: AudioConfig | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self.engine = engine
        self.on_text = on_text
        self.config = audio_config or AudioConfig()
        self.on_error = on_error

        self.audio_device: int | str | None = self.config.device
        self._thread: threading.Thread | None = None
        self._recording = False
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self._frames: list[np.ndarray] = []
        self._full_text = ""
        self._buffer = np.zeros(0, dtype=np.float32)
        self._new_frames = 0

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def full_text(self) -> str:
        return self._full_text

    def start(self) -> None:
        """Start capturing microphone audio and transcribing in a background thread."""
        if self._recording:
            return
        if self._thread is not None:
            self._thread.join()

        self._recording = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop recording while keeping the accumulated audio and transcript."""
        self._recording = False

    def clear_data(self) -> None:
        """Stop recording and discard all accumulated audio and transcript text."""
        self._recording = False
        if self._thread is not None:
            self._thread.join()

        self._thread = None
        self._audio_queue = queue.Queue()
        self._frames = []
        self._full_text = ""
        self._reset_buffer()

    def save_audio(self, output_path: Path = DEFAULT_OUTPUT_FILE) -> Path | None:
        """Save all recorded audio frames to a 16-bit PCM WAV file."""
        frames = list(self._frames)
        if not frames:
            logger.info("No audio frames to save")
            return None

        pcm = np.concatenate(frames)
        with wave.open(str(output_path), "wb") as wav_file:
            wav_file.setnchannels(self.config.channels)
            wav_file.setsampwidth(self.config.sample_width)
            wav_file.setframerate(self.config.rate)
            wav_file.writeframes(pcm.tobytes())

        logger.info("Recording saved to %s", output_path)
        return output_path

    def change_audio_device(self, device: int | str | None) -> None:
        """Select the input audio device for subsequent recordings."""
        self.audio_device = device

    def _on_audio(
        self, indata: np.ndarray, frames: int, time_info: object, status: object
    ) -> None:
        if status:
            logger.warning("Audio input stream status: %s", status)
        self._audio_queue.put(indata[:, 0].copy())

    def _keep_audio(self, audio: np.ndarray) -> None:
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        self._frames.append(pcm16)

    def _reset_buffer(self) -> None:
        self._buffer = np.zeros(0, dtype=np.float32)
        self._new_frames = 0

    def _drain_audio_queue(self, timeout: float = 0.5) -> np.ndarray | None:
        """Block briefly for the next chunk, then drain any additional queued chunks."""
        try:
            chunks = [self._audio_queue.get(timeout=timeout)]
        except queue.Empty:
            return None

        while not self._audio_queue.empty():
            chunks.append(self._audio_queue.get_nowait())

        return np.concatenate(chunks)

    def _process_buffer(self) -> None:
        """Run Whisper on the current buffer and emit interim or finalized text."""
        duration = len(self._buffer) / self.config.rate
        if (
            self._new_frames < self.config.step_frames
            or duration < self.config.min_seconds
        ):
            return

        self._new_frames = 0
        prev_context = self._full_text[-CONTEXT_CHAR_LIMIT:]
        text, last_end = self.engine.transcribe(self._buffer, prev_text=prev_context)

        if not text:
            # Keep only the most recent 1s of silence so the buffer doesn't grow unbounded.
            self._buffer = self._buffer[-self.config.rate :]
            return

        paused = (duration - last_end) >= self.config.pause_seconds
        too_long = duration >= self.config.max_seconds

        if paused or too_long:
            self._full_text += text + " "
            self._buffer = np.zeros(0, dtype=np.float32)
            self.on_text(self._full_text)
        else:
            self.on_text(self._full_text + text)

    def _flush_remaining_audio(self) -> None:
        """Drain and transcribe any leftover audio after recording stops."""
        leftovers: list[np.ndarray] = []
        while not self._audio_queue.empty():
            leftovers.append(self._audio_queue.get_nowait())

        if leftovers:
            last_audio = np.concatenate(leftovers)
            self._keep_audio(last_audio)
            self._buffer = np.concatenate([self._buffer, last_audio])

        if len(self._buffer) > 0:
            prev_context = self._full_text[-CONTEXT_CHAR_LIMIT:]
            text, _ = self.engine.transcribe(self._buffer, prev_text=prev_context)
            if text:
                self._full_text += text + " "
                self.on_text(self._full_text)

    def _run_loop(self) -> None:
        try:
            with sd.InputStream(
                samplerate=self.config.rate,
                channels=self.config.channels,
                dtype="float32",
                blocksize=self.config.chunk,
                device=self.audio_device,
                callback=self._on_audio,
            ):
                logger.info("Recording started")
                while self._recording:
                    new_audio = self._drain_audio_queue()
                    if new_audio is None:
                        continue

                    self._keep_audio(new_audio)
                    self._buffer = np.concatenate([self._buffer, new_audio])
                    self._new_frames += len(new_audio)
                    self._process_buffer()

            self._flush_remaining_audio()
            self._reset_buffer()
            logger.info("Recording stopped")
        except Exception as exc:
            self._recording = False
            logger.exception("Error in transcription loop: %s", exc)
            if self.on_error:
                self.on_error(exc)
