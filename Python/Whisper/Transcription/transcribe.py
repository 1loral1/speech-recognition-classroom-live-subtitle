import os
import threading
import queue
import subprocess
from pathlib import Path
import traceback
import wave

import numpy as np
import torch
import sounddevice as sd
from faster_whisper import WhisperModel

RATE = 16000 # Hz
CHUNK = 1024
STEP_SECONDS = 0.2
MAX_SECONDS = 5
MIN_SECONDS = 0.5 
PAUSE_SECONDS = 0.8
SAMPLE_WIDTH = 2 # 16 bit

CHANNELS = 1 # mono

MODEL_DIR = Path(__file__).parent.parent / "Model"

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"loaded device with {device}")

# can later change biar bisa change models from frontend maybe
model = WhisperModel(
    "small",
    device=device,
    compute_type="int8",
    download_root=str(MODEL_DIR),
)

class Transcriber:
    def __init__(self, on_text,
                rate=RATE, chunk=CHUNK,
                step_seconds=STEP_SECONDS,
                max_seconds=MAX_SECONDS,
                min_seconds=MIN_SECONDS,
                pause_seconds=PAUSE_SECONDS,
                audio_device=None,
                on_error=None):
        self.rate = rate
        self.chunk = chunk
        self.step_seconds = step_seconds
        self.max_seconds = max_seconds
        self.min_seconds = min_seconds
        self.pause_seconds = pause_seconds
        self.step = int(step_seconds * rate)
        self.on_text = on_text
        self.on_error = on_error
        self.audio_device = audio_device

        self.thread = None
        self.recording = False
        self.audio_queue = queue.Queue()
        self.frames = []
        self.full_text = ""
        self.buffer = np.zeros(0, dtype=np.float32)   # the bucket
        self.new_frames = 0 

    # starts the recording process
    def start(self):
        if self.recording:
            return
        if self.thread is not None:
            self.thread.join()
        self.recording = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # stops record, but audio, transcription still exists
    def stop(self):
        self.recording = False

    # clear the current audio, transcription
    def clear_data(self):
        self.recording = False
        if self.thread is not None:
            self.thread.join()
        self.thread = None
        self.audio_queue = queue.Queue()
        self.frames = []
        self.full_text = ""
        self.buffer = np.zeros(0, dtype=np.float32)
        self.new_frames = 0

    # get the current audio
    def get_audio(self):
        frames = list(self.frames)
        if not frames:
            print("no audio to save")
            return None
        pcm = np.concatenate(frames)
        # temporary name, change to timestamp later
        OUTPUT_FILE = "./recordedAudio.wav"
        with wave.open(OUTPUT_FILE, 'wb') as f:
            f.setnchannels(CHANNELS)
            f.setsampwidth(SAMPLE_WIDTH)
            f.setframerate(self.rate)
            f.writeframes(pcm.tobytes())
        print("recording saved")

    def change_audio_device(self, device):
        self.audio_device = device

    def _on_audio(self, indata, frames, time_info, status):
        self.audio_queue.put(indata[:, 0].copy())

    def _keep_audio(self, audio: np.ndarray):
        #                   half the memory
        self.frames.append((np.clip(audio, -1, 1) * 32767).astype(np.int16))

    def _loop(self):
        try:
            with sd.InputStream(
                    samplerate=self.rate,
                    channels=CHANNELS,
                    dtype="float32",
                    blocksize=self.chunk,
                    device=self.audio_device,
                    callback=self._on_audio,
                ):
                print("recording start")
    
                while self.recording:
                    try:
                        chunks = [self.audio_queue.get(timeout=0.5)]
                    except queue.Empty:
                        continue
        
                    while not self.audio_queue.empty():
                        chunks.append(self.audio_queue.get_nowait())
        
                    new_audio = np.concatenate(chunks)
                    self._keep_audio(new_audio)
                    self.buffer = np.concatenate([self.buffer, new_audio])
                    self.new_frames += len(new_audio)
        
                    duration = len(self.buffer) / self.rate
                    if self.new_frames < self.step or duration < self.min_seconds:
                        continue
                    self.new_frames = 0
        
                    text, last_end = self._transcribe(self.buffer, prev_text=self.full_text[-200:])
        
                    if not text:
                        self.buffer = self.buffer[-self.rate:]
                        continue
        
                    paused = (duration - last_end) >= PAUSE_SECONDS
                    too_long = duration >= self.max_seconds
        
                    if paused or too_long:
                        self.full_text += text + " "
                        self.buffer = np.zeros(0, dtype=np.float32)
                        self.on_text(self.full_text)
                    else:
                        self.on_text(self.full_text + text)

            # recording finished, transcribe remaining audio in queue
            leftovers = []
            while not self.audio_queue.empty():
                leftovers.append(self.audio_queue.get_nowait())
            if leftovers:
                last_audio = np.concatenate(leftovers)
                self._keep_audio(last_audio)
                self.buffer = np.concatenate([self.buffer, last_audio])

            if len(self.buffer) > 0:
                text, _ = self._transcribe(self.buffer, prev_text=self.full_text[-200:])
                if text:
                    self.full_text += text + " "
                    self.on_text(self.full_text)

            # empty buffer after loop ends
            self.buffer = np.zeros(0, dtype=np.float32)
            self.new_frames = 0
            print("Stopped.")

        except Exception as e:
            self.recording = False
            traceback.print_exc()
            if self.on_error:
                self.on_error(e)

    # unimplemented
    # def _good_segment(self, s):
    #     if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
    #         return False 
    #     if s.compression_ratio > 2.4:
    #         return False 
    #     if s.avg_logprob < -1.5:
    #         return False
    #     return True

    def _transcribe(self, audio: np.ndarray, prev_text=""):
        segments, _ = model.transcribe(
            audio,
            language="id",
            vad_filter=True,
            beam_size=1,
            initial_prompt=prev_text or None,
            repetition_penalty=1.1,
        )

        segments = list(segments)
        if len(segments) <= 0:
            return "", 0
        text = " ".join(s.text.strip() for s in segments).strip()
        last_end = segments[-1].end
        return text, last_end