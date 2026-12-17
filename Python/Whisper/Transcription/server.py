import asyncio
from contextlib import asynccontextmanager
import os
import wave
import io
import time
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from faster_whisper import WhisperModel

from Transcription.transcribe import Transcriber

event_loop: asyncio.AbstractEventLoop | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global event_loop
    event_loop = asyncio.get_running_loop()
    yield
    transcriber.stop()

app = FastAPI(title="TeacherLiveCaption ASR Engine", lifespan=lifespan)

# Path penyimpanan model lokal di dalam Docker volume
# MODEL_PATH = "/app/Python/Whisper/Model/models"
# os.makedirs(MODEL_PATH, exist_ok=True)

# print("Memuat Model Faster-Whisper (base)...")
# # Memuat model Faster-Whisper (100% Offline)
# model = WhisperModel("base", device="cpu", compute_type="int8", download_root=MODEL_PATH)
# print("Model Whisper Siap!")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        print(f"[WS] Client connected (active: {len(self.active_connections)})", flush=True)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
            print(f"[WS] Client disconnected (active: {len(self.active_connections)})", flush=True)

    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)

    async def broadcast(self, message: str):
        if not self.active_connections:
            print("[WS] Broadcast skipped: no active clients", flush=True)
            return
        for connection in list(self.active_connections):
            try:
                await connection.send_text(message)
            except Exception as e:
                print(f"[WS] Send error: {e}", flush=True)
                self.disconnect(connection)

def on_text(text: str):
    print(f"[TRANSCRIPT] {text}", flush=True)
    if event_loop is None:
        print("[WS] Broadcast skipped: event_loop is None", flush=True)
        return
    asyncio.run_coroutine_threadsafe(manager.broadcast(text), event_loop)

manager = ConnectionManager()
transcriber = Transcriber(on_text=on_text)

@app.get("/")
def health_check():
    return {"status": "online", "engine": "Faster-Whisper (Local Int8)"}

@app.post("/start")
def start_record():
    transcriber.start()

@app.post("/stop")
def stop_record():
    transcriber.stop()

@app.post("/discard")
def discard_record():
    transcriber.clear_data()
    on_text("")

# get current audio
# @app.get("/getcurrentaudio")

# change input device
# @app.post("/changedevice")

@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    """
    Endpoint WebSocket untuk mengembalikan teks transkripsi real-time.
    """
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)