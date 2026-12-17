import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from Python.Whisper.Transcription.transcriber import Transcriber
from Python.Whisper.Transcription.whisper_engine import WhisperEngine
from Python.Whisper.Transcription.ws_manager import ConnectionManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

manager = ConnectionManager()
engine = WhisperEngine()
transcriber = Transcriber(engine=engine, on_text=manager.broadcast_threadsafe)


@asynccontextmanager
async def lifespan(app: FastAPI):
    manager.set_event_loop(asyncio.get_running_loop())
    engine.load()
    yield
    transcriber.stop()


app = FastAPI(title="TeacherLiveCaption ASR Engine", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health_check() -> dict[str, str]:
    return {"status": "online", "engine": "Faster-Whisper (Local Int8)"}


@app.post("/start")
def start_record() -> dict[str, str]:
    transcriber.start()
    return {"status": "recording"}


@app.post("/stop")
def stop_record() -> dict[str, str]:
    transcriber.stop()
    return {"status": "stopped"}


@app.post("/discard")
def discard_record() -> dict[str, str]:
    transcriber.clear_data()
    manager.broadcast_threadsafe("")
    return {"status": "cleared"}


@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket) -> None:
    """WebSocket endpoint that streams live transcription updates to clients."""
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)
