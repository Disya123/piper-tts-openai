import os
import json
import time
import struct
import subprocess
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Header, Response, Query
from pydantic import BaseModel, Field
from urllib.request import urlretrieve
from urllib.error import URLError

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("piper-api")

app = FastAPI(title="Piper TTS API", description="OpenAI-compatible TTS API powered by Piper")

API_KEY = os.environ.get("API_KEY", "sk-piper")
MODELS_DIR = os.environ.get("MODELS_DIR", "/models")
NOISE_SCALE = float(os.environ.get("NOISE_SCALE", "0.667"))
LENGTH_SCALE = float(os.environ.get("LENGTH_SCALE", "1.0"))
NOISE_W = float(os.environ.get("NOISE_W", "0.8"))
DEFAULT_VOICE = os.environ.get("DEFAULT_VOICE", "ru_RU-dmitri-medium")

VOICE_MAP = {
    "alloy": "ru_RU-dmitri-medium",
    "echo": "ru_RU-irina-medium",
    "fable": "en_US-lessac-medium",
    "onyx": "en_US-libritts-high",
    "nova": "de_DE-thorsten-medium",
    "shimmer": "es_ES-carlfm-medium",
}

_voices_cache: dict = {}


def voice_to_model_name(voice: str) -> str:
    if voice in VOICE_MAP:
        return VOICE_MAP[voice]
    if "_" in voice:
        return voice
    return DEFAULT_VOICE


def piper_voice_url(model_name: str):
    parts = model_name.split("-")
    if len(parts) < 3:
        return None, None

    lang_full = parts[0]

    if "_" in lang_full:
        lang_code, lang_region = lang_full.split("_", 1)
    else:
        lang_code = lang_full
        lang_region = lang_full

    speaker = parts[1]
    quality = parts[2]

    base = f"https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/{lang_code}/{lang_code}_{lang_region}/{speaker}/{quality}/{lang_code}_{lang_region}-{speaker}-{quality}"
    return f"{base}.onnx", f"{base}.onnx.json"


def ensure_model(voice: str) -> str:
    model_name = voice_to_model_name(voice)
    model_dir = Path(MODELS_DIR) / model_name
    model_path = model_dir / f"{model_name}.onnx"

    if model_path.exists():
        log.info(f"Model {model_name} already cached")
        return str(model_path)

    onnx_url, config_url = piper_voice_url(model_name)
    if not onnx_url:
        raise HTTPException(status_code=400, detail=f"Cannot resolve URL for voice: {voice}")

    model_dir.mkdir(parents=True, exist_ok=True)

    try:
        log.info(f"Downloading model: {model_name}")
        log.info(f"ONNX URL: {onnx_url}")
        urlretrieve(onnx_url, str(model_path))
        log.info(f"Downloading config: {model_name}")
        urlretrieve(config_url, str(model_path) + ".json")
        log.info(f"Model {model_name} downloaded successfully")
    except Exception as e:
        log.error(f"Failed to download model {model_name}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to download model: {e}")

    return str(model_path)


def get_voice(voice_name: str):
    model_name = voice_to_model_name(voice_name)
    if model_name in _voices_cache:
        return _voices_cache[model_name]

    try:
        from piper import PiperVoice
    except ImportError as e:
        log.error(f"Cannot import piper: {e}")
        raise HTTPException(status_code=500, detail=f"Piper package not installed: {e}")

    model_path = ensure_model(voice_name)
    try:
        log.info(f"Loading model: {model_path}")
        voice_obj = PiperVoice.load(model_path)
        _voices_cache[model_name] = voice_obj
        log.info(f"Model loaded: {model_name}")
    except Exception as e:
        log.error(f"Failed to load model {model_name}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

    return voice_obj


class TTSRequest(BaseModel):
    model: str = "tts-1"
    input: str = Field(..., description="The text to generate audio for")
    voice: str = "alloy"
    response_format: str = Field("mp3", description="mp3, opus, aac, flac, wav")
    speed: float = Field(1.0, ge=0.25, le=4.0)


def check_api_key(authorization: str):
    if not API_KEY:
        return True
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    token = authorization.replace("Bearer ", "")
    if token != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def synthesize(voice_name: str, text: str, speed: float = 1.0) -> tuple[bytes, int]:
    from piper import SynthesisConfig

    voice_obj = get_voice(voice_name)
    length_scale = 1.0 / speed if speed > 0 else LENGTH_SCALE

    syn_config = SynthesisConfig(
        noise_scale=NOISE_SCALE,
        length_scale=length_scale,
        noise_w_scale=NOISE_W,
    )

    audio_buffer = bytearray()
    sample_rate = 22050

    try:
        for chunk in voice_obj.synthesize(text, syn_config=syn_config):
            sample_rate = chunk.sample_rate
            audio_buffer.extend(chunk.audio_int16_bytes)
    except Exception as e:
        log.error(f"Synthesis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {e}")

    return bytes(audio_buffer), sample_rate


def raw_to_wav(raw_audio: bytes, sample_rate: int = 22050, channels: int = 1, sample_width: int = 2) -> bytes:
    data_size = len(raw_audio)
    header = struct.pack(
        '<4sI4s4sIHHIIHH4sI',
        b'RIFF',
        36 + data_size,
        b'WAVE',
        b'fmt ',
        16,
        1,
        channels,
        sample_rate,
        sample_rate * channels * sample_width,
        channels * sample_width,
        sample_width * 8,
        b'data',
        data_size,
    )
    return header + raw_audio


def convert_audio(raw_audio: bytes, fmt: str, sample_rate: int) -> bytes:
    wav_data = raw_to_wav(raw_audio, sample_rate)

    if fmt == "wav":
        return wav_data

    cmd = ["ffmpeg", "-y", "-f", "wav", "-i", "pipe:0"]

    if fmt == "mp3":
        cmd += ["-codec:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "pipe:1"]
    elif fmt == "opus":
        cmd += ["-codec:a", "libopus", "-b:a", "64k", "-f", "ogg", "pipe:1"]
    elif fmt == "aac":
        cmd += ["-codec:a", "aac", "-b:a", "128k", "-f", "adts", "pipe:1"]
    elif fmt == "flac":
        cmd += ["-codec:a", "flac", "-f", "flac", "pipe:1"]
    else:
        cmd += ["-codec:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "pipe:1"]

    result = subprocess.run(cmd, input=wav_data, capture_output=True)

    if result.returncode != 0:
        return wav_data

    return result.stdout


@app.post("/v1/audio/speech")
async def create_speech(request: TTSRequest, authorization: str = Header(None)):
    check_api_key(authorization)
    log.info(f"TTS request: voice={request.voice}, format={request.response_format}")

    model_name = voice_to_model_name(request.voice)

    try:
        raw_audio, sample_rate = synthesize(model_name, request.input, request.speed)
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"Unexpected error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    if not raw_audio:
        raise HTTPException(status_code=500, detail="Piper produced no audio output")

    log.info(f"Raw audio size: {len(raw_audio)} bytes")
    audio_data = convert_audio(raw_audio, request.response_format, sample_rate)
    log.info(f"Output size: {len(audio_data)} bytes")

    content_types = {
        "mp3": "audio/mpeg",
        "opus": "audio/ogg",
        "aac": "audio/aac",
        "flac": "audio/flac",
        "wav": "audio/wav",
    }
    ct = content_types.get(request.response_format, "audio/mpeg")

    return Response(content=audio_data, media_type=ct)


@app.get("/v1/audio/speech")
async def create_speech_get(
    input: str = Query(..., description="The text to generate audio for"),
    model: str = "tts-1",
    voice: str = "alloy",
    response_format: str = "mp3",
    speed: float = 1.0,
    authorization: str = Header(None),
):
    req = TTSRequest(input=input, model=model, voice=voice, response_format=response_format, speed=speed)
    return await create_speech(req, authorization)


@app.get("/v1/models")
async def list_models(authorization: str = Header(None)):
    check_api_key(authorization)
    return {
        "object": "list",
        "data": [
            {"id": "tts-1", "object": "model", "created": int(time.time()), "owned_by": "piper"},
            {"id": "tts-1-hd", "object": "model", "created": int(time.time()), "owned_by": "piper"},
        ],
    }


@app.get("/v1/models/{model_id}")
async def get_model(model_id: str, authorization: str = Header(None)):
    check_api_key(authorization)
    return {"id": model_id, "object": "model", "created": int(time.time()), "owned_by": "piper"}


@app.get("/v1/voices")
async def list_voices(authorization: str = Header(None)):
    check_api_key(authorization)
    voices = dict(VOICE_MAP)

    models_path = Path(MODELS_DIR)
    if models_path.exists():
        for d in models_path.iterdir():
            if d.is_dir() and list(d.glob("*.onnx")):
                voices[d.name] = d.name

    return {"voices": voices}


@app.get("/health")
async def health():
    models_path = Path(MODELS_DIR)
    cached = []
    if models_path.exists():
        for d in models_path.iterdir():
            if d.is_dir() and list(d.glob("*.onnx")):
                cached.append(d.name)

    try:
        from piper import PiperVoice
        piper_ok = True
    except ImportError:
        piper_ok = False

    return {
        "status": "ok",
        "piper_installed": piper_ok,
        "models_dir": str(MODELS_DIR),
        "cached_models": cached,
    }


@app.get("/")
async def root():
    return {"message": "Piper TTS API (OpenAI-compatible)", "docs": "/docs"}