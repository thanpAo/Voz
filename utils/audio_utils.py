from __future__ import annotations
import io
import wave
import struct
import logging
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.signal as signal
import webrtcvad
import noisereduce as nr

try:
    import sounddevice as sd
    _SD_AVAILABLE = True
except Exception:
    _SD_AVAILABLE = False

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    SAMPLE_RATE, CHANNELS, FRAME_DURATION,
    VAD_AGGRESSIVENESS, VAD_MIN_SPEECH_SEC, TEMP_DIR,
)

log = logging.getLogger(__name__)


# Grabación 

def record_audio(duration: float, prompt: str = "Grabando…") -> np.ndarray:
    #Graba audio del micrófono durante `duration` segundos.
    #Retorna array float32 normalizado [-1, 1].
    
    if not _SD_AVAILABLE:
        raise RuntimeError("sounddevice no disponible. Instala: pip install sounddevice")

    print(f"\n🎤  {prompt}")
    frames = int(SAMPLE_RATE * duration)
    audio = sd.rec(frames, samplerate=SAMPLE_RATE, channels=CHANNELS,
                   dtype="float32", blocking=True)
    audio = audio.flatten()
    print("  Grabación completada.")
    return audio


def load_audio_file(path: str | Path) -> np.ndarray:
    #Carga un archivo WAV y lo devuelve como float32 a SAMPLE_RATE
    import librosa
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)


def save_audio(audio: np.ndarray, path: str | Path) -> None:
    #Guarda array float32 como WAV 16-bit.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


# Pre-procesamiento 

def preprocess_audio(audio: np.ndarray, reduce_noise: bool = True) -> np.ndarray:
    #Pipeline de pre-procesamiento:
      #1. Normalización de amplitud
      #2. Reducción de ruido espectral
      #3. Filtro paso-banda (80 Hz – 7 kHz)
      #4. Pre-énfasis
    
    # 1. Normalización
    peak = np.max(np.abs(audio))
    if peak < 1e-6:
        return audio
    audio = audio / peak

    # 2. Reducción de ruido (usando los primeros 0.5 s como perfil de ruido)
    if reduce_noise and len(audio) > SAMPLE_RATE // 2:
        noise_profile = audio[: SAMPLE_RATE // 4]
        try:
            audio = nr.reduce_noise(y=audio, y_noise=noise_profile,
                                    sr=SAMPLE_RATE, stationary=False)
        except Exception as e:
            log.debug("Reducción de ruido omitida: %s", e)

    # 3. Filtro paso-banda
    sos = signal.butter(5, [80, 7000], btype="bandpass",
                        fs=SAMPLE_RATE, output="sos")
    audio = signal.sosfilt(sos, audio).astype(np.float32)

    # 4. Pre-énfasis
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])

    # Re-normalizar
    peak = np.max(np.abs(audio))
    if peak > 1e-6:
        audio = audio / peak

    return audio.astype(np.float32)


# VAD (Voice Activity Detection)

def _frame_generator(audio_pcm16: bytes, frame_ms: int = FRAME_DURATION):
    #Generador de frames de longitud fija en bytes (PCM-16).
    frame_len = int(SAMPLE_RATE * frame_ms / 1000) * 2  # bytes
    offset = 0
    while offset + frame_len <= len(audio_pcm16):
        yield audio_pcm16[offset: offset + frame_len]
        offset += frame_len


def detect_voice_activity(audio: np.ndarray) -> tuple[bool, float]:
    #Aplica WebRTC VAD para detectar segmentos de voz activa.
    #Retorna (voz_detectada, fracción_de_frames_con_voz).
    
    vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
    pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16).tobytes()

    frames = list(_frame_generator(pcm))
    if not frames:
        return False, 0.0

    voiced = sum(1 for f in frames if vad.is_speech(f, SAMPLE_RATE))
    ratio = voiced / len(frames)
    duration_speech = ratio * len(audio) / SAMPLE_RATE
    has_voice = duration_speech >= VAD_MIN_SPEECH_SEC

    log.debug("VAD: %d/%d frames de voz (%.1f%%), speech=%.2fs",
              voiced, len(frames), ratio * 100, duration_speech)
    return has_voice, ratio


def extract_voiced_segments(audio: np.ndarray) -> np.ndarray:
    #Concatena únicamente los segmentos donde VAD detecta voz.
    vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
    frame_len_samples = int(SAMPLE_RATE * FRAME_DURATION / 1000)
    pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)

    segments = []
    for i in range(0, len(pcm) - frame_len_samples, frame_len_samples):
        frame_pcm = pcm[i: i + frame_len_samples]
        frame_bytes = frame_pcm.tobytes()
        if vad.is_speech(frame_bytes, SAMPLE_RATE):
            segments.append(audio[i: i + frame_len_samples])

    if segments:
        return np.concatenate(segments)
    return audio  # fallback: devolver todo
