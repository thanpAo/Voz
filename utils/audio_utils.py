from __future__ import annotations
import wave
import logging
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SAMPLE_RATE, CHANNELS

log = logging.getLogger(__name__)

# -- i/o de audio --

def loadAudio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """carga un wav y lo devuelve como float32 mono a sr dado"""
    import librosa
    audio, _ = librosa.load(str(path), sr=sr, mono=True)
    return audio.astype(np.float32)


def saveAudio(audio: np.ndarray, path: str, sr: int = SAMPLE_RATE) -> None:
    """guarda array float32 como wav 16-bit"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def recordAudio(duration: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """graba audio del microfono, retorna float32"""
    try:
        import sounddevice as sd
    except ImportError:
        raise RuntimeError("sounddevice no disponible, instala: pip install sounddevice")

    print(f"  Grabando {duration}s...")
    frames = int(sr * duration)
    audio = sd.rec(frames, samplerate=sr, channels=CHANNELS,
                   dtype="float32", blocking=True)
    audio = audio.flatten()
    print("  Grabacion completada.")
    return audio
