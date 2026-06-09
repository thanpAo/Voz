from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import scipy.signal as signal

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SAMPLE_RATE

log = logging.getLogger(__name__)

# -- funciones individuales de preprocesamiento --

def normalizeAmplitude(audio: np.ndarray) -> np.ndarray:
    """normalizacion peak a [-1, 1]"""
    peak = np.max(np.abs(audio))
    if peak < 1e-6:
        return audio
    return (audio / peak).astype(np.float32)


def reduceNoise(audio: np.ndarray) -> np.ndarray:
    """filtro de wiener para reduccion de ruido (scipy)"""
    # wiener adaptativo - simple y efectivo para voz
    cleaned = signal.wiener(audio, mysize=None)
    return cleaned.astype(np.float32)


def bandpassFilter(audio: np.ndarray, lowFreq: float = 80.0,
                   highFreq: float = 7000.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """filtro butterworth paso-banda orden 5"""
    sos = signal.butter(5, [lowFreq, highFreq], btype="bandpass",
                        fs=sr, output="sos")
    filtered = signal.sosfilt(sos, audio)
    return filtered.astype(np.float32)


def preEmphasis(audio: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """pre-enfasis: y[n] = x[n] - coeff * x[n-1]"""
    emphasized = np.append(audio[0], audio[1:] - coeff * audio[:-1])
    return emphasized.astype(np.float32)


# -- pipeline completo --

def preprocessAudio(audio: np.ndarray) -> np.ndarray:
    """pipeline completo: normalizar -> wiener -> bandpass -> pre-enfasis -> re-normalizar"""
    audio = normalizeAmplitude(audio)
    audio = reduceNoise(audio)
    audio = bandpassFilter(audio)
    audio = preEmphasis(audio)
    audio = normalizeAmplitude(audio)
    return audio
