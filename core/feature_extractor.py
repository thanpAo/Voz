from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import librosa

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SAMPLE_RATE, N_MFCC, N_MELS, HOP_LENGTH, WIN_LENGTH, N_FFT, MAX_FRAMES

log = logging.getLogger(__name__)

# -- extraccion de mfcc --

def extractMfcc(audio: np.ndarray) -> np.ndarray:
    """extrae mfcc + delta + delta2
    retorna shape (n_frames, N_MFCC * 3) = (n_frames, 39)"""
    mfcc = librosa.feature.mfcc(
        y=audio, sr=SAMPLE_RATE,
        n_mfcc=N_MFCC, n_mels=N_MELS,
        hop_length=HOP_LENGTH, win_length=WIN_LENGTH, n_fft=N_FFT,
    )
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    # apilar: (N_MFCC*3, n_frames) -> transponer a (n_frames, 39)
    stacked = np.vstack([mfcc, delta, delta2])  # (39, n_frames)
    return stacked.T.astype(np.float32)  # (n_frames, 39)


def extractMfccFixedLength(audio: np.ndarray, maxFrames: int = MAX_FRAMES) -> np.ndarray:
    """mfcc con padding/truncado a longitud fija para la rnn
    retorna shape (maxFrames, 39)"""
    features = extractMfcc(audio)
    nFrames = features.shape[0]

    if nFrames >= maxFrames:
        # truncar
        return features[:maxFrames]
    else:
        # pad con ceros
        pad = np.zeros((maxFrames - nFrames, features.shape[1]), dtype=np.float32)
        return np.vstack([features, pad])


def extractMfccStats(audio: np.ndarray) -> np.ndarray:
    """resumen estadistico de mfcc para el modelo gmm
    retorna shape (78,) = mean + std de 39 features"""
    features = extractMfcc(audio)
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    return np.concatenate([mean, std]).astype(np.float32)
