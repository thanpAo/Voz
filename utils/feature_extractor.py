
from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import librosa
import scipy.signal as signal

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    SAMPLE_RATE, N_MFCC, N_MELS, HOP_LENGTH, WIN_LENGTH, N_FFT,
)

log = logging.getLogger(__name__)


#  Speaker Embedding Features 

def extract_mfcc_features(audio: np.ndarray) -> np.ndarray:
    #Extrae vector de características MFCC estadístico para verificación de locutor.
    #Vector final: media + std + delta_media + delta_std de N_MFCC coeficientes.
    #Dimensión: 4 * N_MFCC = 160
    
    mfcc = librosa.feature.mfcc(
        y=audio, sr=SAMPLE_RATE,
        n_mfcc=N_MFCC, hop_length=HOP_LENGTH,
        n_fft=N_FFT, win_length=WIN_LENGTH,
    )
    delta  = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    feats = np.concatenate([
        mfcc.mean(axis=1),   mfcc.std(axis=1),
        delta.mean(axis=1),  delta.std(axis=1),
        delta2.mean(axis=1), delta2.std(axis=1),
    ])
    return feats.astype(np.float32)


def extract_deep_embedding(audio: np.ndarray) -> np.ndarray:
    #Usa Resemblyzer (d-vector GE2E) para obtener un embedding profundo (256-d).
    #Más robusto que MFCC para variaciones de sesión.
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav
        encoder = VoiceEncoder("cpu")
        # resemblyzer espera float32 @ 16 kHz
        audio_rs = preprocess_wav(audio, source_sr=SAMPLE_RATE)
        embedding = encoder.embed_utterance(audio_rs)
        return embedding.astype(np.float32)
    except Exception as e:
        log.warnindg("Resemblyzer no disponible (%s). Usando MFCC.", e)
        return extract_mfcc_features(audio)


def extract_speaker_features(audio: np.ndarray,
                              use_deep: bool = True) -> np.ndarray:
    #Extrae el mejor embedding disponible para verificación de locutor.
    if use_deep:
        return extract_deep_embedding(audio)
    return extract_mfcc_features(audio)


# Anti-Spoofing Features 

def extract_liveness_features(audio: np.ndarray) -> dict[str, float]:
    #Extrae un conjunto de características acústicas para detección de liveness.
    #Retorna diccionario con métricas individuales y un vector numpy para clasificador.
    feats: dict[str, float] = {}

    # 1. Zero Crossing Rate — grabaciones filtradas tienen ZCR más baja
    zcr = librosa.feature.zero_crossing_rate(audio, hop_length=HOP_LENGTH)[0]
    feats["zcr_mean"] = float(zcr.mean())
    feats["zcr_std"]  = float(zcr.std())

    # 2. Spectral flux — voz viva tiene más variación espectral dinámica
    stft_mag = np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH))
    flux = np.sqrt(np.sum(np.diff(stft_mag, axis=1) ** 2, axis=0))
    feats["spectral_flux_mean"] = float(flux.mean())
    feats["spectral_flux_std"]  = float(flux.std())

    # 3. Spectral rolloff y centroid — grabaciones tienen espectro más plano
    rolloff = librosa.feature.spectral_rolloff(
        y=audio, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)[0]
    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)[0]
    feats["rolloff_mean"]  = float(rolloff.mean() / SAMPLE_RATE)
    feats["centroid_mean"] = float(centroid.mean() / SAMPLE_RATE)
    feats["centroid_std"]  = float(centroid.std() / SAMPLE_RATE)

    # 4. HNR — Harmonic-to-Noise Ratio (naturalidad)
    hnr = _estimate_hnr(audio)
    feats["hnr"] = hnr

    # 5. Sub-band energy ratio — replay attacks tienen energía diferente en altas frecuencias
    feats["subband_ratio"] = _subband_energy_ratio(audio)

    # 6. Micro-prosodic variation — variaciones de pitch en escala de milisegundos
    feats["pitch_micro_var"] = _pitch_micro_variation(audio)

    # 7. Cepstral peak prominence (CPP) — correlaciona con voz natural
    feats["cpp"] = _cepstral_peak_prominence(audio)

    # 8. Long-term spectral flatness — voces sintéticas son más "planas"
    flatness = librosa.feature.spectral_flatness(y=audio, hop_length=HOP_LENGTH)[0]
    feats["flatness_mean"] = float(flatness.mean())
    feats["flatness_std"]  = float(flatness.std())

    # 9. MFCC variance dinámica — grabaciones tienen menos varianza temporal
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE,
                                 n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    feats["mfcc_temporal_var"] = float(np.var(mfcc, axis=1).mean())

    # 10. Energía RMS temporal
    rms = librosa.feature.rms(y=audio, hop_length=HOP_LENGTH)[0]
    feats["rms_mean"] = float(rms.mean())
    feats["rms_std"]  = float(rms.std())

    return feats


def features_to_vector(feats: dict[str, float]) -> np.ndarray:
    #Convierte el dict de liveness features a vector numpy ordenado."""
    keys = sorted(feats.keys())
    return np.array([feats[k] for k in keys], dtype=np.float32)


#  Helpers privados 

def _estimate_hnr(audio: np.ndarray, frame_len: int = 2048) -> float:
    #Estima HNR (Harmonic-to-Noise Ratio) por autocorrelación.
    hop = frame_len // 2
    hnr_vals = []
    for start in range(0, len(audio) - frame_len, hop):
        frame = audio[start: start + frame_len]
        ac = np.correlate(frame, frame, mode="full")
        ac = ac[len(ac) // 2:]
        if ac[0] < 1e-10:
            continue
        # Buscar pico en rango de pitch humano (60–400 Hz)
        min_lag = int(SAMPLE_RATE / 400)
        max_lag = int(SAMPLE_RATE / 60)
        if max_lag >= len(ac):
            continue
        peak = ac[min_lag:max_lag].max()
        hnr_vals.append(peak / (ac[0] - peak + 1e-10))
    return float(np.clip(np.mean(hnr_vals) if hnr_vals else 0.0, 0, 10))


def _subband_energy_ratio(audio: np.ndarray) -> float:
    #Ratio energía (2–4 kHz) / energía (4–8 kHz).
    #Replay attacks suelen tener caída anormal en altas frecuencias.

    freqs = np.fft.rfftfreq(len(audio), 1 / SAMPLE_RATE)
    mag   = np.abs(np.fft.rfft(audio)) ** 2

    low_mask  = (freqs >= 2000) & (freqs < 4000)
    high_mask = (freqs >= 4000) & (freqs < 8000)

    e_low  = mag[low_mask].sum()  + 1e-10
    e_high = mag[high_mask].sum() + 1e-10
    return float(np.clip(e_high / e_low, 0, 5))


def _pitch_micro_variation(audio: np.ndarray) -> float:
    #Variación micro-prosódica del pitch (jitter acústico).
    #Voz viva tiene variaciones caóticas pequeñas; grabaciones son más "perfectas".
    
    try:
        f0, _, _ = librosa.pyin(
            audio, fmin=60, fmax=400,
            sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
        )
        f0_valid = f0[~np.isnan(f0)]
        if len(f0_valid) < 5:
            return 0.0
        diffs = np.abs(np.diff(f0_valid))
        return float(np.mean(diffs) / (np.mean(f0_valid) + 1e-6))
    except Exception:
        return 0.0


def _cepstral_peak_prominence(audio: np.ndarray) -> float:
    # CPP: diferencia entre el pico cepstral y la regresión lineal.
    # Mayor CPP → más voz voiced (correlaciona con naturalidad).
    try:
        windowed = audio * np.hanning(len(audio))
        spectrum  = np.abs(np.fft.rfft(windowed, n=N_FFT)) + 1e-10
        log_spec  = 20 * np.log10(spectrum)
        cepstrum  = np.abs(np.fft.rfft(log_spec))
        quefrencies = np.arange(len(cepstrum)) / SAMPLE_RATE

        min_q = int(SAMPLE_RATE / 400)
        max_q = int(SAMPLE_RATE / 60)
        if max_q >= len(cepstrum):
            return 0.0

        peak_idx = np.argmax(cepstrum[min_q:max_q]) + min_q
        peak_val = cepstrum[peak_idx]

        # regresión lineal sobre rango
        x = quefrencies[min_q:max_q]
        y = cepstrum[min_q:max_q]
        slope, intercept = np.polyfit(x, y, 1)
        baseline = slope * quefrencies[peak_idx] + intercept
        return float(max(0.0, (peak_val - baseline) / (np.max(cepstrum) + 1e-10)))
    except Exception:
        return 0.0
