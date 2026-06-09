from __future__ import annotations
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import SAMPLE_RATE, VOCABULARY, MAX_FRAMES, N_MFCC
from core.preprocessor import preprocessAudio, normalizeAmplitude, reduceNoise
from core.feature_extractor import extractMfcc, extractMfccFixedLength, extractMfccStats
from core.neural_model import SpeechRNN, predictBatch
from evaluation.metrics import calculateAccuracy, calculateWer

logging.basicConfig(level=logging.WARNING)


# -- audio sintetico para tests (no necesita corpus) --

def _syntheticSpeech(duration=1.0, seed=42):
    """genera una senal tipo voz con armonicos y ruido"""
    rng = np.random.default_rng(seed)
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0, duration, n, endpoint=False)
    f0 = 130 + rng.uniform(-10, 10)
    sig = sum((1 / h) * np.sin(2 * np.pi * h * f0 * t) for h in range(1, 8))
    noise = rng.standard_normal(n) * 0.05
    audio = (sig + noise).astype(np.float32)
    peak = np.max(np.abs(audio))
    return audio / peak * 0.8 if peak > 1e-6 else audio


# -- runner de tests --

class TestRunner:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []

    def run(self, name, fn):
        try:
            result = fn()
            if result:
                self.passed += 1
                print(f"  PASS  {name}")
            else:
                self.failed += 1
                self.errors.append(name)
                print(f"  FAIL  {name}")
        except Exception as e:
            self.failed += 1
            self.errors.append(f"{name}: {e}")
            print(f"  ERROR {name}: {e}")

    def summary(self):
        total = self.passed + self.failed
        pct = 100 * self.passed / total if total else 0
        print(f"\nResultados: {self.passed}/{total} pasaron ({pct:.0f}%)")
        if self.errors:
            print("Fallidos:")
            for e in self.errors:
                print(f"  - {e}")


# -- tests individuales --

def test_preprocessNormalization():
    """el preprocesamiento normaliza a [-1, 1]"""
    audio = _syntheticSpeech(1.0)
    processed = preprocessAudio(audio)
    return np.max(np.abs(processed)) <= 1.0 + 1e-5


def test_preprocessOutputLength():
    """la salida tiene longitud similar a la entrada"""
    audio = _syntheticSpeech(1.0)
    processed = preprocessAudio(audio)
    # pre-enfasis agrega un sample, asi que longitud es casi igual
    return abs(len(processed) - len(audio)) <= 1


def test_normalizeAmplitude():
    """normalizacion de amplitud funciona"""
    audio = np.array([0.1, -0.2, 0.5, -0.3], dtype=np.float32)
    normalized = normalizeAmplitude(audio)
    return abs(np.max(np.abs(normalized)) - 1.0) < 1e-5


def test_reduceNoise():
    """filtro wiener no explota ni retorna nans"""
    audio = _syntheticSpeech(1.0)
    cleaned = reduceNoise(audio)
    return not np.any(np.isnan(cleaned)) and len(cleaned) == len(audio)


def test_mfccShape():
    """extractMfcc retorna (n_frames, 39)"""
    audio = _syntheticSpeech(1.0)
    mfcc = extractMfcc(audio)
    return mfcc.ndim == 2 and mfcc.shape[1] == N_MFCC * 3


def test_mfccFixedLength():
    """extractMfccFixedLength retorna (MAX_FRAMES, 39)"""
    audio = _syntheticSpeech(1.0)
    mfcc = extractMfccFixedLength(audio)
    return mfcc.shape == (MAX_FRAMES, N_MFCC * 3)


def test_mfccFixedLengthShortAudio():
    """audio corto se padea correctamente"""
    audio = _syntheticSpeech(0.2, seed=99)
    mfcc = extractMfccFixedLength(audio)
    return mfcc.shape == (MAX_FRAMES, N_MFCC * 3)


def test_mfccStats():
    """extractMfccStats retorna vector de 78 dimensiones"""
    audio = _syntheticSpeech(1.0)
    stats = extractMfccStats(audio)
    return stats.shape == (N_MFCC * 3 * 2,)


def test_modelForwardPass():
    """forward pass del modelo produce la forma correcta"""
    model = SpeechRNN()
    model.eval()
    # batch de 2 muestras
    x = torch.randn(2, MAX_FRAMES, N_MFCC * 3)
    with torch.no_grad():
        out = model(x)
    return out.shape == (2, len(VOCABULARY))


def test_modelOutputClasses():
    """el modelo tiene el numero correcto de clases"""
    model = SpeechRNN()
    # verificar la capa final
    return model.fc.out_features == len(VOCABULARY)


def test_predictBatch():
    """predictBatch retorna palabras y confianzas"""
    model = SpeechRNN()
    model.eval()
    x = torch.randn(3, MAX_FRAMES, N_MFCC * 3)
    words, confs = predictBatch(model, x)
    allInVocab = all(w in VOCABULARY for w in words)
    allConfsValid = all(0 <= c <= 1 for c in confs)
    return len(words) == 3 and allInVocab and allConfsValid


def test_accuracyMetric():
    """calculateAccuracy funciona correctamente"""
    preds = ["yes", "no", "up", "down"]
    labels = ["yes", "no", "up", "left"]
    acc = calculateAccuracy(preds, labels)
    return abs(acc - 0.75) < 1e-5


def test_werMetric():
    """calculateWer funciona correctamente"""
    preds = ["yes", "no", "up", "down"]
    labels = ["yes", "no", "up", "left"]
    wer = calculateWer(preds, labels)
    return abs(wer - 0.25) < 1e-5


# -- entrypoint --

def runAllTests():
    print("\nSuite de pruebas del sistema ASR\n")

    runner = TestRunner()

    print("Preprocesamiento")
    runner.run("normalizacion de amplitud", test_normalizeAmplitude)
    runner.run("reduccion de ruido (wiener)", test_reduceNoise)
    runner.run("preprocesamiento normaliza a [-1,1]", test_preprocessNormalization)
    runner.run("longitud de salida correcta", test_preprocessOutputLength)

    print("\nExtraccion de caracteristicas")
    runner.run("shape de mfcc (n_frames, 39)", test_mfccShape)
    runner.run("mfcc fixed length (100, 39)", test_mfccFixedLength)
    runner.run("mfcc fixed length con audio corto", test_mfccFixedLengthShortAudio)
    runner.run("mfcc stats shape (78,)", test_mfccStats)

    print("\nModelo RNN")
    runner.run("forward pass produce shape correcta", test_modelForwardPass)
    runner.run("numero de clases correcto", test_modelOutputClasses)
    runner.run("predictBatch retorna palabras y confianzas", test_predictBatch)

    print("\nMetricas")
    runner.run("accuracy funciona", test_accuracyMetric)
    runner.run("wer funciona", test_werMetric)

    runner.summary()
    return runner.failed == 0


if __name__ == "__main__":
    success = runAllTests()
    sys.exit(0 if success else 1)
