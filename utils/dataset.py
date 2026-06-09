from __future__ import annotations
import logging
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    CORPUS_URL, CORPUS_DIR, VOCABULARY, LABEL_MAP,
    BATCH_SIZE, SAMPLE_RATE,
)

log = logging.getLogger(__name__)


def downloadCorpus() -> str:
    """descarga mini speech commands y lo extrae en CORPUS_DIR"""
    extractedPath = os.path.join(CORPUS_DIR, "mini_speech_commands")

    # si ya existe, no descargar de nuevo
    if os.path.isdir(extractedPath):
        nWords = sum(1 for w in VOCABULARY if os.path.isdir(os.path.join(extractedPath, w)))
        if nWords == len(VOCABULARY):
            print(f"  Corpus ya descargado en {extractedPath} ({nWords} palabras)")
            return extractedPath

    zipPath = os.path.join(CORPUS_DIR, "mini_speech_commands.zip")

    print(f"  Descargando corpus desde {CORPUS_URL}...")
    print("  (esto puede tardar unos minutos)")

    def _progressHook(blockNum, blockSize, totalSize):
        downloaded = blockNum * blockSize
        if totalSize > 0:
            pct = min(100, downloaded * 100 // totalSize)
            mb = downloaded / (1024 * 1024)
            totalMb = totalSize / (1024 * 1024)
            print(f"\r  {pct}% ({mb:.1f}/{totalMb:.1f} MB)", end="", flush=True)

    urllib.request.urlretrieve(CORPUS_URL, zipPath, reporthook=_progressHook)
    print("\n  Descarga completada.")

    print("  Extrayendo archivos...")
    with zipfile.ZipFile(zipPath, "r") as zf:
        zf.extractall(CORPUS_DIR)
    print("  Extraccion completada.")

    # limpiar el zip
    os.remove(zipPath)

    return extractedPath


def loadDataset(corpusPath: str = None) -> dict:
    """escanea el corpus y crea splits train/val/test (80/10/10)"""
    if corpusPath is None:
        corpusPath = os.path.join(CORPUS_DIR, "mini_speech_commands")

    if not os.path.isdir(corpusPath):
        raise FileNotFoundError(
            f"Corpus no encontrado en {corpusPath}. Ejecuta 'python cli.py download' primero."
        )

    allData = []
    for word in VOCABULARY:
        wordDir = os.path.join(corpusPath, word)
        if not os.path.isdir(wordDir):
            print(f"  advertencia: no se encontro directorio para '{word}'")
            continue

        wavFiles = sorted([
            os.path.join(wordDir, f)
            for f in os.listdir(wordDir)
            if f.endswith(".wav")
        ])
        for path in wavFiles:
            allData.append((path, LABEL_MAP[word]))

    # shuffle determinista y split
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(allData))
    n = len(indices)
    nTrain = int(n * 0.8)
    nVal = int(n * 0.1)

    trainIdx = indices[:nTrain]
    valIdx = indices[nTrain:nTrain + nVal]
    testIdx = indices[nTrain + nVal:]

    splits = {
        "train": [allData[i] for i in trainIdx],
        "val":   [allData[i] for i in valIdx],
        "test":  [allData[i] for i in testIdx],
    }

    print(f"  Dataset cargado: train={len(splits['train'])}, "
          f"val={len(splits['val'])}, test={len(splits['test'])}")
    return splits


class SpeechDataset(Dataset):
    """dataset de pytorch que precomputa features mfcc"""

    def __init__(self, data: list, verbose: bool = True):
        # importar aqui para evitar imports circulares
        from core.preprocessor import preprocessAudio
        from core.feature_extractor import extractMfccFixedLength
        from utils.audio_utils import loadAudio

        self.features = []
        self.labels = []
        total = len(data)

        for i, (path, label) in enumerate(data):
            if verbose and (i + 1) % 500 == 0:
                print(f"\r  procesando {i + 1}/{total}...", end="", flush=True)
            try:
                audio = loadAudio(path)
                audio = preprocessAudio(audio)
                mfcc = extractMfccFixedLength(audio)
                self.features.append(mfcc)
                self.labels.append(label)
            except Exception as e:
                log.debug("error procesando %s: %s", path, e)

        if verbose and total > 500:
            print(f"\r  procesando {total}/{total}... listo")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.features[idx]), self.labels[idx]


def getDataLoaders(corpusPath: str = None):
    """crea dataloaders de train/val/test"""
    splits = loadDataset(corpusPath)

    print("  Preparando datos de entrenamiento...")
    trainDs = SpeechDataset(splits["train"])
    print("  Preparando datos de validacion...")
    valDs = SpeechDataset(splits["val"], verbose=False)
    print("  Preparando datos de test...")
    testDs = SpeechDataset(splits["test"], verbose=False)

    trainLoader = DataLoader(trainDs, batch_size=BATCH_SIZE, shuffle=True)
    valLoader = DataLoader(valDs, batch_size=BATCH_SIZE, shuffle=False)
    testLoader = DataLoader(testDs, batch_size=BATCH_SIZE, shuffle=False)

    return trainLoader, valLoader, testLoader
