from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import VOCABULARY, MODELS_DIR
from utils.audio_utils import loadAudio
from core.preprocessor import preprocessAudio
from core.feature_extractor import extractMfccFixedLength
from core.neural_model import loadModel, predictBatch, DEVICE

log = logging.getLogger(__name__)


class SpeechRecognizer:
    """interfaz principal para reconocimiento de voz"""

    def __init__(self, modelPath: str = None):
        self.model = loadModel(modelPath)
        self.vocabulary = VOCABULARY

    def recognize(self, audioPath: str) -> tuple:
        """reconoce una palabra desde un archivo de audio
        retorna (palabra, confianza)"""
        audio = loadAudio(audioPath)
        return self.recognizeAudio(audio)

    def recognizeAudio(self, audio: np.ndarray) -> tuple:
        """reconoce una palabra desde un array de audio
        retorna (palabra, confianza)"""
        audio = preprocessAudio(audio)
        features = extractMfccFixedLength(audio)
        featuresTensor = torch.FloatTensor(features).unsqueeze(0)

        words, confidences = predictBatch(self.model, featuresTensor)
        return words[0], confidences[0]

    def recognizeBatch(self, audioPaths: list) -> list:
        """reconoce multiples archivos de audio
        retorna lista de (palabra, confianza)"""
        allFeatures = []
        for path in audioPaths:
            audio = loadAudio(path)
            audio = preprocessAudio(audio)
            features = extractMfccFixedLength(audio)
            allFeatures.append(features)

        featuresBatch = np.array(allFeatures)
        featuresTensor = torch.FloatTensor(featuresBatch)

        words, confidences = predictBatch(self.model, featuresTensor)
        return list(zip(words, confidences))
