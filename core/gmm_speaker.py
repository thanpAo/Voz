from __future__ import annotations
import logging
import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import VOICEPRINTS_DIR, GMM_N_COMPONENTS, ENROLL_SAMPLES
from core.preprocessor import preprocessAudio
from core.feature_extractor import extractMfcc

log = logging.getLogger(__name__)


class GmmSpeakerModel:
    """modelo gmm para verificacion de locutor (modulo extra de autenticacion)"""

    def __init__(self):
        os.makedirs(VOICEPRINTS_DIR, exist_ok=True)

    def _userPath(self, userId: str) -> str:
        return os.path.join(VOICEPRINTS_DIR, f"{userId}.pkl")

    def enroll(self, userId: str, audioSamples: list) -> None:
        """entrena un gmm con las muestras de audio del usuario"""
        if len(audioSamples) < ENROLL_SAMPLES:
            raise ValueError(
                f"Se necesitan al menos {ENROLL_SAMPLES} muestras, "
                f"se dieron {len(audioSamples)}"
            )

        # extraer mfcc de todas las muestras y concatenar frames
        allFrames = []
        for i, audio in enumerate(audioSamples):
            audio = preprocessAudio(audio)
            frames = extractMfcc(audio)  # (n_frames, 39)
            allFrames.append(frames)
            print(f"  muestra {i + 1}/{len(audioSamples)}: {frames.shape[0]} frames")

        allFrames = np.vstack(allFrames)  # (total_frames, 39)
        print(f"  total: {allFrames.shape[0]} frames para entrenar gmm")

        # ajustar numero de componentes si hay pocos frames
        nComponents = min(GMM_N_COMPONENTS, allFrames.shape[0] // 2)
        nComponents = max(nComponents, 2)

        gmm = GaussianMixture(
            n_components=nComponents,
            covariance_type="diag",
            max_iter=200,
            random_state=42,
        )
        gmm.fit(allFrames)

        # guardar modelo
        data = {
            "userId": userId,
            "gmm": gmm,
            "nSamples": len(audioSamples),
            "nFrames": allFrames.shape[0],
            "meanScore": float(gmm.score(allFrames)),
        }
        with open(self._userPath(userId), "wb") as f:
            pickle.dump(data, f)

        print(f"  usuario '{userId}' enrollado (score medio: {data['meanScore']:.2f})")

    def verify(self, userId: str, audio: np.ndarray) -> tuple:
        """verifica si el audio pertenece al usuario
        retorna (esMatch: bool, score: float)"""
        if not self.isEnrolled(userId):
            raise ValueError(f"Usuario '{userId}' no esta enrollado")

        with open(self._userPath(userId), "rb") as f:
            data = pickle.load(f)

        gmm = data["gmm"]
        meanScore = data["meanScore"]

        # preprocesar y extraer features
        audio = preprocessAudio(audio)
        frames = extractMfcc(audio)  # (n_frames, 39)

        # score del gmm (log-likelihood promedio por frame)
        score = float(gmm.score(frames))

        # comparar contra el score medio de enrollamiento
        # si el score es cercano o superior al del enrollamiento, es match
        threshold = meanScore - 15.0  # margen de tolerancia
        isMatch = score >= threshold

        log.info("verify '%s': score=%.2f, threshold=%.2f, match=%s",
                 userId, score, threshold, isMatch)

        return isMatch, score

    def deleteUser(self, userId: str) -> bool:
        """elimina el modelo del usuario"""
        path = self._userPath(userId)
        if os.path.exists(path):
            os.remove(path)
            return True
        return False

    def listUsers(self) -> list:
        """lista usuarios enrollados"""
        users = []
        for f in os.listdir(VOICEPRINTS_DIR):
            if f.endswith(".pkl"):
                try:
                    with open(os.path.join(VOICEPRINTS_DIR, f), "rb") as fh:
                        data = pickle.load(fh)
                        users.append(data.get("userId", f[:-4]))
                except Exception:
                    pass
        return users

    def isEnrolled(self, userId: str) -> bool:
        return os.path.exists(self._userPath(userId))
