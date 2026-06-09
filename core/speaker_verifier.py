from __future__ import annotations
import hashlib
import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    VERIFICATION_THRESHOLD, ENROLL_SAMPLES,
    VOICEPRINTS_DIR, SAMPLE_RATE,
)
from utils.feature_extractor import extract_speaker_features

log = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    is_match:      bool
    similarity:    float    # 0–1 (1 = idéntico)
    threshold:     float
    confidence:    str      # 'HIGH' / 'MEDIUM' / 'LOW'
    user_id:       str

    def summary(self) -> str:
        status = " VERIFICADO" if self.is_match else " RECHAZADO"
        return (f"{status}  |  Similitud: {self.similarity:.3f}  "
                f"(umbral: {self.threshold:.3f})  |  Conf: {self.confidence}")


class VoiceprintDB:
    """Gestión de la base de datos local de huellas de voz."""

    def __init__(self, db_path: Path = Path(VOICEPRINTS_DIR)):
        self.db_path = db_path
        self.db_path.mkdir(parents=True, exist_ok=True)

    def _user_path(self, user_id: str) -> Path:
        safe = hashlib.sha256(user_id.encode()).hexdigest()[:16]
        return self.db_path / f"{safe}.pkl"

    def save(self, user_id: str, data: dict) -> None:
        with open(self._user_path(user_id), "wb") as f:
            pickle.dump({"user_id": user_id, **data}, f)
        log.info("Voiceprint guardado para '%s'.", user_id)

    def load(self, user_id: str) -> dict | None:
        path = self._user_path(user_id)
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

    def delete(self, user_id: str) -> bool:
        path = self._user_path(user_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def list_users(self) -> list[str]:
        users = []
        for p in self.db_path.glob("*.pkl"):
            try:
                with open(p, "rb") as f:
                    d = pickle.load(f)
                    users.append(d.get("user_id", "?"))
            except Exception:
                pass
        return users

    def exists(self, user_id: str) -> bool:
        return self._user_path(user_id).exists()


class SpeakerVerifier:
    #Verificador de locutor de texto independiente.

    def __init__(self):
        self.db = VoiceprintDB()

    # Enrollamiento 

    def enroll(self, user_id: str, samples: list[np.ndarray],
               use_deep: bool = True) -> None:
        #Enrolla al usuario con una lista de muestras de audio.
        #Calcula y guarda el centroide del voiceprint + estadísticas de dispersión.
   
        if len(samples) < ENROLL_SAMPLES:
            raise ValueError(
                f"Se necesitan al menos {ENROLL_SAMPLES} muestras. "
                f"Se proporcionaron {len(samples)}."
            )

        log.info("Enrollando '%s' con %d muestras…", user_id, len(samples))
        embeddings = []
        for i, audio in enumerate(samples):
            emb = extract_speaker_features(audio, use_deep=use_deep)
            embeddings.append(emb)
            log.debug("  Muestra %d/%d — dim=%d", i + 1, len(samples), len(emb))

        embeddings = np.array(embeddings)  # (N, D)
        centroid   = embeddings.mean(axis=0)

        # Distribución intra-clase para umbral adaptativo
        sims = [
            float(cosine_similarity(centroid.reshape(1, -1),
                                    e.reshape(1, -1))[0, 0])
            for e in embeddings
        ]
        intra_mean = float(np.mean(sims))
        intra_std  = float(np.std(sims))

        # Umbral adaptativo: media intra-clase - 2*std (floor en config threshold)
        adaptive_threshold = max(
            VERIFICATION_THRESHOLD,
            intra_mean - 2 * intra_std
        )

        self.db.save(user_id, {
            "centroid":           centroid,
            "embeddings":         embeddings,
            "intra_mean":         intra_mean,
            "intra_std":          intra_std,
            "adaptive_threshold": adaptive_threshold,
            "n_samples":          len(samples),
            "use_deep":           use_deep,
        })
        log.info("Enrollamiento completado. Umbral adaptativo: %.3f", adaptive_threshold)

    # ── Verificación ───────────────────────────────────────────────────────

    def verify(self, user_id: str, audio: np.ndarray) -> VerificationResult:
        #Verifica si `audio` pertenece a `user_id`.
        data = self.db.load(user_id)
        if data is None:
            raise ValueError(f"Usuario '{user_id}' no está enrollado.")

        centroid   = data["centroid"]
        use_deep   = data.get("use_deep", True)
        threshold  = data.get("adaptive_threshold", VERIFICATION_THRESHOLD)

        embedding  = extract_speaker_features(audio, use_deep=use_deep)
        similarity = float(
            cosine_similarity(centroid.reshape(1, -1),
                              embedding.reshape(1, -1))[0, 0]
        )

        # Confianza según margen sobre el umbral
        margin = similarity - threshold
        if margin > 0.10:
            confidence = "HIGH"
        elif margin > 0.03:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        is_match = similarity >= threshold

        log.info(
            "Verificación '%s': sim=%.3f threshold=%.3f match=%s conf=%s",
            user_id, similarity, threshold, is_match, confidence
        )

        return VerificationResult(
            is_match=is_match,
            similarity=similarity,
            threshold=threshold,
            confidence=confidence,
            user_id=user_id,
        )

    # Utilidades 

    def is_enrolled(self, user_id: str) -> bool:
        return self.db.exists(user_id)

    def delete_user(self, user_id: str) -> bool:
        return self.db.delete(user_id)

    def list_users(self) -> list[str]:
        return self.db.list_users()

    def get_user_info(self, user_id: str) -> dict | None:
        data = self.db.load(user_id)
        if data is None:
            return None
        return {
            "user_id":            data["user_id"],
            "n_samples":          data["n_samples"],
            "intra_mean":         data["intra_mean"],
            "intra_std":          data["intra_std"],
            "adaptive_threshold": data["adaptive_threshold"],
            "embedding_dim":      len(data["centroid"]),
        }
