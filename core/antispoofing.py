from __future__ import annotations
import json
import logging
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    LIVENESS_THRESHOLD, REPLAY_ENERGY_RATIO, ZCRT_THRESHOLD,
    SPECTRAL_FLUX_MIN, NATURALNESS_FLOOR, MIN_MICRO_VARIATION,
    MODELS_DIR, SAMPLE_RATE,
)
from utils.feature_extractor import (
    extract_liveness_features, features_to_vector,
)

log = logging.getLogger(__name__)


@dataclass
class LivenessResult:
    is_live: bool
    liveness_score: float          # 0.0 (sintético) … 1.0 (humano)
    details: dict[str, float]
    flags: list[str]               # mensajes de alerta específicos

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        status = "VIVO" if self.is_live else "SOSPECHOSO"
        return (f"{status}  |  Score: {self.liveness_score:.3f}  |  "
                f"Flags: {self.flags or 'ninguno'}")


class LivenessDetector:

    SCORE_MODEL_PATH = Path(MODELS_DIR) / "liveness_scaler.pkl"
    CALIBRATION_PATH = Path(MODELS_DIR) / "liveness_calibration.json"

    def __init__(self):
        self._scaler: StandardScaler | None = None
        self._calibration: dict = {}
        self._load_calibration()

    # API pública 

    def analyze(self, audio: np.ndarray) -> LivenessResult:
        #Analiza un segmento de audio y retorna un LivenessResult.
        feats = extract_liveness_features(audio)
        scores, flags = self._evaluate_heuristics(feats, audio)

        # Score final: media ponderada de detectores
        weights = [0.20, 0.15, 0.15, 0.15, 0.10, 0.10, 0.10, 0.05]
        if len(scores) != len(weights):
            weights = [1 / len(scores)] * len(scores)

        liveness_score = float(np.clip(
            np.average(scores, weights=weights[:len(scores)]), 0.0, 1.0
        ))

        threshold = self._calibration.get("threshold", LIVENESS_THRESHOLD)
        is_live = liveness_score >= threshold and len(flags) == 0

        log.info("Liveness score=%.3f | live=%s | flags=%s",
                 liveness_score, is_live, flags)

        return LivenessResult(
            is_live=is_live,
            liveness_score=liveness_score,
            details=feats,
            flags=flags,
        )

    def calibrate(self, live_samples: list[np.ndarray]) -> None:
        #Calibra umbrales con muestras reales del usuario.
        #Llama esto durante el enrollamiento.
        if not live_samples:
            return

        all_feats = [extract_liveness_features(a) for a in live_samples]
        cal: dict = {}

        # Calcular percentil 5 de cada métrica como umbral mínimo seguro
        keys = sorted(all_feats[0].keys())
        for k in keys:
            vals = [f[k] for f in all_feats]
            cal[k] = {
                "mean": float(np.mean(vals)),
                "std":  float(np.std(vals)),
                "p05":  float(np.percentile(vals, 5)),
                "p95":  float(np.percentile(vals, 95)),
            }

        cal["threshold"] = LIVENESS_THRESHOLD
        self._calibration = cal

        self.CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(self.CALIBRATION_PATH, "w") as f:
            json.dump(cal, f, indent=2)
        log.info("Calibración de liveness guardada.")

    # Heurísticas 

    def _evaluate_heuristics(
        self, feats: dict[str, float], audio: np.ndarray
    ) -> tuple[list[float], list[str]]:
        scores: list[float] = []
        flags:  list[str]   = []

        # 1. Zero Crossing Rate — voz viva tiene ZCR > 0.08
        zcr = feats["zcr_mean"]
        s1 = float(np.clip((zcr - 0.02) / (0.15 - 0.02), 0, 1))
        scores.append(s1)
        if zcr < ZCRT_THRESHOLD:
            flags.append(f"ZCR baja ({zcr:.4f}) — posible grabación")

        # 2. Spectral flux — variación espectral dinámica
        flux = feats["spectral_flux_mean"]
        s2 = float(np.clip((flux - 0.01) / (0.15 - 0.01), 0, 1))
        scores.append(s2)
        if flux < SPECTRAL_FLUX_MIN:
            flags.append(f"Flux espectral bajo ({flux:.4f}) — señal estática")

        # 3. HNR — naturalidad armónica
        hnr = feats["hnr"]
        # Voz viva: HNR 0.3–3.0; grabaciones pueden ser muy altas o bajas
        s3 = float(np.clip(1 - abs(hnr - 1.2) / 2.5, 0, 1))
        scores.append(s3)
        if hnr < NATURALNESS_FLOOR:
            flags.append(f"HNR bajo ({hnr:.3f}) — posible voz sintética")

        # 4. Sub-band energy ratio
        sbr = feats["subband_ratio"]
        # Voz viva: sbr ~ 0.3–0.9; replay: caída en altas frecuencias
        s4 = float(np.clip(1 - abs(sbr - 0.55) / 0.8, 0, 1))
        scores.append(s4)
        if sbr < REPLAY_ENERGY_RATIO:
            flags.append(f"Sub-band ratio anómalo ({sbr:.3f}) — posible replay")

        # 5. Pitch micro-variation
        pmv = feats["pitch_micro_var"]
        s5 = float(np.clip((pmv - 0.001) / (0.05 - 0.001), 0, 1))
        scores.append(s5)
        if pmv < MIN_MICRO_VARIATION:
            flags.append(f"Variación pitch baja ({pmv:.5f}) — voz demasiado perfecta")

        # 6. CPP (Cepstral Peak Prominence)
        cpp = feats["cpp"]
        s6 = float(np.clip(cpp / 0.4, 0, 1))
        scores.append(s6)

        # 7. MFCC temporal variance — grabaciones tienen menor varianza
        mtv = feats["mfcc_temporal_var"]
        s7 = float(np.clip((mtv - 50) / 2000, 0, 1))
        scores.append(s7)
        if mtv < 60:
            flags.append(f"Varianza MFCC baja ({mtv:.1f}) — posible voz grabada")

        # 8. RMS stability — voz viva tiene RMS más variable
        rms_std = feats["rms_std"]
        s8 = float(np.clip(rms_std / 0.08, 0, 1))
        scores.append(s8)

        return scores, flags

    # Persistencia

    def _load_calibration(self) -> None:
        if self.CALIBRATION_PATH.exists():
            with open(self.CALIBRATION_PATH) as f:
                self._calibration = json.load(f)
            log.debug("Calibración de liveness cargada.")
