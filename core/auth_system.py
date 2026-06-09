from __future__ import annotations
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    ENROLL_SECONDS, AUTH_SECONDS, ENROLL_SAMPLES,
    MAX_AUTH_ATTEMPTS, LOCKOUT_SECONDS, DATA_DIR,
)
from utils.audio_utils import (
    record_audio, preprocess_audio, detect_voice_activity,
    extract_voiced_segments, load_audio_file, save_audio,
)
from core.antispoofing   import LivenessDetector, LivenessResult
from core.speaker_verifier import SpeakerVerifier, VerificationResult

log = logging.getLogger(__name__)


@dataclass
class AuthResult:
    success:           bool
    user_id:           str
    stage_failed:      str            # 'vad' | 'liveness' | 'speaker' | ''
    liveness:          Optional[LivenessResult]
    verification:      Optional[VerificationResult]
    timestamp:         float = field(default_factory=time.time)
    message:           str = ""

    def summary(self) -> str:
        if self.success:
            return f"ACCESO CONCEDIDO  →  {self.user_id}"
        return f"ACCESO DENEGADO  [{self.stage_failed.upper()}]  → {self.message}"


class AuthSystem:
    """
    Sistema completo de autenticación biométrica de voz con anti-spoofing.
    """

    ATTEMPTS_FILE = Path(DATA_DIR) / "auth_attempts.json"

    def __init__(self):
        self.verifier = SpeakerVerifier()
        self.detector = LivenessDetector()
        self._attempts: dict[str, dict] = {}
        self._load_attempts()

    # Enrollamiento 

    def enroll_user(self, user_id: str,
                    audio_files: list[str] | None = None) -> None:
        """
        Enrolla un usuario.
        Si audio_files es None, graba las muestras en tiempo real.
        Si audio_files es una lista de rutas WAV, las usa directamente.
        """
        print(f"\n{'═'*60}")
        print(f"  ENROLLAMIENTO: {user_id}")
        print(f"{'═'*60}")

        samples: list[np.ndarray] = []

        if audio_files:
            for path in audio_files[:max(ENROLL_SAMPLES, len(audio_files))]:
                audio = load_audio_file(path)
                audio = preprocess_audio(audio)
                samples.append(audio)
                print(f" Muestra cargada: {path}")
        else:
            print(f"\n  Se grabarán {ENROLL_SAMPLES} muestras de {ENROLL_SECONDS}s cada una.")
            print("  Pronuncia una frase como: 'Mi voz es mi pasaporte, verifícame'\n")
            for i in range(ENROLL_SAMPLES):
                input(f"  [Muestra {i+1}/{ENROLL_SAMPLES}] Presiona ENTER y habla…")
                audio = record_audio(
                    ENROLL_SECONDS,
                    f"Grabando muestra {i+1}/{ENROLL_SAMPLES}…"
                )
                audio = preprocess_audio(audio)
                has_voice, ratio = detect_voice_activity(audio)
                if not has_voice:
                    print("  ⚠️  No se detectó voz suficiente. Repite la muestra.")
                    i -= 1
                    continue
                samples.append(audio)
                # Guardar muestra en disco (opcional)
                save_audio(audio, Path(DATA_DIR) / "temp" / f"{user_id}_sample_{i}.wav")
                print(f" Muestra {i+1} registrada. (VAD: {ratio:.0%} voz)")

        # Calibrar liveness con muestras reales
        print("\n Calibrando detector de liveness…")
        self.detector.calibrate(samples)

        # Enrollar voiceprint
        print("  Generando voiceprint…")
        self.verifier.enroll(user_id, samples)

        info = self.verifier.get_user_info(user_id)
        print(f"\n  Usuario '{user_id}' enrollado exitosamente.")
        print(f"    Muestras:  {info['n_samples']}")
        print(f"    Umbral:    {info['adaptive_threshold']:.3f}")
        print(f"    Embedding: {info['embedding_dim']}D")
        print(f"{'═'*60}\n")

    # ── Autenticación ──────────────────────────────────────────────────────

    def authenticate(self, user_id: str,
                     audio_file: str | None = None) -> AuthResult:
        #Ejecuta el pipeline completo de autenticación.
        #audio_file: ruta WAV opcional (si None, graba en tiempo real).
        print(f"\n{'─'*60}")
        print(f"  AUTENTICACIÓN: {user_id}")
        print(f"{'─'*60}")

        # Verificar lockout
        lock_result = self._check_lockout(user_id)
        if lock_result:
            return lock_result

        # Verificar enrollamiento
        if not self.verifier.is_enrolled(user_id):
            return self._fail("speaker", user_id, None, None,
                              f"Usuario '{user_id}' no está registrado.")

        # Captura
        if audio_file:
            audio = load_audio_file(audio_file)
            print(f"  Usando archivo: {audio_file}")
        else:
            input(f"\n  Presiona ENTER y habla ({AUTH_SECONDS}s)…")
            audio = record_audio(AUTH_SECONDS, "Grabando intento de autenticación…")

        audio = preprocess_audio(audio)

        # Stage 1: VAD 
        print("\n  [1/3] Detectando actividad vocal…")
        has_voice, vad_ratio = detect_voice_activity(audio)
        if not has_voice:
            return self._fail("vad", user_id, None, None,
                              f"No se detectó voz suficiente (VAD: {vad_ratio:.0%}).")
        print(f"        VAD OK — {vad_ratio:.0%} frames de voz")

        # Extraer solo segmentos hablados
        voiced_audio = extract_voiced_segments(audio)

        # Stage 2: Anti-Spoofing 
        print("\n  [2/3] Analizando liveness (anti-spoofing)…")
        liveness = self.detector.analyze(voiced_audio)
        print(f"        {liveness.summary()}")

        if not liveness.is_live:
            self._register_attempt(user_id, success=False)
            return self._fail("liveness", user_id, liveness, None,
                              "Detección de liveness fallida — posible ataque de spoofing.")

        # Stage 3: Speaker Verification
        print("\n  [3/3] Verificando identidad del locutor…")
        verification = self.verifier.verify(user_id, voiced_audio)
        print(f"        {verification.summary()}")

        if not verification.is_match:
            self._register_attempt(user_id, success=False)
            return self._fail("speaker", user_id, liveness, verification,
                              f"Similitud insuficiente ({verification.similarity:.3f} "
                              f"< {verification.threshold:.3f}).")

        # Éxito 
        self._register_attempt(user_id, success=True)
        result = AuthResult(
            success=True,
            user_id=user_id,
            stage_failed="",
            liveness=liveness,
            verification=verification,
            message="Autenticación exitosa.",
        )
        print(f"\n  {result.summary()}")
        print(f"{'─'*60}\n")
        return result

    # Gestión de usuarios

    def delete_user(self, user_id: str) -> bool:
        ok = self.verifier.delete_user(user_id)
        if ok:
            self._attempts.pop(user_id, None)
            self._save_attempts()
        return ok

    def list_users(self) -> list[str]:
        return self.verifier.list_users()

    def user_info(self, user_id: str) -> dict | None:
        return self.verifier.get_user_info(user_id)

    # Gestión de intentos / lockout 

    def _check_lockout(self, user_id: str) -> AuthResult | None:
        rec = self._attempts.get(user_id, {})
        fails = rec.get("consecutive_fails", 0)
        last  = rec.get("last_fail_time", 0)

        if fails >= MAX_AUTH_ATTEMPTS:
            elapsed = time.time() - last
            remaining = LOCKOUT_SECONDS - elapsed
            if remaining > 0:
                msg = (f"Cuenta bloqueada por {remaining:.0f}s "
                       f"({fails} intentos fallidos).")
                print(f"\n  bloquado {msg}")
                return self._fail("lockout", user_id, None, None, msg)
            # Lockout expirado — reset
            rec["consecutive_fails"] = 0
            self._save_attempts()
        return None

    def _register_attempt(self, user_id: str, success: bool) -> None:
        rec = self._attempts.setdefault(user_id, {})
        if success:
            rec["consecutive_fails"] = 0
        else:
            rec["consecutive_fails"] = rec.get("consecutive_fails", 0) + 1
            rec["last_fail_time"] = time.time()
        self._save_attempts()

    def _fail(self, stage: str, user_id: str,
              liveness, verification, message: str) -> AuthResult:
        result = AuthResult(
            success=False,
            user_id=user_id,
            stage_failed=stage,
            liveness=liveness,
            verification=verification,
            message=message,
        )
        print(f"\n  {result.summary()}")
        print(f"{'─'*60}\n")
        return result

    def _load_attempts(self) -> None:
        if self.ATTEMPTS_FILE.exists():
            with open(self.ATTEMPTS_FILE) as f:
                self._attempts = json.load(f)

    def _save_attempts(self) -> None:
        self.ATTEMPTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ATTEMPTS_FILE, "w") as f:
            json.dump(self._attempts, f, indent=2)
