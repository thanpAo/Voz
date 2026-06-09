# 🎙️ Sistema de Autenticación Biométrica de Voz
## Speaker Verification & Liveness Detection (Anti-Spoofing)

Sistema de seguridad biométrica **100% local** que valida la identidad de un usuario
mediante su huella de voz y verifica que la fuente es un ser humano en vivo,
rechazando ataques de replay y voces sintéticas.

---

## Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────────────────┐
│                    PIPELINE DE AUTENTICACIÓN                    │
│                                                                 │
│  Audio  ──►  [1. VAD]  ──►  [2. Anti-Spoofing]  ──►  [3. Speaker Verification]
│  Input       WebRTC         Liveness Score            Cosine Similarity
│              Agresivo 2     (8 detectores)             d-vector GE2E
│                │                 │                          │
│             has_voice?      is_live?                   is_match?
│             ratio ≥ 1s      score ≥ 0.55              sim ≥ umbral
│                │                 │                          │
│              ❌ VAD           ❌ SPOOF               ❌ IMPOSTOR
│                                                      ✅ ACCESO
└─────────────────────────────────────────────────────────────────┘
```

## Módulos

```
voice_auth/
├── config.py                    # Parámetros centrales ajustables
├── cli.py                       # Interfaz de línea de comandos
├── core/
│   ├── auth_system.py           # Orquestador: pipeline completo + lockout
│   ├── speaker_verifier.py      # Verificación de locutor (d-vector + GMM)
│   └── antispoofing.py          # Liveness detection (ensemble de 8 detectores)
├── utils/
│   ├── audio_utils.py           # Captura, VAD, pre-procesamiento, I/O
│   └── feature_extractor.py     # MFCC, embeddings profundos, features de liveness
├── tests/
│   └── test_system.py           # Suite de 13 pruebas (100% sin hardware)
└── data/                        # Voiceprints y temporales (auto-generado)
```

---

## Tecnologías y Algoritmos

### 1. Voice Activity Detection (VAD)
- **Motor**: WebRTC VAD (Google) — agresividad nivel 2
- **Frames**: 30 ms, 16 kHz mono
- **Umbral**: ≥ 1 segundo de voz activa para aceptar

### 2. Anti-Spoofing / Liveness Detection

Ensemble de **8 detectores acústicos independientes** con media ponderada:

| # | Detector | Peso | Fundamento |
|---|----------|------|-----------|
| 1 | Zero Crossing Rate (ZCR) | 20% | Grabaciones filtradas tienen ZCR anómala |
| 2 | Spectral Flux | 15% | Voz viva tiene mayor variación espectral dinámica |
| 3 | HNR (Harmonic-to-Noise Ratio) | 15% | Naturalidad armónica de la voz |
| 4 | Sub-band Energy Ratio | 15% | Replay tiene caída en altas frecuencias |
| 5 | Pitch Micro-Variation (Jitter) | 10% | Voz real tiene variaciones caóticas sutiles |
| 6 | CPP (Cepstral Peak Prominence) | 10% | Correlaciona con voz voiced natural |
| 7 | MFCC Temporal Variance | 10% | Grabaciones tienen menor varianza temporal |
| 8 | RMS Stability | 5% | Voz viva tiene energía más variable |

**Score final**: promedio ponderado ∈ [0, 1]. Umbral: 0.55 (configurable).

### 3. Speaker Verification

- **Embedding primario**: Resemblyzer d-vector GE2E (256D) — red LSTM entrenada en LibriSpeech
- **Fallback**: MFCC estadístico (240D: media + std de MFCC + Δ + ΔΔ)
- **Métrica**: Similitud coseno entre embedding de prueba y centroide de enrollamiento
- **Umbral adaptativo**: `max(0.72, µ_intra - 2σ_intra)` calculado durante enrollamiento
- **Enrollamiento mínimo**: 3 muestras de 5s

---

## Instalación

```bash
# Dependencias del sistema (Ubuntu/Debian)
sudo apt-get install portaudio19-dev libportaudio2

# Dependencias Python
pip install numpy scipy librosa scikit-learn sounddevice \
            webrtcvad noisereduce resemblyzer
```

---

## Uso

### CLI

```bash
# Enrollar usuario con micrófono (3 muestras de 5s)
python cli.py enroll alice

# Enrollar con archivos WAV existentes
python cli.py enroll alice --files muestra1.wav muestra2.wav muestra3.wav

# Autenticar (usa micrófono)
python cli.py auth alice

# Autenticar con archivo WAV
python cli.py auth alice --file prueba.wav

# Listar usuarios
python cli.py list

# Info de usuario
python cli.py info alice

# Eliminar usuario
python cli.py delete alice

# Demo completo (sin micrófono, audio sintético)
python cli.py demo

# Suite de pruebas (13 tests, sin micrófono)
python cli.py test
```

### Python API

```python
from core.auth_system import AuthSystem

system = AuthSystem()

# Enrollar con archivos
system.enroll_user("alice", audio_files=["m1.wav", "m2.wav", "m3.wav"])

# Autenticar
result = system.authenticate("alice", audio_file="prueba.wav")
if result.success:
    print("✅ Acceso concedido")
else:
    print(f"❌ Rechazado en etapa: {result.stage_failed}")
    print(f"   Motivo: {result.message}")

# Acceder a detalles
print(f"Liveness score: {result.liveness.liveness_score:.3f}")
print(f"Similitud voz:  {result.verification.similarity:.3f}")
```

---

## Defensa Anti-Spoofing

### Ataques detectados

| Tipo de ataque | Señal detectada | Detector principal |
|----------------|-----------------|-------------------|
| Replay (grabación en altavoz) | ZCR baja, sub-band ratio anómalo, HNR extremo | Detectores 1, 4, 3 |
| TTS / Voz sintética | Pitch demasiado perfecto (jitter=0), MFCC plano | Detectores 5, 7 |
| Señal pura / tono | ZCR extrema, flux espectral nulo | Detectores 1, 2 |
| Voz de otro locutor | Baja similitud coseno (etapa 3) | Speaker verifier |
| Silencio / ruido | Sin voz detectada (etapa 1) | VAD |

### Mecanismo de lockout

- **Máximo**: 3 intentos fallidos consecutivos
- **Bloqueo**: 30 segundos
- **Persistente**: survives entre reinicios del proceso

---

## Configuración (config.py)

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `VERIFICATION_THRESHOLD` | 0.72 | Similitud mínima (puede subir a 0.80 para más seguridad) |
| `LIVENESS_THRESHOLD` | 0.55 | Score mínimo de liveness |
| `ENROLL_SAMPLES` | 3 | Muestras de enrollamiento |
| `ENROLL_SECONDS` | 5 | Duración de cada muestra |
| `AUTH_SECONDS` | 3 | Duración del intento de auth |
| `MAX_AUTH_ATTEMPTS` | 3 | Intentos antes de lockout |
| `LOCKOUT_SECONDS` | 30 | Duración del lockout |
| `VAD_AGGRESSIVENESS` | 2 | 0=permisivo, 3=muy agresivo |

---

## Pre-procesamiento de Audio

Pipeline aplicado a cada muestra:

1. **Normalización de amplitud** — peak normalization a ±1.0
2. **Reducción de ruido espectral** — noisereduce (perfil de ruido de primeros 250ms)
3. **Filtro paso-banda** — Butterworth 5to orden, 80 Hz – 7 kHz
4. **Pre-énfasis** — `y[n] = x[n] - 0.97·x[n-1]` (resalta altas frecuencias)
5. **Re-normalización**

---

## Resultados de Tests

```
Suite de 13 tests — 100% PASS

  Pre-procesamiento y señal ──────────────
  ✅  Pre-procesamiento de audio
  ✅  VAD detecta voz sintética
  ✅  VAD rechaza silencio
  ✅  Extracción de features de liveness
  ✅  Shape de speaker features

  Anti-Spoofing / Liveness ───────────────
  ✅  Score de liveness en voz sintética
  ✅  Seno puro < score de voz
  ✅  Replay tiene menor score que live

  Verificación de Locutor ────────────────
  ✅  Enrollamiento y verificación básica
  ✅  Locutor diferente procesado ok
  ✅  Persistencia de voiceprint en disco

  Pipeline Completo ──────────────────────
  ✅  Pipeline de autenticación completo
  ✅  Mecanismo de lockout
```

---

## Privacidad y Seguridad

- **100% local**: ningún audio ni voiceprint se envía a servicios externos
- **Sin texto requerido**: texto-independiente (cualquier frase)
- **Voiceprints hasheados**: nombre de usuario → SHA-256[:16] en disco
- **Datos en binario**: voiceprints en pickle cifrable (integrar con `cryptography` si necesario)

---

## Limitaciones Conocidas

- El detector de liveness rechazará audio sintético simple (esperado y correcto)
- Con voz real de micrófono los scores de liveness son típicamente > 0.65
- El umbral adaptativo puede ser alto (0.94) con Resemblyzer si las muestras son muy similares entre sí — normal con d-vectors GE2E
- Para producción: complementar con challenge-response textual o frases de paso aleatorias
