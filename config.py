import os

#  Rutas 
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
MODELS_DIR      = os.path.join(BASE_DIR, "models")
VOICEPRINTS_DIR = os.path.join(DATA_DIR, "voiceprints")
TEMP_DIR        = os.path.join(DATA_DIR, "temp")

for d in (DATA_DIR, MODELS_DIR, VOICEPRINTS_DIR, TEMP_DIR):
    os.makedirs(d, exist_ok=True)

#  Audio 
SAMPLE_RATE      = 16_000   # Hz – estándar para procesamiento de voz
CHANNELS         = 1
FRAME_DURATION   = 30       # ms – para VAD (10, 20 o 30)
ENROLL_SECONDS   = 5        # duración de cada muestra de enrollamiento
AUTH_SECONDS     = 3        # duración del intento de autenticación

#  Feature Extraction 
N_MFCC          = 40        # coeficientes MFCC
N_MELS          = 80
HOP_LENGTH      = 160       # 10 ms a 16 kHz
WIN_LENGTH      = 400       # 25 ms a 16 kHz
N_FFT           = 512

#  Speaker Verification 
ENROLL_SAMPLES         = 3          # muestras mínimas para enrolar
VERIFICATION_THRESHOLD = 0.72       # similitud coseno mínima (0-1)
GMM_N_COMPONENTS       = 16         # mezclas del modelo GMM de fondo

#  Anti-Spoofing / Liveness 
# Umbrales empíricos — ajustables por entorno
LIVENESS_THRESHOLD     = 0.38       # score mínimo para considerar voz viva
REPLAY_ENERGY_RATIO    = 0.01       # variación mínima de energía sub-banda
ZCRT_THRESHOLD         = 0.03       # Zero-Crossing Rate mínima (voz viva > grabación)
SPECTRAL_FLUX_MIN      = 0.01       # flujo espectral mínimo esperado en voz real
NATURALNESS_FLOOR      = 0.08       # piso de naturalidad (armonics/noise ratio)
MIN_MICRO_VARIATION    = 0.0      # variación micro-prosódica mínima

#  VAD 
VAD_AGGRESSIVENESS = 2              # 0=permisivo … 3=agresivo
VAD_MIN_SPEECH_SEC = 1.0           # segundos mínimos de voz detectada

#  Security 
MAX_AUTH_ATTEMPTS   = 3
LOCKOUT_SECONDS     = 30
