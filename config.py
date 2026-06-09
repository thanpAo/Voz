import os

# rutas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CORPUS_DIR = os.path.join(DATA_DIR, "corpus")
MODELS_DIR = os.path.join(DATA_DIR, "models")
VOICEPRINTS_DIR = os.path.join(DATA_DIR, "voiceprints")

for d in (DATA_DIR, CORPUS_DIR, MODELS_DIR, VOICEPRINTS_DIR):
    os.makedirs(d, exist_ok=True)

# audio
SAMPLE_RATE = 16000
CHANNELS = 1

# mfcc
N_MFCC = 13
N_MELS = 40
HOP_LENGTH = 160    # 10ms a 16kHz
WIN_LENGTH = 400    # 25ms a 16kHz
N_FFT = 512
MAX_FRAMES = 100    # frames por muestra (~1s a 16kHz)

# vocabulario (mini speech commands)
VOCABULARY = ["down", "go", "left", "no", "right", "stop", "up", "yes"]
LABEL_MAP = {word: i for i, word in enumerate(VOCABULARY)}
CORPUS_URL = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"

# entrenamiento rnn
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3

# gmm speaker (modulo extra de autenticacion)
GMM_N_COMPONENTS = 16
ENROLL_SAMPLES = 3
