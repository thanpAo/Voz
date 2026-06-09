from __future__ import annotations
import argparse
import logging
import sys
import os
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def setupLogging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


# -- comandos --

def cmdDownload(args) -> int:
    """descarga el corpus de speech commands"""
    from utils.dataset import downloadCorpus
    print("\nDescargando corpus...")
    path = downloadCorpus()
    print(f"Corpus listo en: {path}\n")
    return 0


def cmdTrain(args) -> int:
    """entrena el modelo rnn"""
    from utils.dataset import getDataLoaders
    from core.neural_model import trainModel

    print("\nPreparando datos...")
    trainLoader, valLoader, testLoader = getDataLoaders()

    print("\nIniciando entrenamiento...\n")
    history = trainModel(
        trainLoader, valLoader,
        numEpochs=args.epochs,
        lr=args.lr,
    )

    # evaluacion rapida en test set
    if args.evaluate:
        from core.neural_model import loadModel
        from evaluation.metrics import evaluateModel, printReport
        from config import VOCABULARY

        print("\nEvaluando en conjunto de test...")
        model = loadModel()
        results = evaluateModel(model, testLoader, VOCABULARY)
        printReport(results, VOCABULARY)

    return 0


def cmdRecognize(args) -> int:
    """reconoce una palabra desde un archivo de audio"""
    from core.recognizer import SpeechRecognizer

    recognizer = SpeechRecognizer()
    word, confidence = recognizer.recognize(args.file)
    print(f"\n  Palabra reconocida: {word}")
    print(f"  Confianza: {confidence:.2%}\n")
    return 0


def cmdEvaluate(args) -> int:
    """evalua el modelo en el test set"""
    from utils.dataset import getDataLoaders
    from core.neural_model import loadModel
    from evaluation.metrics import evaluateModel, printReport, plotConfusionMatrix
    from config import VOCABULARY, MODELS_DIR

    print("\nPreparando datos de test...")
    _, _, testLoader = getDataLoaders()

    print("Cargando modelo...")
    model = loadModel()

    print("Evaluando...")
    results = evaluateModel(model, testLoader, VOCABULARY)
    printReport(results, VOCABULARY)

    # graficar si se pide
    if args.plot:
        savePath = os.path.join(MODELS_DIR, "confusion_matrix.png")
        plotConfusionMatrix(results["confMatrix"], VOCABULARY, savePath)

    return 0


def cmdEnroll(args) -> int:
    """enrolla un usuario para autenticacion por voz (modulo extra)"""
    import numpy as np
    from core.gmm_speaker import GmmSpeakerModel
    from utils.audio_utils import loadAudio, recordAudio
    from config import ENROLL_SAMPLES

    speaker = GmmSpeakerModel()
    samples = []

    if args.files:
        for path in args.files:
            audio = loadAudio(path)
            samples.append(audio)
            print(f"  Muestra cargada: {path}")
    else:
        print(f"\n  Se grabaran {ENROLL_SAMPLES} muestras de 3 segundos cada una.")
        for i in range(ENROLL_SAMPLES):
            input(f"  [{i + 1}/{ENROLL_SAMPLES}] Presiona ENTER y habla...")
            audio = recordAudio(3.0)
            samples.append(audio)

    print(f"\nEnrollando usuario '{args.user}'...")
    speaker.enroll(args.user, samples)
    print("Enrollamiento completado.\n")
    return 0


def cmdVerify(args) -> int:
    """verifica un usuario y reconoce la palabra (modulo extra)"""
    from core.gmm_speaker import GmmSpeakerModel
    from utils.audio_utils import loadAudio, recordAudio

    speaker = GmmSpeakerModel()

    if args.file:
        audio = loadAudio(args.file)
    else:
        input("\n  Presiona ENTER y habla (3s)...")
        audio = recordAudio(3.0)

    # verificar locutor
    print(f"\n  Verificando identidad de '{args.user}'...")
    isMatch, score = speaker.verify(args.user, audio)

    if isMatch:
        print(f"  Locutor verificado (score: {score:.2f})")
    else:
        print(f"  Locutor NO verificado (score: {score:.2f})")

    # intentar reconocer la palabra si hay modelo entrenado
    try:
        from core.recognizer import SpeechRecognizer
        recognizer = SpeechRecognizer()
        word, confidence = recognizer.recognizeAudio(audio)
        print(f"  Palabra reconocida: {word} ({confidence:.1%})")
    except FileNotFoundError:
        print("  (modelo ASR no entrenado, no se puede reconocer la palabra)")

    status = "ACCESO CONCEDIDO" if isMatch else "ACCESO DENEGADO"
    print(f"\n  {status}\n")
    return 0 if isMatch else 1


def cmdTest(args) -> int:
    """ejecuta la suite de tests"""
    from tests.test_system import runAllTests
    success = runAllTests()
    return 0 if success else 1


def cmdDemo(args) -> int:
    """demo rapido con audio sintetico"""
    import numpy as np
    import scipy.signal as sc_signal
    from config import SAMPLE_RATE
    from core.preprocessor import preprocessAudio
    from core.feature_extractor import extractMfcc, extractMfccFixedLength
    from core.neural_model import SpeechRNN, predictBatch

    print("\nDemo del sistema de reconocimiento de voz")
    print("(usando audio sintetico, no se requiere microfono)\n")

    # generar audio sintetico tipo voz
    def synthAudio(f0=130, duration=1.0, seed=0):
        rng = np.random.default_rng(seed)
        n = int(SAMPLE_RATE * duration)
        t = np.linspace(0, duration, n, endpoint=False)
        sig = sum((1 / h) * np.sin(2 * np.pi * h * f0 * t) for h in range(1, 8))
        noise = rng.standard_normal(n) * 0.05
        audio = (sig + noise).astype(np.float32)
        peak = np.max(np.abs(audio))
        return audio / peak * 0.8

    # 1. preprocesamiento
    print("1. Preprocesamiento")
    audio = synthAudio()
    processed = preprocessAudio(audio)
    print(f"   entrada: {len(audio)} samples")
    print(f"   salida:  {len(processed)} samples, max={np.max(np.abs(processed)):.4f}")

    # 2. extraccion de mfcc
    print("\n2. Extraccion de MFCC")
    mfcc = extractMfcc(processed)
    print(f"   mfcc shape: {mfcc.shape} (frames x features)")
    mfccFixed = extractMfccFixedLength(processed)
    print(f"   mfcc fixed: {mfccFixed.shape} (padded para RNN)")

    # 3. modelo rnn (sin entrenar, solo forward pass)
    print("\n3. Modelo RNN (forward pass con pesos aleatorios)")
    model = SpeechRNN()
    model.eval()
    import torch
    x = torch.FloatTensor(mfccFixed).unsqueeze(0)
    words, confs = predictBatch(model, x)
    print(f"   prediccion (modelo sin entrenar): '{words[0]}' ({confs[0]:.1%})")
    print("   (resultado aleatorio porque el modelo no esta entrenado)")

    # 4. intento con modelo entrenado si existe
    try:
        from core.recognizer import SpeechRecognizer
        recognizer = SpeechRecognizer()
        word, conf = recognizer.recognizeAudio(audio)
        print(f"\n4. Reconocimiento con modelo entrenado")
        print(f"   prediccion: '{word}' ({conf:.1%})")
    except FileNotFoundError:
        print(f"\n4. Modelo entrenado no disponible")
        print("   Ejecuta 'python cli.py download' y luego 'python cli.py train'")

    print("\nDemo completado.\n")
    return 0


# -- parser --

def buildParser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="voz",
        description="Sistema de Reconocimiento de Voz - ESCOM IPN",
    )
    p.add_argument("-v", "--verbose", action="store_true",
                   help="activar logging detallado")
    sub = p.add_subparsers(dest="command", required=True)

    # download
    sub.add_parser("download", help="descargar corpus de speech commands")

    # train
    t = sub.add_parser("train", help="entrenar modelo RNN")
    t.add_argument("--epochs", type=int, default=30, help="numero de epocas")
    t.add_argument("--lr", type=float, default=0.001, help="learning rate")
    t.add_argument("--evaluate", action="store_true", default=True,
                   help="evaluar en test set despues de entrenar")

    # recognize
    r = sub.add_parser("recognize", help="reconocer palabra en audio")
    r.add_argument("--file", required=True, help="archivo WAV")

    # evaluate
    e = sub.add_parser("evaluate", help="evaluar modelo en test set")
    e.add_argument("--plot", action="store_true", help="graficar matriz de confusion")

    # enroll (modulo extra)
    en = sub.add_parser("enroll", help="enrollar usuario (autenticacion)")
    en.add_argument("user", help="ID del usuario")
    en.add_argument("--files", nargs="+", metavar="WAV",
                    help="archivos WAV de muestra")

    # verify (modulo extra)
    v = sub.add_parser("verify", help="verificar usuario (autenticacion)")
    v.add_argument("user", help="ID del usuario")
    v.add_argument("--file", help="archivo WAV de prueba")

    # test
    sub.add_parser("test", help="ejecutar suite de pruebas")

    # demo
    sub.add_parser("demo", help="demo con audio sintetico")

    return p


def main() -> int:
    parser = buildParser()
    args = parser.parse_args()
    setupLogging(args.verbose)

    dispatch = {
        "download":  cmdDownload,
        "train":     cmdTrain,
        "recognize": cmdRecognize,
        "evaluate":  cmdEvaluate,
        "enroll":    cmdEnroll,
        "verify":    cmdVerify,
        "test":      cmdTest,
        "demo":      cmdDemo,
    }
    try:
        return dispatch[args.command](args)
    except Exception as e:
        print(f"\n  Error: {e}\n")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
