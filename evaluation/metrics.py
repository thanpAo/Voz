from __future__ import annotations
import logging
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import VOCABULARY, MODELS_DIR

log = logging.getLogger(__name__)


def calculateAccuracy(predictions: list, labels: list) -> float:
    """accuracy simple: correctos / total"""
    if not predictions:
        return 0.0
    correct = sum(1 for p, l in zip(predictions, labels) if p == l)
    return correct / len(predictions)


def calculateWer(predicted: list, reference: list) -> float:
    """word error rate usando distancia de edicion
    para reconocimiento de palabras sueltas, wer = 1 - accuracy
    pero se implementa con levenshtein por si se usa con frases"""
    if not reference:
        return 0.0

    errors = 0
    for pred, ref in zip(predicted, reference):
        if isinstance(pred, str) and isinstance(ref, str):
            # para palabras sueltas es simple
            if pred != ref:
                errors += 1
        else:
            # levenshtein para secuencias
            errors += _editDistance(pred, ref)

    return errors / len(reference)


def _editDistance(seq1, seq2) -> int:
    """distancia de levenshtein entre dos secuencias"""
    if isinstance(seq1, str):
        seq1 = seq1.split()
    if isinstance(seq2, str):
        seq2 = seq2.split()

    n, m = len(seq1), len(seq2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # delete
                dp[i][j - 1] + 1,      # insert
                dp[i - 1][j - 1] + cost  # replace
            )
    return dp[n][m]


def confusionMatrix(predictions: list, labels: list, classes: list) -> np.ndarray:
    """genera matriz de confusion NxN"""
    n = len(classes)
    classToIdx = {c: i for i, c in enumerate(classes)}
    matrix = np.zeros((n, n), dtype=int)

    for pred, label in zip(predictions, labels):
        if pred in classToIdx and label in classToIdx:
            matrix[classToIdx[label]][classToIdx[pred]] += 1

    return matrix


def evaluateModel(model, testLoader, vocab: list = None) -> dict:
    """evalua el modelo en el testLoader y retorna metricas"""
    if vocab is None:
        vocab = VOCABULARY

    device = next(model.parameters()).device
    model.eval()

    allPreds = []
    allLabels = []

    with torch.no_grad():
        for features, labels in testLoader:
            features = features.to(device)
            outputs = model(features)
            _, predicted = torch.max(outputs, 1)

            predWords = [vocab[idx] for idx in predicted.cpu().numpy()]
            labelWords = [vocab[idx] for idx in labels.numpy()]

            allPreds.extend(predWords)
            allLabels.extend(labelWords)

    accuracy = calculateAccuracy(allPreds, allLabels)
    wer = calculateWer(allPreds, allLabels)
    confMat = confusionMatrix(allPreds, allLabels, vocab)

    # accuracy por clase
    perClass = {}
    for word in vocab:
        wordPreds = [p for p, l in zip(allPreds, allLabels) if l == word]
        wordLabels = [l for l in allLabels if l == word]
        if wordLabels:
            perClass[word] = calculateAccuracy(wordPreds, wordLabels)
        else:
            perClass[word] = 0.0

    return {
        "accuracy": accuracy,
        "wer": wer,
        "confMatrix": confMat,
        "predictions": allPreds,
        "labels": allLabels,
        "perClass": perClass,
    }


def printReport(results: dict, vocab: list = None) -> None:
    """imprime reporte de evaluacion"""
    if vocab is None:
        vocab = VOCABULARY

    acc = results["accuracy"]
    wer = results["wer"]

    print(f"\n  Accuracy: {acc * 100:.2f}%")
    print(f"  WER:      {wer * 100:.2f}%")

    # accuracy por clase
    print("\n  Accuracy por palabra:")
    perClass = results.get("perClass", {})
    for word in vocab:
        wordAcc = perClass.get(word, 0.0)
        bar = "#" * int(wordAcc * 20)
        print(f"    {word:8s} {wordAcc * 100:5.1f}%  {bar}")

    # matriz de confusion como texto
    confMat = results.get("confMatrix")
    if confMat is not None:
        print("\n  Matriz de confusion:")
        # header
        header = "         " + " ".join(f"{w[:4]:>5s}" for w in vocab)
        print(f"  {header}")
        for i, word in enumerate(vocab):
            row = " ".join(f"{confMat[i][j]:5d}" for j in range(len(vocab)))
            print(f"  {word:8s} {row}")


def plotConfusionMatrix(confMat: np.ndarray, classes: list,
                        savePath: str = None) -> None:
    """grafica la matriz de confusion con matplotlib"""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib no disponible, no se puede graficar")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(confMat, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Real",
        xlabel="Prediccion",
        title="Matriz de Confusion",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # numeros en las celdas
    thresh = confMat.max() / 2.0
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, format(confMat[i, j], "d"),
                    ha="center", va="center",
                    color="white" if confMat[i, j] > thresh else "black")

    fig.tight_layout()

    if savePath:
        plt.savefig(savePath, dpi=150)
        print(f"  Matriz guardada en {savePath}")
    else:
        plt.show()
