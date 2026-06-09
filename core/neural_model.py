from __future__ import annotations
import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    VOCABULARY, LABEL_MAP, MODELS_DIR, MAX_FRAMES, N_MFCC,
    HIDDEN_SIZE, NUM_LAYERS, DROPOUT, EPOCHS, LEARNING_RATE,
)

log = logging.getLogger(__name__)

# deteccion de dispositivo
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SpeechRNN(nn.Module):
    """gru bidireccional para clasificacion de palabras"""

    def __init__(self, inputSize=N_MFCC * 3, hiddenSize=HIDDEN_SIZE,
                 numLayers=NUM_LAYERS, numClasses=len(VOCABULARY), dropout=DROPOUT):
        super().__init__()
        self.gru = nn.GRU(
            inputSize, hiddenSize, numLayers,
            batch_first=True, dropout=dropout if numLayers > 1 else 0,
            bidirectional=True,
        )
        self.batchNorm = nn.BatchNorm1d(hiddenSize * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hiddenSize * 2, numClasses)

    def forward(self, x):
        # x: (batch, frames, features)
        out, _ = self.gru(x)
        # tomar el ultimo frame (ambas direcciones concatenadas)
        out = out[:, -1, :]
        out = self.batchNorm(out)
        out = self.dropout(out)
        out = self.fc(out)
        return out


def trainModel(trainLoader, valLoader, numEpochs=EPOCHS,
               lr=LEARNING_RATE, savePath=None):
    """entrena el modelo rnn y guarda el mejor por val accuracy"""
    if savePath is None:
        savePath = os.path.join(MODELS_DIR, "speech_rnn.pth")

    model = SpeechRNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    history = {"trainLoss": [], "valLoss": [], "valAcc": []}
    bestAcc = 0.0
    bestEpoch = 0

    print(f"  Entrenando en {DEVICE} | {numEpochs} epocas")
    print(f"  Modelo: GRU bidireccional ({HIDDEN_SIZE}h, {NUM_LAYERS} capas)")

    for epoch in range(numEpochs):
        # entrenamiento
        model.train()
        totalLoss = 0.0
        nBatches = 0
        for features, labels in trainLoader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            totalLoss += loss.item()
            nBatches += 1

        avgTrainLoss = totalLoss / max(nBatches, 1)

        # validacion
        model.eval()
        valLoss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for features, labels in valLoader:
                features = features.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(features)
                loss = criterion(outputs, labels)
                valLoss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avgValLoss = valLoss / max(len(valLoader), 1)
        valAcc = correct / max(total, 1) * 100

        history["trainLoss"].append(avgTrainLoss)
        history["valLoss"].append(avgValLoss)
        history["valAcc"].append(valAcc)

        scheduler.step(valAcc)

        # guardar mejor modelo
        if valAcc > bestAcc:
            bestAcc = valAcc
            bestEpoch = epoch + 1
            os.makedirs(os.path.dirname(savePath), exist_ok=True)
            torch.save(model.state_dict(), savePath)

        print(f"  epoca {epoch + 1:3d}/{numEpochs} | "
              f"train_loss: {avgTrainLoss:.4f} | "
              f"val_loss: {avgValLoss:.4f} | "
              f"val_acc: {valAcc:.1f}%"
              f"{' *' if epoch + 1 == bestEpoch else ''}")

    history["bestEpoch"] = bestEpoch
    history["bestAcc"] = bestAcc
    print(f"\n  Mejor modelo: epoca {bestEpoch} con {bestAcc:.1f}% accuracy")
    print(f"  Guardado en: {savePath}")

    return history


def loadModel(path: str = None) -> SpeechRNN:
    """carga un modelo entrenado"""
    if path is None:
        path = os.path.join(MODELS_DIR, "speech_rnn.pth")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Modelo no encontrado en {path}. Entrena primero.")

    model = SpeechRNN()
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()
    return model


def predictBatch(model, features):
    """prediccion en batch, retorna (palabras, confianzas)"""
    model.eval()
    with torch.no_grad():
        if isinstance(features, np.ndarray):
            features = torch.FloatTensor(features)
        if features.dim() == 2:
            features = features.unsqueeze(0)
        features = features.to(DEVICE)

        outputs = model(features)
        probs = torch.softmax(outputs, dim=1)
        confidences, indices = torch.max(probs, dim=1)

        words = [VOCABULARY[idx] for idx in indices.cpu().numpy()]
        confs = confidences.cpu().numpy().tolist()

    return words, confs
