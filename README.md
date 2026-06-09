# Sistema de Reconocimiento de Voz

Proyecto final - ESCOM IPN

Sistema de reconocimiento de voz basico para vocabulario reducido, implementado desde cero
con tecnicas de procesamiento digital de senales y aprendizaje automatico.
Sin APIs externas ni modelos preentrenados.

## Arquitectura

```
Audio WAV --> [Preprocesamiento] --> [Extraccion MFCC] --> [Modelo RNN] --> Palabra predicha
              normalizacion          13 MFCCs + deltas     GRU bidireccional
              filtro wiener          = 39 features/frame   PyTorch
              paso-banda 80-7kHz
              pre-enfasis
```

Modulo extra de autenticacion:
```
Audio WAV --> [Preprocesamiento] --> [Extraccion MFCC] --> [Modelo GMM] --> Verificacion locutor
                                                           scikit-learn
```

## Estructura del proyecto

```
Voz/
├── config.py                    # parametros centrales
├── cli.py                       # interfaz de linea de comandos
├── requirements.txt             # dependencias
├── core/
│   ├── preprocessor.py          # pipeline de preprocesamiento
│   ├── feature_extractor.py     # extraccion de MFCCs
│   ├── neural_model.py          # RNN (GRU) en PyTorch - ASR principal
│   ├── gmm_speaker.py           # GMM para autenticacion (extra)
│   └── recognizer.py            # interfaz de reconocimiento
├── utils/
│   ├── audio_utils.py           # carga/guardado de audio
│   └── dataset.py               # descarga de corpus y DataLoaders
├── evaluation/
│   └── metrics.py               # accuracy, WER, matriz de confusion
├── tests/
│   └── test_system.py           # suite de 13 tests
└── data/
    ├── corpus/                  # corpus descargado (auto)
    ├── models/                  # modelos entrenados
    └── voiceprints/             # huellas de voz (GMM auth)
```

## Requisitos

```bash
pip install -r requirements.txt
```

Dependencias: numpy, scipy, librosa, torch, scikit-learn, matplotlib

## Uso

### Sistema ASR (proyecto principal)

```bash
# 1. descargar corpus (Google Speech Commands mini, ~180MB)
python cli.py download

# 2. entrenar modelo RNN
python cli.py train
python cli.py train --epochs 50 --lr 0.0005

# 3. reconocer una palabra
python cli.py recognize --file audio.wav

# 4. evaluar modelo en test set
python cli.py evaluate
python cli.py evaluate --plot
```

### Autenticacion de locutor (modulo extra)

```bash
# enrollar con archivos WAV
python cli.py enroll alice --files muestra1.wav muestra2.wav muestra3.wav

# enrollar con microfono
python cli.py enroll alice

# verificar (reconoce palabra + verifica identidad)
python cli.py verify alice --file prueba.wav
```

### Utilidades

```bash
# demo rapido sin corpus ni microfono
python cli.py demo

# ejecutar tests (no requiere corpus)
python cli.py test
```

## Pipeline de preprocesamiento

1. Normalizacion de amplitud (peak normalization a [-1, 1])
2. Reduccion de ruido (filtro de Wiener, scipy.signal.wiener)
3. Filtro paso-banda (Butterworth orden 5, 80 Hz - 7 kHz)
4. Pre-enfasis (y[n] = x[n] - 0.97 * x[n-1])
5. Re-normalizacion

## Extraccion de caracteristicas

MFCCs (Mel-Frequency Cepstral Coefficients):
- 13 coeficientes MFCC base
- 13 coeficientes delta (primera derivada)
- 13 coeficientes delta-delta (segunda derivada)
- Total: 39 features por frame
- Ventana: 25ms, hop: 10ms, FFT: 512 puntos

Representaciones:
- Secuencia fija (100 frames x 39 features) para el modelo RNN
- Vector estadistico (78-d: media + std) para el modelo GMM

## Modelos

### RNN - ASR principal
- GRU bidireccional con 2 capas
- 128 unidades ocultas (256 con bidireccional)
- Batch normalization + dropout (0.3)
- Clasificacion sobre 8 palabras del vocabulario
- Optimizador: Adam con learning rate scheduling

### GMM - Autenticacion de locutor (extra)
- Gaussian Mixture Model con 16 componentes
- Covarianza diagonal
- Un modelo por usuario enrollado
- Verificacion por log-likelihood promedio

## Vocabulario

8 palabras del corpus Google Speech Commands (mini):

| Palabra | Significado |
|---------|-------------|
| down    | abajo       |
| go      | ir          |
| left    | izquierda   |
| no      | no          |
| right   | derecha     |
| stop    | detener     |
| up      | arriba      |
| yes     | si          |

## Evaluacion

Metricas implementadas:
- Accuracy (tasa de aciertos)
- WER (Word Error Rate)
- Matriz de confusion (texto y grafica)
- Accuracy por palabra

## Herramientas utilizadas

- Python
- NumPy, SciPy (procesamiento de senales, filtros)
- librosa (extraccion de MFCCs)
- PyTorch (red neuronal RNN)
- scikit-learn (modelo GMM)
- matplotlib (visualizacion)