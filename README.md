# perceptron-mlp

Perceptrón multicapa (MLP) con scikit-learn sobre un problema de clasificación
binaria sintético, comparado con una regresión logística como línea base.

## Qué hace

- Genera 1000 muestras con `make_classification`: 12 variables, 8 informativas,
  2 redundantes, 2 clases.
- Separa 80/20 en entrenamiento y prueba, y estandariza con `StandardScaler`.
- Entrena un `MLPClassifier` con dos capas ocultas (16 y 8 neuronas, ReLU, Adam,
  300 iteraciones).
- Entrena una `LogisticRegression` con los mismos datos.
- Imprime exactitud, ROC AUC, matriz de confusión y reporte de clasificación de
  ambos.

Todo usa `random_state=42`, así que los resultados se repiten.

## Resultados

Sobre las 200 muestras de prueba (scikit-learn 1.9.1):

| Modelo | Exactitud | ROC AUC |
|---|---:|---:|
| MLP (16, 8) | 0.945 | 0.981 |
| Regresión logística | 0.685 | 0.749 |

La regresión logística solo puede trazar una frontera lineal; el MLP aprende
una frontera no lineal y en estos datos esa diferencia vale 26 puntos de
exactitud. Con 300 iteraciones el MLP avisa `ConvergenceWarning` (todavía no
había convergido del todo), lo que deja margen para ajustar `max_iter`.

## Cómo correrlo

```
pip install -r requirements.txt
python perceptron_mlp.py
```
