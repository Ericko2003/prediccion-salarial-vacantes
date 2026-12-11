# Evidencia: evaluacion de los modelos (Scrums 38-40)

Modelos evaluados: los entrenados en los Scrums 34 (Random Forest) y 36 (XGBoost), con sus
hiperparametros iniciales. Se reportan tres conjuntos: entrenamiento (1540), prueba
(386) y validacion cruzada de 5 pliegues sobre los 1926 registros.

## Scrum 38 - Calcular MAE de los modelos
El MAE (error absoluto medio) indica, en pesos, cuanto se equivoca el modelo en promedio.

| Modelo | MAE entrenamiento | MAE prueba | MAE validacion cruzada |
|---|---|---|---|
| Random Forest | $47,384 | $50,646 | $52,253 (±$3,521) |
| XGBoost | $44,141 | $50,317 | $50,756 (±$4,527) |

Referencia: predecir siempre la mediana del entrenamiento da un MAE de prueba de $58,479.

## Scrum 39 - Calcular R2 de los modelos
El R2 indica que proporcion de la variacion del salario explica el modelo (1 = perfecto,
0 = igual que predecir el promedio, negativo = peor que el promedio).

| Modelo | R2 entrenamiento | R2 prueba | R2 validacion cruzada |
|---|---|---|---|
| Random Forest | 0.48 | 0.24 | 0.25 (±0.09) |
| XGBoost | 0.51 | 0.26 | 0.30 (±0.10) |

## Scrum 40 - Comparar el desempeno de los modelos
- Menor MAE en validacion cruzada: **XGBoost** ($50,756 frente a $52,253).
- Diferencia: $1,496, menor que la desviacion estandar entre pliegues (±$4,527),
  por lo que la diferencia no es concluyente: ambos modelos rinden de forma parecida.
- Ambos modelos rinden mejor en entrenamiento que en prueba (sobreajuste esperable con 1540 registros).
- Ambos superan a la referencia de predecir la mediana ($58,479).
- Grafica: `figures/12_comparacion_modelos.png`. Tabla: `reports/metricas_modelos.csv`.

Siguiente paso: ajustar hiperparametros de ambos modelos (Scrum 41) y elegir el final por
validacion cruzada (Scrum 43).
