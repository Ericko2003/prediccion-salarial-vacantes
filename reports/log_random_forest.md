# Evidencia: Random Forest (Scrums 31-32)

## Scrum 31 - Implementar Random Forest
Modelo: `RandomForestRegressor` de scikit-learn.
Hiperparametros: `n_estimators=200`, `max_depth=5`, `random_state=42` (los mismos de la corrida de referencia de `modelos_predictivos.py`).
Se usan valores conservadores porque solo hay 90 registros de entrenamiento:
un bosque muy profundo memorizaria los datos en vez de aprender patrones.

## Scrum 32 - Entrenar modelo Random Forest
Entrenado con 90 registros y 13 columnas. Modelo guardado en `models/random_forest.joblib`.

| Conjunto | MAE (MXN) | R2 |
|---|---|---|
| Entrenamiento (90) | $45,337 | 0.55 |
| Prueba (23) | $68,057 | 0.36 |

Lectura: el modelo rinde mejor en entrenamiento que en prueba, senal de cierto sobreajuste, esperable con tan pocos datos.
Con 23 registros de prueba, estas metricas son una referencia preliminar.

## Variables con mayor importancia (top 8)
- `industria_Empleos en educación`: 56.6%
- `tipo_empleo_Tiempo completo`: 17.5%
- `tipo_empleo_Medio tiempo`: 9.1%
- `industria_No especificado`: 3.4%
- `industria_Empleos en ventas`: 2.5%
- `ubicacion_ciudad_Chilpancingo`: 2.1%
- `industria_Empleos en recursos humanos`: 2.1%
- `ubicacion_ciudad_Acapulco`: 2.0%
