# Evidencia: Random Forest (Scrums 33-34)

## Scrum 33 - Implementar Random Forest
Modelo: `RandomForestRegressor` de scikit-learn.
Hiperparametros: `n_estimators=200`, `max_depth=5`, `random_state=42` (los mismos de la corrida de referencia de `modelos_predictivos.py`).
Se usan valores conservadores porque solo hay 1540 registros de entrenamiento:
un bosque muy profundo memorizaria los datos en vez de aprender patrones.

## Scrum 34 - Entrenar el modelo Random Forest
Entrenado con 1540 registros y 75 columnas. Modelo guardado en `models/random_forest.joblib`.

| Conjunto | MAE (MXN) | R2 |
|---|---|---|
| Entrenamiento (1540) | $47,384 | 0.48 |
| Prueba (386) | $50,646 | 0.24 |

Lectura: el modelo rinde mejor en entrenamiento que en prueba, senal de cierto sobreajuste, esperable con tan pocos datos.
Con 386 registros de prueba, estas metricas son una referencia preliminar.

## Variables con mayor importancia (top 8)
- `area_funcional_Educacion`: 38.3%
- `nivel_jerarquico_Base`: 19.0%
- `palabras_titulo`: 7.5%
- `ubicacion_estado_Tamaulipas`: 4.3%
- `n_vacantes_empresa`: 3.9%
- `dias_publicada`: 3.4%
- `area_funcional_Administracion y profesional`: 2.9%
- `ingreso_ref_enoe`: 2.7%
