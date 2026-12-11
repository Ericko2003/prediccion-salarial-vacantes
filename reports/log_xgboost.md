# Evidencia: XGBoost (Scrums 35-36)

## Scrum 35 - Implementar XGBoost
Modelo: `XGBRegressor` (libreria xgboost).
Hiperparametros: `n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, `reg_lambda=1.0`, `random_state=42`.
A diferencia de Random Forest, los arboles se construyen en secuencia y cada uno corrige los
errores del anterior; por eso se usan arboles chicos y tasa de aprendizaje baja con pocos datos.

## Scrum 36 - Entrenar el modelo XGBoost
Entrenado con 1540 registros y 75 columnas. Modelo guardado en `models/xgboost.joblib`.

| Conjunto | MAE (MXN) | R2 |
|---|---|---|
| Entrenamiento (1540) | $44,141 | 0.51 |
| Prueba (386) | $50,317 | 0.26 |

Con 386 registros de prueba, estas metricas son una referencia preliminar.

## Variables con mayor importancia (top 8)
- `area_funcional_Educacion`: 30.8%
- `nivel_jerarquico_Base`: 12.3%
- `area_funcional_Administracion y profesional`: 5.0%
- `ubicacion_estado_Tamaulipas`: 4.4%
- `ubicacion_estado_Sinaloa`: 3.2%
- `ubicacion_estado_Puebla`: 2.9%
- `requiere_titulo_profesional`: 2.8%
- `nivel_jerarquico_Tecnico`: 2.2%
