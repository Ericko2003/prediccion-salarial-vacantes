# Evidencia: XGBoost (Scrums 33-34)

## Scrum 33 - Implementar XGBoost
Modelo: `XGBRegressor` (libreria xgboost).
Hiperparametros: `n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, `reg_lambda=1.0`, `random_state=42`.
A diferencia de Random Forest, los arboles se construyen en secuencia y cada uno corrige los
errores del anterior; por eso se usan arboles chicos y tasa de aprendizaje baja con pocos datos.

## Scrum 34 - Entrenar modelo XGBoost
Entrenado con 90 registros y 13 columnas. Modelo guardado en `models/xgboost.joblib`.

| Conjunto | MAE (MXN) | R2 |
|---|---|---|
| Entrenamiento (90) | $43,309 | 0.56 |
| Prueba (23) | $74,130 | 0.25 |

Con 23 registros de prueba, estas metricas son una referencia preliminar.

## Variables con mayor importancia (top 8)
- `industria_Empleos en educación`: 65.0%
- `tipo_empleo_Tiempo completo`: 9.8%
- `tipo_empleo_Medio tiempo`: 6.9%
- `industria_Empleos en ventas`: 5.7%
- `tipo_empleo_No especificado`: 4.2%
- `industria_Empleos en recursos humanos`: 3.2%
- `industria_No especificado`: 1.5%
- `industria_Empleos en fabricación y manufactura`: 1.2%
