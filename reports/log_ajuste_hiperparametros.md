# Evidencia: ajuste de hiperparametros y seleccion del modelo final (Scrums 40-42)

## Scrum 40 - Ajustar hiperparametros
GridSearchCV con validacion cruzada de 5 pliegues sobre 90 registros de entrenamiento;
metrica de seleccion: MAE (menor es mejor).

| Modelo | Combinaciones probadas | Mejores hiperparametros | MAE validacion cruzada | MAE prueba | R2 prueba |
|---|---|---|---|---|---|
| Random Forest | 36 | {'max_depth': 3, 'min_samples_leaf': 4, 'n_estimators': 200} | $55,429 (±$7,792) | $60,336 | 0.42 |
| XGBoost | 54 | {'learning_rate': 0.03, 'max_depth': 2, 'n_estimators': 100, 'reg_lambda': 5} | $54,314 (±$7,978) | $63,638 | 0.36 |

## Scrum 41 - Reentrenar los modelos
Cada modelo se reentreno con todo el conjunto de entrenamiento usando su mejor combinacion
(refit=True) y se evaluo una sola vez en el conjunto de prueba (23 registros).

## Scrum 42 - Seleccionar el modelo final
**Modelo final: XGBoost** (menor MAE de validacion cruzada: $54,314). Guardado en `models/modelo_final.joblib`.
Criterio: se elige por validacion cruzada, no por el resultado de prueba, para no ajustar la eleccion a esos 23 registros.

Diferencia en MAE de validacion cruzada entre los dos modelos: $1,115. Si es menor que la desviacion estandar (±$7,978), la diferencia no es concluyente.

Limitacion: con 90 registros de entrenamiento, las diferencias entre combinaciones de hiperparametros
suelen estar dentro del ruido; el resultado es una referencia hasta contar con mas datos.
