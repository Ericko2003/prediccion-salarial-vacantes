# Evidencia: ajuste de hiperparametros y seleccion del modelo final (Scrums 41-43)

## Scrum 41 - Ajustar hiperparametros
GridSearchCV con validacion cruzada de 5 pliegues sobre 90 registros de entrenamiento;
metrica de seleccion: MAE (menor es mejor).

| Modelo | Combinaciones probadas | Mejores hiperparametros | MAE validacion cruzada | MAE prueba | R2 prueba |
|---|---|---|---|---|---|
| Random Forest | 36 | {'max_depth': 5, 'min_samples_leaf': 1, 'n_estimators': 200} | $47,824 (±$4,196) | $67,578 | 0.42 |
| XGBoost | 54 | {'learning_rate': 0.03, 'max_depth': 3, 'n_estimators': 100, 'reg_lambda': 5} | $45,435 (±$6,222) | $66,811 | 0.45 |

## Scrum 42 - Reentrenar los modelos
Cada modelo se reentreno con todo el conjunto de entrenamiento usando su mejor combinacion
(refit=True) y se evaluo una sola vez en el conjunto de prueba (23 registros).

## Scrum 43 - Seleccionar el modelo final
**Modelo final: XGBoost** (menor MAE de validacion cruzada: $45,435). Guardado en `models/modelo_final.joblib`.
Criterio: se elige por validacion cruzada, no por el resultado de prueba, para no ajustar la eleccion a esos 23 registros.

Diferencia en MAE de validacion cruzada entre los dos modelos: $2,389. Si es menor que la desviacion estandar (±$6,222), la diferencia no es concluyente.

Limitacion: con 90 registros de entrenamiento, las diferencias entre combinaciones de hiperparametros
suelen estar dentro del ruido; el resultado es una referencia hasta contar con mas datos.
