# Evidencia de seleccion de modelos predictivos (Scrum 30)

## Justificacion de los modelos elegidos

El anteproyecto ya definia Random Forest y XGBoost como los modelos a usar, por ser los estandar para este tipo de problema (regresion sobre variables mixtas numericas/categoricas, con pocos datos y relaciones no necesariamente lineales entre las variables y el salario). Aqui se confirma esa decision y se deja la primera corrida de referencia:

- **Random Forest**: promedia muchos arboles entrenados con muestras distintas (bagging). Es mas estable con pocos datos (nuestro caso: 113 registros con salario) porque cada arbol ve una muestra distinta y el promedio reduce el sobreajuste de un arbol individual.
- **XGBoost**: construye los arboles de forma secuencial, cada uno corrigiendo los errores del anterior (boosting), con regularizacion para controlar el sobreajuste. Suele dar mejor desempeno que Random Forest cuando hay mas datos, pero con un dataset tan chico como el actual (90 registros de entrenamiento) el riesgo de sobreajuste es mayor; por eso se usan hiperparametros conservadores en esta primera corrida (pocos arboles, profundidad baja).

## Datos de entrada

- Entrenamiento: 90 registros, 13 columnas.
- Prueba: 23 registros.
- Variable objetivo: `salario_promedio` (MXN/anio).

## Random Forest - corrida de referencia

Hiperparametros: `n_estimators=200`, `max_depth=5`, `random_state=42`.

- MAE en prueba: $68,057 MXN (en promedio, el modelo se equivoca por esta cantidad al predecir el salario).
- R2 en prueba: 0.36 (36% de la variacion del salario explicada por el modelo).

Con solo 23 registros de prueba, este numero es una primera referencia, no un resultado definitivo: puede cambiar bastante con mas datos.

## XGBoost - corrida de referencia

Hiperparametros: `n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, `reg_lambda=1.0`, `random_state=42`.

- MAE en prueba: $74,130 MXN.
- R2 en prueba: 0.25.

Comparado con Random Forest: Random Forest dio mejor MAE en esta corrida. Con un set de prueba de solo 23 registros, esta diferencia no es concluyente todavia; se debe confirmar con validacion cruzada y mas datos antes de elegir un ganador definitivo (siguiente sprint de modelado).
