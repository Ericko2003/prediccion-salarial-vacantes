# Evidencia de seleccion de modelos predictivos (Scrum 32)

## Scrum 32 - Seleccionar los modelos predictivos

El anteproyecto ya definia Random Forest y XGBoost como los modelos a usar, por ser los estandar para este tipo de problema (regresion sobre variables mixtas numericas/categoricas, con pocos datos y relaciones no necesariamente lineales entre las variables y el salario). Aqui se confirma esa decision y se deja la primera corrida de referencia:

- **Random Forest**: promedia muchos arboles entrenados con muestras distintas (bagging). Es estable con datos tabulares de tamano moderado (nuestro caso: unas 1,900 vacantes con salario) porque cada arbol ve una muestra distinta y el promedio reduce el sobreajuste de un arbol individual.
- **XGBoost**: construye los arboles de forma secuencial, cada uno corrigiendo los errores del anterior (boosting), con regularizacion para controlar el sobreajuste. Suele dar mejor desempeno que Random Forest cuando hay mas datos, pero con un dataset de este tamano el riesgo de sobreajuste es mayor; por eso se usan hiperparametros conservadores en esta primera corrida (pocos arboles, profundidad baja).

## Datos de entrada

- Entrenamiento: 1540 registros, 75 columnas.
- Prueba: 386 registros.
- Variable objetivo: `salario_promedio` (MXN/anio).

## Random Forest - corrida de referencia

Hiperparametros: `n_estimators=200`, `max_depth=5`, `random_state=42`.

- MAE en prueba: $50,646 MXN (en promedio, el modelo se equivoca por esta cantidad al predecir el salario).
- R2 en prueba: 0.24 (24% de la variacion del salario explicada por el modelo).

Con solo 386 registros de prueba, este numero es una primera referencia, no un resultado definitivo: puede cambiar bastante con mas datos.

## XGBoost - corrida de referencia

Hiperparametros: `n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, `reg_lambda=1.0`, `random_state=42`.

- MAE en prueba: $50,317 MXN.
- R2 en prueba: 0.26.

Comparado con Random Forest: XGBoost dio mejor MAE en esta corrida. Con un set de prueba de solo 386 registros, esta diferencia no es concluyente todavia; se debe confirmar con validacion cruzada y mas datos antes de elegir un ganador definitivo (siguiente sprint de modelado).
