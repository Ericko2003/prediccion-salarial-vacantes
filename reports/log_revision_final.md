# Revision final (Scrum 56)

Fecha de ejecucion: 2026-12-08. Tiempo total: 177 s.
Comando: `python ejecutar_todo.py` (desde la raiz del proyecto).

## 1. Ejecucion del pipeline completo
| Paso | Script | Resultado | Tiempo |
|---|---|---|---|
| Limpieza (Scrums 14-19) | `src/etl/limpieza_dataset.py` | OK | 1.7 s |
| Fuente complementaria ENOE (INEGI) | `src/etl/enoe_referencia.py` | OK | 11.3 s |
| Preparacion y variables (Scrums 20-25) | `src/features/preparar_dataset.py` | OK | 6.9 s |
| Analisis exploratorio (Scrums 26-31) | `src/features/eda_salarios.py` | OK | 4.3 s |
| Seleccion de modelos (Scrum 32) | `src/models/modelos_predictivos.py` | OK | 4.4 s |
| Random Forest (Scrums 33-34) | `src/models/random_forest.py` | OK | 3.7 s |
| XGBoost (Scrums 35-36) | `src/models/xgboost_modelo.py` | OK | 3.3 s |
| Predicciones (Scrum 37) | `src/models/generar_predicciones.py` | OK | 4.9 s |
| Evaluacion MAE / R2 (Scrums 38-40) | `src/models/evaluacion_modelos.py` | OK | 6.7 s |
| Ajuste y modelo final (Scrums 41-43) | `src/models/ajuste_hiperparametros.py` | OK | 101.1 s |
| Interpretacion (Scrums 44-48) | `src/models/analisis_modelo_final.py` | OK | 14.5 s |
| Tablas y graficas finales (Scrum 52) | `src/models/tablas_graficas_finales.py` | OK | 10.5 s |

## 2. Verificaciones de coherencia
- [OK] Dataset limpio sin duplicados por id_vacante
- [OK] Entrenamiento + prueba = vacantes con salario (90 + 23 = 113)
- [OK] Mismas columnas en entrenamiento y prueba
- [OK] `models/random_forest.joblib` carga y predice 23 valores positivos
- [OK] `models/xgboost.joblib` carga y predice 23 valores positivos
- [OK] `models/modelo_final.joblib` carga y predice 23 valores positivos
- [OK] Grafica 01 existe (01_distribucion_salarial.png)
- [OK] Grafica 02 existe (02_salario_por_ciudad.png)
- [OK] Grafica 03 existe (03_salario_por_industria.png)
- [OK] Grafica 04 existe (04_salario_por_tipo_empleo.png)
- [OK] Grafica 05 existe (05_real_vs_predicho.png)
- [OK] Grafica 06 existe (06_importancia_variables.png)
- [OK] Grafica 07 existe (07_patrones_salariales.png)
- [OK] Grafica 08 existe (08_error_por_ciudad.png)
- [OK] Grafica 09 existe (09_salario_por_experiencia.png)
- [OK] Grafica 10 existe (10_salario_por_area.png)
- [OK] Grafica 11 existe (11_requisitos_titulo.png)
- [OK] Grafica 12 existe (12_comparacion_modelos.png)
- [OK] Grafica 13 existe (13_prediccion_por_experiencia.png)
- [OK] Grafica 14 existe (14_resumen_final.png)
- [OK] Grafica 15 existe (15_vacantes_vs_enoe.png)
- [OK] Grafica 16 existe (16_vacantes_vs_enoe_ocupacion.png)
- [OK] Grafica 17 existe (17_enoe_edad_escolaridad.png)

## 3. Evidencia por actividad del anteproyecto
Las actividades 1-10 (planeacion y entorno) y 49-57 (documentacion y cierre) se cubren en el reporte.

| Actividades | Archivos de evidencia | Estado |
|---|---|---|
| 11-13 Recoleccion y consolidacion | `data/raw/adzuna/vacantes_guerrero_adzuna.csv` | OK |
| 3, 9, 12 Fuente complementaria ENOE | `reports/log_enoe.md`, `data/processed/enoe_referencia.csv`, `data/processed/enoe_ocupacion_guerrero.csv` | OK |
| 14-19 Limpieza de datos | `reports/log_limpieza.md`, `data/processed/dataset_limpio_adzuna.csv` | OK |
| 20-25 Transformacion de datos | `reports/log_preparacion.md`, `data/processed/train.csv`, `data/processed/test.csv`, `models/preprocesador.joblib` | OK |
| 26-31 Analisis exploratorio | `reports/log_eda.md` | OK |
| 32 Seleccionar los modelos | `reports/log_modelos.md` | OK |
| 33-34 Random Forest | `reports/log_random_forest.md`, `models/random_forest.joblib` | OK |
| 35-36 XGBoost | `reports/log_xgboost.md`, `models/xgboost.joblib` | OK |
| 37 Generar predicciones | `reports/log_predicciones.md`, `reports/predicciones_test.csv` | OK |
| 38-40 MAE, R2 y comparacion | `reports/log_evaluacion_modelos.md`, `reports/metricas_modelos.csv` | OK |
| 41-43 Ajuste y modelo final | `reports/log_ajuste_hiperparametros.md`, `models/modelo_final.joblib`, `models/modelo_final_info.json` | OK |
| 44-48 Interpretacion | `reports/log_analisis_modelo_final.md` | OK |
| 52 Tablas y graficas finales | `reports/tablas_finales.md`, `reports/tabla_resultados_finales.csv` | OK |
| 56 Revision final | `reports/log_revision_final.md` | OK |

Actividades parciales por limitacion de la fuente (Adzuna no entrega experiencia ni habilidades):
27 y 46 (experiencia, aproximada con nivel jerarquico y mencion de experiencia en el titulo) y
30 (habilidades, aproximadas con requisitos mencionados en el titulo).

## Resultado global: TODO CORRECTO
