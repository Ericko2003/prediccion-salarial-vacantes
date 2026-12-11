# Tablas y graficas finales (Scrum 52)

## Tabla 1. Resumen del dataset
| Concepto | Valor |
|---|---|
| Fuentes | Adzuna API (vacantes de Acapulco y Chilpancingo, Guerrero) + ENOE 2026-2T, INEGI (variable externa y referencia) |
| Vacantes despues de limpieza | 177 |
| Vacantes con salario publicado (usadas para el modelo) | 113 |
| Variables predictoras | 13 (3 de Adzuna + 9 derivadas + 1 de la ENOE) |
| Columnas despues de one-hot | 34 |
| Entrenamiento / prueba | 90 / 23 (80/20, random_state=42) |
| Variable objetivo | salario_promedio (MXN anuales) |
| Salario mediano | $156,000 |

## Tabla 2. Variables predictoras
| Variable | Origen | Tipo y descripcion |
|---|---|---|
| `industria` | Adzuna | Categorica |
| `ubicacion_ciudad` | Adzuna | Categorica |
| `tipo_empleo` | Adzuna | Categorica |
| `nivel_jerarquico` | Derivada | Categorica - Nivel del puesto segun palabras clave del titulo (Gerencial, Supervision, Profesional, Tecnico, Base). |
| `area_funcional` | Derivada | Categorica - Area de trabajo segun palabras clave del titulo (ventas/credito, educacion, salud, logistica, etc.). |
| `menciona_experiencia` | Derivada | Binaria - 1 si el titulo pide experiencia explicitamente. |
| `es_temporal` | Derivada | Binaria - 1 si el titulo indica empleo temporal / por tiempo definido. |
| `menciona_comisiones` | Derivada | Binaria - 1 si el titulo menciona comisiones, bonos o sueldo base + comisiones. |
| `requiere_titulo_profesional` | Derivada | Binaria - 1 si el puesto implica carrera profesional (ingeniero, abogado, medico, contador, etc.). |
| `n_vacantes_empresa` | Derivada | Numerica - Numero de vacantes publicadas por la misma empresa en el dataset (indicador de tamano/volumen de contratacion). |
| `dias_publicada` | Derivada | Numerica - Dias entre la fecha de publicacion y la fecha de extraccion (antiguedad del anuncio). |
| `palabras_titulo` | Derivada | Numerica - Numero de palabras del titulo del puesto (nivel de detalle del anuncio). |
| `ingreso_ref_enoe` | ENOE (INEGI) | Numerica - Ingreso anual mediano (ENOE 2026-2T, Guerrero) del grupo de ocupacion al que corresponde el puesto. Fuente externa. |

## Tabla 3. Comparacion de modelos
Todos los modelos se midieron con el mismo procedimiento: entrenados con 90 registros y evaluados en
los 23 de prueba, mas validacion cruzada de 5 pliegues sobre los 113 registros. El modelo final
se eligio por validacion cruzada dentro del entrenamiento (Scrum 43), no por estos numeros.

| Modelo | MAE prueba | R2 prueba | MAE validacion cruzada | R2 validacion cruzada |
|---|---|---|---|---|
| Random Forest (inicial) | $67,578 | 0.42 | $51,007 (±$11,115) | 0.41 |
| XGBoost (inicial) | $68,971 | 0.35 | $59,858 (±$7,606) | 0.15 |
| Random Forest (ajustado) | $67,578 | 0.42 | $51,007 (±$11,115) | 0.41 |
| **XGBoost (ajustado) (final)** | $66,811 | 0.45 | $52,396 (±$11,097) | 0.36 |
| Referencia: predecir siempre la mediana | $74,304 | - | - | - |

## Tabla 4. Graficas generadas
| Archivo | Contenido |
|---|---|
| `figures/01_distribucion_salarial.png` | Distribucion del salario (Scrum 26) |
| `figures/02_salario_por_ciudad.png` | Salario por ciudad (Scrum 28) |
| `figures/03_salario_por_industria.png` | Salario mediano por industria (Scrum 29) |
| `figures/04_salario_por_tipo_empleo.png` | Salario por tipo de empleo (Scrum 31) |
| `figures/05_real_vs_predicho.png` | Real vs. predicho, modelos iniciales (Scrum 37) |
| `figures/06_importancia_variables.png` | Importancia de variables, modelo final (Scrum 44) |
| `figures/07_patrones_salariales.png` | SuperProf vs. resto de empresas (Scrum 45) |
| `figures/08_error_por_ciudad.png` | Error del modelo por ciudad (Scrum 47) |
| `figures/09_salario_por_experiencia.png` | Salario por nivel jerarquico y experiencia (Scrum 27) |
| `figures/10_salario_por_area.png` | Salario por area funcional (Scrum 31) |
| `figures/11_requisitos_titulo.png` | Requisitos mencionados en el titulo (Scrum 30) |
| `figures/12_comparacion_modelos.png` | Comparacion MAE / R2 de los modelos (Scrums 38-40) |
| `figures/13_prediccion_por_experiencia.png` | Prediccion segun nivel / experiencia (Scrum 46) |
| `figures/14_resumen_final.png` | Resumen final de 4 paneles (Scrum 52) |
| `figures/15_vacantes_vs_enoe.png` | Vacantes vs. ingreso ENOE en Guerrero (fuente complementaria) |
| `figures/16_vacantes_vs_enoe_ocupacion.png` | Vacantes vs. ENOE por grupo de ocupacion |
| `figures/17_enoe_edad_escolaridad.png` | Ingreso ENOE por edad y escolaridad (Scrums 27 y 46) |

Figura resumen para el reporte / presentacion: `figures/14_resumen_final.png`.
