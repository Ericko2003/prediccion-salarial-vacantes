# Evidencia: generacion de predicciones (Scrum 35)

## Predicciones sobre el conjunto de prueba
Se predijo el salario de las 23 vacantes de prueba (que los modelos no vieron al entrenar).
Detalle por vacante en `reports/predicciones_test.csv`; grafica en `reports/figures/05_real_vs_predicho.png`.

- Error absoluto medio Random Forest: $68,057 MXN
- Error absoluto medio XGBoost: $74,130 MXN

## Ejemplos de prediccion para vacantes nuevas (salario anual estimado, MXN)
| Industria | Ciudad | Tipo de empleo | Random Forest | XGBoost |
|---|---|---|---|---|
| Empleos en ventas | Acapulco | Tiempo completo | $147,089 | $144,857 |
| Empleos en educación | Chilpancingo | Medio tiempo | $362,689 | $410,282 |
| Empleos en contabilidad y finanzas | Acapulco | Tiempo completo | $145,730 | $129,976 |

Nota: el modelo solo conoce industria, ciudad y tipo de empleo (lo unico que entrega Adzuna),
asi que dos vacantes con esas tres caracteristicas iguales reciben la misma prediccion.
Son estimaciones preliminares, no valores definitivos.
