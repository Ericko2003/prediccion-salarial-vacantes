# Evidencia: generacion de predicciones (Scrum 37)

## Predicciones sobre el conjunto de prueba
Se predijo el salario de las 386 vacantes de prueba (que los modelos no vieron al entrenar).
Detalle por vacante en `reports/predicciones_test.csv`; grafica en `reports/figures/05_real_vs_predicho.png`.

- Error absoluto medio Random Forest: $50,646 MXN
- Error absoluto medio XGBoost: $50,317 MXN

## Ejemplos de prediccion para vacantes nuevas (salario anual estimado, MXN)
| Titulo | Empresa | Industria | Ciudad | Tipo de empleo | Random Forest | XGBoost |
|---|---|---|---|---|---|---|
| Asesor de ventas | Empresa nueva | Empleos en ventas | Guerrero | Tiempo completo | $146,997 | $150,881 |
| Asesor de ventas | Empresa nueva | Empleos en ventas | Nuevo León | Tiempo completo | $166,331 | $164,535 |
| Gerente de tienda | Tiendas NETO | Empleos en ventas | Guerrero | Tiempo completo | $209,489 | $170,588 |
| Ingeniero civil con experiencia | Empresa nueva | No especificado | Guerrero | Tiempo completo | $222,113 | $235,899 |
| Ingeniero civil con experiencia | Empresa nueva | No especificado | Ciudad de México | Tiempo completo | $227,941 | $284,842 |
| Auxiliar de almacen temporal | Empresa nueva | No especificado | Guerrero | Tiempo completo | $147,311 | $145,415 |
| Profesor/a de matematicas | SuperProf | Empleos en educación | Guerrero | Medio tiempo | $281,368 | $312,181 |

Nota: el modelo usa 13 variables: las 3 de Adzuna
(industria, estado, tipo de empleo), las derivadas del titulo, la empresa y las fechas, y el ingreso de
referencia de la ENOE para el grupo de ocupacion del puesto
(ver `log_preparacion.md`). Por eso dos vacantes de la misma industria y estado ya pueden recibir
predicciones distintas segun el puesto.
Son estimaciones iniciales, no los valores definitivos.
