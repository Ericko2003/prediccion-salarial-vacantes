# Evidencia: analisis del modelo final (Scrums 44-48)

Modelo final: **XGBoost** con {'learning_rate': 0.03, 'max_depth': 2, 'n_estimators': 100, 'reg_lambda': 5} (ver `log_ajuste_hiperparametros.md`).

## Scrum 44 - Importancia de variables
Por variable (suma de sus categorias):
- Industria: 75.2%
- Tipo de empleo: 24.8%
- Ciudad: 0.0%

Top 8 categorias individuales:
- `industria_Empleos en educación`: 61.8%
- `tipo_empleo_Tiempo completo`: 18.3%
- `tipo_empleo_Medio tiempo`: 6.6%
- `industria_Empleos en recursos humanos`: 6.0%
- `industria_Empleos en ventas`: 4.9%
- `industria_Empleos en fabricación y manufactura`: 2.5%
- `industria_Empleos en contabilidad y finanzas`: 0.0%
- `industria_Empleos en sanidad y salud`: 0.0%

Verificacion con importancia por permutacion (conjunto de prueba, 30 repeticiones):
- `industria_Empleos en educación`: 20,616 MXN de aumento en el error al barajarla
- `tipo_empleo_Tiempo completo`: 3,508 MXN de aumento en el error al barajarla
- `industria_Empleos en ventas`: 782 MXN de aumento en el error al barajarla
- `industria_Empleos en contabilidad y finanzas`: 0 MXN de aumento en el error al barajarla
- `industria_Empleos en fabricación y manufactura`: 0 MXN de aumento en el error al barajarla

Grafica: `figures/06_importancia_variables.png`. La variable con mas peso es **Industria**.

## Scrum 45 - Patrones salariales
Salario mediano por industria (solo vacantes con salario):
- Empleos en ventas: 44 vacantes, mediana $145,200
- No especificado: 41 vacantes, mediana $138,000
- Empleos en educación: 13 vacantes, mediana $374,400
- Empleos en recursos humanos: 5 vacantes, mediana $168,000
- Empleos en sanidad y salud: 5 vacantes, mediana $156,000
- Empleos en contabilidad y finanzas: 3 vacantes, mediana $180,000 (muestra muy chica)
- Empleos en fabricación y manufactura: 1 vacantes, mediana $137,400 (muestra muy chica)
- Otros empleos: 1 vacantes, mediana $216,000 (muestra muy chica)

- Vacantes de SuperProf con salario: 13 de 113; mediana $374,400 frente a $146,400 del resto.
- TODAS las vacantes de la industria educacion con salario son de SuperProf (una sola empresa).
Grafica: `figures/07_patrones_salariales.png`.

## Scrum 46 - Comparar resultados por experiencia
**Bloqueado.** Adzuna no entrega `experiencia_requerida_anios` (0% de cobertura). Pendiente hasta contar con otra fuente.

## Scrum 47 - Resultados por ubicacion
Error del modelo por ciudad, con predicciones fuera de muestra (validacion cruzada, 113 registros):
- Acapulco: 78 vacantes, MAE $57,115, salario mediano $149,400
- Chilpancingo: 35 vacantes, MAE $58,548, salario mediano $168,000

Grafica: `figures/08_error_por_ciudad.png`. La muestra de Chilpancingo es chica; la comparacion es preliminar.

## Scrum 48 - Interpretacion de los resultados
1. El modelo se apoya sobre todo en **Industria** (75% de la importancia).
2. **Cuidado con la industria de educacion:** todas esas vacantes son de una sola empresa (SuperProf), con salarios anuales muy por encima del resto. Es posible que el modelo este aprendiendo "es SuperProf" y no "educacion paga mas", y que esos salarios sean tarifas por hora anualizadas por Adzuna. Esto debe verificarse antes de sacar conclusiones.
3. Comprobacion: validacion cruzada con todas las vacantes (n=113): MAE $56,180, R2 0.39; sin SuperProf (n=100): MAE $53,903, R2 -0.13. El R2 cae al quitar SuperProf, lo que indica que buena parte del poder predictivo viene de esa sola empresa.
4. Limitaciones: pocos datos, solo tres variables (Adzuna no entrega experiencia, nivel de puesto ni escolaridad) y salarios que pueden ser estimaciones de la plataforma.
