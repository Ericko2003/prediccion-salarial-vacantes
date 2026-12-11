# Evidencia: analisis del modelo final (Scrums 44-48)

Modelo final: **XGBoost** con {'learning_rate': 0.03, 'max_depth': 3, 'n_estimators': 100, 'reg_lambda': 5} (ver `log_ajuste_hiperparametros.md`).

## Scrum 44 - Importancia de variables
Por variable (suma de sus categorias):
- Nivel jerarquico: 54.9%
- Tipo de empleo: 12.7%
- Area funcional: 7.5%
- Industria: 6.4%
- Palabras del titulo: 5.5%
- Menciona experiencia: 4.6%
- Ingreso ref. ENOE: 4.0%
- Vacantes de la empresa: 2.1%
- Dias publicada: 1.1%
- Titulo profesional: 0.9%
- Ciudad: 0.3%
- Es temporal: 0.0%
- Menciona comisiones: 0.0%

Top 8 categorias individuales:
- `nivel_jerarquico_Profesional`: 52.7%
- `tipo_empleo_Tiempo completo`: 9.4%
- `palabras_titulo`: 5.5%
- `area_funcional_Administracion y profesional`: 4.8%
- `menciona_experiencia`: 4.6%
- `ingreso_ref_enoe`: 4.0%
- `tipo_empleo_Medio tiempo`: 3.3%
- `industria_Empleos en ventas`: 3.0%

Verificacion con importancia por permutacion (conjunto de prueba, 30 repeticiones):
- `tipo_empleo_Tiempo completo`: 10,670 MXN de aumento en el error al barajarla
- `nivel_jerarquico_Profesional`: 8,614 MXN de aumento en el error al barajarla
- `palabras_titulo`: 6,831 MXN de aumento en el error al barajarla
- `ingreso_ref_enoe`: 5,293 MXN de aumento en el error al barajarla
- `area_funcional_Administracion y profesional`: 2,816 MXN de aumento en el error al barajarla

Grafica: `figures/06_importancia_variables.png`. La variable con mas peso es **Nivel jerarquico**.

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
**Parcial.** Adzuna no entrega `experiencia_requerida_anios` (0% de cobertura), asi que se usan las dos
variables derivadas que la aproximan. Analisis "que pasaria si": a las 113 vacantes con salario se les
asigna cada valor, dejando todo lo demas igual, y se promedia la prediccion del modelo final.

Salario predicho promedio segun el nivel jerarquico:
- Base (n=63 vacantes reales): $175,716 (+0% vs. Base)
- Tecnico (n=8 vacantes reales): $177,766 (+1% vs. Base)
- Supervision (n=7 vacantes reales): $179,992 (+2% vs. Base)
- Gerencial (n=14 vacantes reales): $178,702 (+2% vs. Base)
- Profesional (n=21 vacantes reales): $230,523 (+31% vs. Base)

Segun la mencion de experiencia en el titulo: $186,223 sin mencion vs
$221,143 con mencion (diferencia de $+34,920). Solo
4 vacantes reales con salario piden experiencia, asi que este efecto es poco confiable.

Grafica: `figures/13_prediccion_por_experiencia.png`.

## Scrum 47 - Resultados por ubicacion
Error del modelo por ciudad, con predicciones fuera de muestra (validacion cruzada, 113 registros):
- Acapulco: 78 vacantes, MAE $52,669, salario mediano $149,400
- Chilpancingo: 35 vacantes, MAE $51,575, salario mediano $168,000

Grafica: `figures/08_error_por_ciudad.png`. La muestra de Chilpancingo es chica; la comparacion es preliminar.

## Scrum 48 - Interpretacion de los resultados
1. El modelo se apoya sobre todo en **Nivel jerarquico** (55% de la importancia).
2. **Cuidado con la industria de educacion:** todas esas vacantes son de una sola empresa (SuperProf), con salarios anuales muy por encima del resto. Es posible que el modelo este aprendiendo "es SuperProf" y no "educacion paga mas", y que esos salarios sean tarifas por hora anualizadas por Adzuna. Esto debe verificarse antes de sacar conclusiones.
3. Comprobacion: validacion cruzada con todas las vacantes (n=113): MAE $50,654, R2 0.47; sin SuperProf (n=100): MAE $46,489, R2 0.01. El R2 cae al quitar SuperProf, lo que indica que buena parte del poder predictivo viene de esa sola empresa.
4. Variables: ademas de las 3 de Adzuna (industria, ciudad, tipo de empleo) el modelo usa 9 variables derivadas del titulo, la empresa y las fechas (nivel jerarquico, area funcional, menciones de experiencia/temporalidad/comisiones, titulo profesional, vacantes por empresa, dias publicada y palabras del titulo) y 1 variable externa de la ENOE/INEGI (`ingreso_ref_enoe`, ingreso mediano del grupo de ocupacion en Guerrero; ver `log_enoe.md`).
5. Limitaciones: pocos datos; el nivel jerarquico y el area se infieren por palabras clave del titulo (no son un campo oficial de la vacante); Adzuna sigue sin entregar experiencia en anios ni escolaridad; los salarios pueden ser estimaciones de la plataforma.
