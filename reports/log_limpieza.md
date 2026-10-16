# Evidencia de limpieza del dataset (Scrums 14-19)

Fecha de ejecucion: 2026-10-16

## 0. Carga del dataset

Se cargaron 187 registros desde `vacantes_guerrero_adzuna.csv` (fuente: Adzuna API, Acapulco + Chilpancingo, Guerrero).

## Scrum 14 - Detectar registros duplicados

- Duplicados exactos por `id_vacante`: 0 (ya se habian eliminado en la recoleccion).
- Duplicados por contenido (mismo `titulo_puesto` + `empresa` + `ubicacion_ciudad`, pero distinto `id_vacante`): 16 registros, agrupados en 6 vacantes.
- Causa: son las mismas tutorias de SuperProf publicadas varias veces en fechas distintas (republicacion/renovacion del anuncio), no vacantes distintas.

## Scrum 15 - Eliminar registros duplicados

- Criterio aplicado: por cada grupo duplicado (mismo titulo+empresa+ciudad) se conserva unicamente la publicacion con `fecha_publicacion` mas reciente; se descartan las republicaciones anteriores del mismo anuncio.
- Registros eliminados: 10.
- Total despues de deduplicar: 177 (antes: 187).

## Scrum 16 - Identificar valores faltantes

**Valores nulos (NaN):**
- `experiencia_requerida_anios`: 177 de 177 (100%)
- `salario_min`: 63 de 177 (36%)
- `salario_max`: 63 de 177 (36%)
- `salario_promedio`: 63 de 177 (36%)

**Valores marcados como 'No especificado' (el campo no vino en la respuesta de Adzuna):**
- `modalidad`: 177 de 177 (100%)
- `tipo_empleo`: 53 de 177 (30%)
- `nivel_puesto`: 177 de 177 (100%)
- `nivel_educativo_requerido`: 177 de 177 (100%)

**Otros:** `industria` tiene 80 registros con el valor `Unknown` (categoria sin clasificar que entrega la propia API de Adzuna, en ingles).

## Scrum 17 - Tratar los valores faltantes

Decisiones aplicadas (ninguna basada en inventar datos):

1. `industria` = 'Unknown' -> se renombra a 'No especificado' para unificar el idioma y el criterio de 'falta este dato' en todo el dataset.
2. `experiencia_requerida_anios` (100% vacio): Adzuna no entrega este campo. No se imputa con un valor inventado; se deja como NaN y se documenta como limitacion de la fuente, pendiente de complementar con otra fuente (ENOE/INEGI) o de derivar por texto del titulo en un sprint posterior.
3. `modalidad`, `nivel_puesto`, `nivel_educativo_requerido` (100% 'No especificado'): mismo caso, campos que Adzuna no expone en su API; se mantienen marcados, no se inventan.
4. `tipo_empleo` ('No especificado' en una parte de los casos): es una categoria real del dato (Adzuna no siempre manda `contract_time`), se conserva.
5. `salario_min`, `salario_max`, `salario_promedio` (NaN cuando no hay salario publicado): no se imputan, para no sesgar la variable objetivo; se excluyen del entrenamiento mediante `tiene_salario_publicado=False` y se conservan solo para el analisis de cobertura.

Columnas que quedan con NaN/'No especificado' de forma intencional (limitacion de la fuente, no error de limpieza): experiencia_requerida_anios, modalidad, nivel_puesto, nivel_educativo_requerido, salario_min, salario_max, salario_promedio.

## Scrum 18 - Corregir inconsistencias

1. **`salario_min` == `salario_max` en el 100% de los registros con salario**: no es un error de limpieza, es como Adzuna reporta sus estimaciones (un solo valor estimado, no un rango real). Se documenta para que no se interprete como un rango salarial genuino al reportar resultados.

2. **Outlier de salario**: el registro `id_vacante` = 5875775890 reportaba `salario_promedio` = [525.0] para un puesto de Tiempo completo, cuando el siguiente valor mas bajo del dataset es 24000 (mas de 45 veces mayor). No se puede saber si es un pago diario/por hora mal registrado por la fuente. Decision: no se corrige 'adivinando' el valor correcto; se anula el salario (`salario_min/max/promedio = NaN`, `tiene_salario_publicado=False`) para que no contamine ni el entrenamiento ni el analisis de cobertura. Queda documentado aqui, en este log, para trazabilidad.

3. **Categoria `industria`='Unknown'**: ya resuelta en el paso anterior (Scrum 17), se incluye aqui porque tambien es, en el fondo, una inconsistencia de idioma/formato respecto al resto del catalogo.

4. **Fechas (`fecha_publicacion`, `fecha_extraccion`)**: se revisaron, las 177 fechas son validas y estan dentro de un rango logico (marzo-septiembre 2026); no se encontraron fechas futuras ni invertidas.

5. **Texto (`titulo_puesto`, `empresa`)**: no se encontraron espacios dobles ni espacios al inicio/fin. Las mayusculas/minusculas distintas entre empresas (ej. 'KONE' vs 'Modatelas') se dejan tal cual: es el nombre real de cada empresa, no un error de captura.

## Scrum 19 - Validar el dataset limpio

- [OK] Sin duplicados por id_vacante
- [OK] Sin duplicados por contenido (titulo+empresa+ciudad)
- [OK] Sin salarios negativos o cero
- [OK] tiene_salario_publicado coincide con salario_promedio no nulo
- [OK] moneda unica (MXN)
- [OK] Sin columna 'Unknown' restante
- [OK] Todas las columnas de campos_requeridos.md presentes

**Resultado global: VALIDO**

Resumen: se partio de 187 registros, se eliminaron 10 duplicados por contenido, y se dejo el dataset final en 177 registros (113 con salario publicado utilizable para entrenamiento, 64 solo para analisis descriptivo de cobertura).
