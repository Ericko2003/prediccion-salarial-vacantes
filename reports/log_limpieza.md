# Evidencia de consolidacion y limpieza del dataset (Scrums 12-19)

Fecha de ejecucion: 2026-12-08

## Scrum 12 - Consolidar los datos obtenidos

Se unieron 2 extracciones de Adzuna en una sola tabla con las mismas 20 columnas (`campos_requeridos`) mas la columna `lote`, que indica de que extraccion viene cada vacante:
- Nacional (2026-12-08): 1950 registros
- Guerrero (mar-sep 2026): 187 registros

Total consolidado: 2137 registros. La extraccion nacional agrega tres columnas que la original no tenia (`salario_es_estimado`, `descripcion`, `tipo_contrato`); en las vacantes de la extraccion original quedan vacias.

## Scrum 13 - Revisar la cantidad de registros

- Estados representados: 32; ciudades: 200; empresas: 819.
- Vacantes por estado: minimo 50 (Campeche), maximo 387 (Guerrero), mediana 50.
- Guerrero (estado foco del estudio): 387 registros.
- Con salario: 2074 (97%).

## Scrum 14 - Detectar registros duplicados

- Duplicados por `id_vacante` (la misma vacante en las dos extracciones): 2.
- Duplicados por contenido (mismo titulo + empresa + ciudad con distinto id): 63 registros en 28 grupos. Son republicaciones del mismo anuncio en fechas distintas (por ejemplo, las tutorias de SuperProf en la extraccion de Guerrero).

## Scrum 15 - Eliminar registros duplicados

- Criterio: de cada vacante repetida se conserva la extraccion y la publicacion mas recientes (reflejan el salario y estado mas actuales del anuncio).
- Registros eliminados: 36. Quedan 2101.

## Criterio de seleccion - Vigencia del anuncio

Se conservan solo las vacantes publicadas como maximo 365 dias antes de su extraccion, para que los salarios correspondan al mismo periodo (2026) que la ENOE usada como referencia. Se excluyeron 76 vacantes mas antiguas. Quedan 2025.

## Scrum 16 - Identificar valores faltantes

**Valores nulos (NaN):**
- `experiencia_requerida_anios`: 2025 de 2025 (100%)
- `salario_min`: 63 de 2025 (3%)
- `salario_max`: 63 de 2025 (3%)
- `salario_promedio`: 63 de 2025 (3%)

**'No especificado' (la API no entrega el campo):**
- `modalidad`: 2025 de 2025 (100%)
- `tipo_empleo`: 963 de 2025 (48%)
- `nivel_puesto`: 2025 de 2025 (100%)
- `nivel_educativo_requerido`: 2025 de 2025 (100%)

**Otros:** `industria` = 'Unknown' en 1124 registros (56%).

## Scrum 17 - Tratar los valores faltantes

Decisiones (ninguna inventa datos):

1. `industria` = 'Unknown' -> 'No especificado' (unifica idioma y criterio).
2. `experiencia_requerida_anios`, `modalidad`, `nivel_puesto`, `nivel_educativo_requerido`: Adzuna no los entrega; no se imputan. Se aproximan con variables derivadas del titulo (Scrum 20) y con la ENOE.
3. `tipo_empleo` = 'No especificado': categoria real (Adzuna no siempre manda `contract_time`), se conserva.
4. Salario nulo: no se imputa la variable objetivo; esas vacantes se excluyen del entrenamiento mediante `tiene_salario_publicado=False`.

## Scrum 18 - Corregir inconsistencias

1. **Salarios inverosimiles:** 36 vacantes declaraban un salario anual menor a $57,492 (la mitad del salario minimo anual 2026, $114,984). Suelen ser pagos por hora, por dia o por semana capturados como anuales, o vacantes remotas pagadas en otra moneda. No se corrigen adivinando: se anula el salario (`tiene_salario_publicado=False`). Ejemplos:
   - 'Commodity Manager - TTC' (Coahuila): $4
   - 'CHOFER EJECUTIVO con experiencia comprobable' (Quintana Roo): $246
   - 'Coordinador Médico y Salud Ocupacional' (Tlaxcala): $330
   - 'Demostrador degustador para laborar Chedraui Diamante.' (Guerrero): $525
   - 'Almacenista montacarguista' (Tamaulipas): $5,200
   - 'promotor de ventas cambaceo - Aguascalientes Aguascalientes' (Aguascalientes): $6,120
2. **Rango salarial:** `salario_min` = `salario_max` en el 75% de las vacantes con salario (Guerrero (mar-sep 2026): 100%, Nacional (2026-12-08): 74%). En el resto se usa el punto medio del rango (`salario_promedio`).
3. **Salario estimado vs. publicado:** la extraccion nacional trae el indicador `salary_is_predicted` de Adzuna: 1821 salarios publicados por el empleador y 0 estimados por Adzuna. En la extraccion de Guerrero ese dato no se guardo (105 salarios sin indicador).
4. **Fechas:** publicaciones entre 2025-12-13 y 2026-12-08; ninguna posterior a su fecha de extraccion: OK.
5. **Texto:** se quitaron espacios dobles y al inicio/fin en titulo, empresa, estado y ciudad.

## Scrum 19 - Validar el dataset limpio

- [OK] Sin duplicados por id_vacante
- [OK] Sin duplicados por contenido (titulo+empresa+ciudad)
- [OK] Salarios >= $57,492
- [OK] tiene_salario_publicado coincide con salario_promedio no nulo
- [OK] Moneda unica (MXN)
- [OK] Sin categorias 'Unknown'
- [OK] Las 20 columnas requeridas presentes
- [OK] Estado conocido en todas las vacantes

**Resultado global: VALIDO**

Resumen: 2137 registros consolidados -> 2025 despues de limpiar; 1926 con salario utilizable para entrenamiento, de los cuales 289 son de Guerrero. Estados con salario: 32.
