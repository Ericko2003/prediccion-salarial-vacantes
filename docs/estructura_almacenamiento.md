# Estructura de Almacenamiento de Datos

Proyecto: Predicción y Análisis de la Variación Salarial en Vacantes Laborales Mediante ML
Actividad: Scrum 8 — Definir la estructura de almacenamiento

## 1. Organización por etapa

Los datos se almacenan en tres niveles, siguiendo el flujo del pipeline (`data/raw` →
`data/interim` → `data/processed`), para poder rastrear en qué momento del proceso
se encuentra cada archivo y volver a un paso anterior sin perder el dato original.

| Carpeta | Contenido | Se edita manualmente | Formato |
|---|---|---|---|
| `data/raw/` | Datos tal como se extraen de cada fuente, sin ninguna transformación | No, nunca | CSV o JSON (según cómo entregue la fuente) |
| `data/interim/` | Datos en proceso de limpieza (deduplicados, tipos corregidos, aún sin normalizar del todo) | No | CSV |
| `data/processed/` | Dataset final, listo para el modelado (una sola tabla consolidada) | No | CSV (o Parquet si el volumen crece mucho) |

## 2. Subcarpetas por fuente dentro de `data/raw/`

Para no mezclar datos de distintas plataformas antes de unificarlos, cada fuente
tiene su propia subcarpeta:

```
data/raw/
├── stps/
├── occ/
├── indeed/
├── computrabajo/
├── bumeran/
├── jooble/
├── glassdoor/
├── linkedin/
├── talent/
├── jobrapido/
└── complementarias/        # INEGI, O*NET, ESCO (para enriquecimiento)
```

## 3. Convención de nombres de archivo

```
<fuente>_<AAAA-MM-DD>.csv
```
Ejemplo: `occ_2026-09-15.csv`, `indeed_2026-09-15.csv`

La fecha es la fecha de extracción, no se sobrescribe el archivo del día anterior.
Esto permite llevar un historial de cuándo se recolectó cada lote y detectar si una
fuente dejó de responder en alguna fecha.

## 4. Diccionario de datos (esquema esperado en `data/processed/`)

| Columna | Tipo | Descripción |
|---|---|---|
| `id_vacante` | texto | Identificador único de la vacante (hash de fuente + título + fecha) |
| `fuente` | texto | Plataforma de origen (occ, indeed, etc.) |
| `fecha_publicacion` | fecha | Fecha en que se publicó la vacante |
| `fecha_extraccion` | fecha | Fecha en que se recolectó el dato |
| `titulo_puesto` | texto | Título de la vacante tal como se publicó |
| `empresa` | texto | Nombre de la empresa (si se publica) |
| `industria` | categórica | Sector económico |
| `ubicacion_estado` | categórica | Estado de la República |
| `ubicacion_ciudad` | texto | Ciudad o municipio |
| `modalidad` | categórica | Presencial / Remoto / Híbrido |
| `tipo_empleo` | categórica | Tiempo completo / Medio tiempo / Por proyecto |
| `nivel_puesto` | categórica | Junior / Intermedio / Senior / Directivo |
| `nivel_educativo_requerido` | categórica | Nivel mínimo de estudios solicitado |
| `experiencia_requerida_anios` | numérica | Años de experiencia solicitados |
| `salario_min` | numérica | Límite inferior del rango salarial publicado |
| `salario_max` | numérica | Límite superior del rango salarial publicado |
| `salario_promedio` | numérica | Promedio de min y max (variable objetivo) |
| `moneda` | categórica | MXN, USD, etc. |
| `periodicidad_salario` | categórica | Mensual / Anual |
| `tiene_salario_publicado` | booleana | True/False — usado para filtrar el set de entrenamiento |

## 5. Versionado

- Los archivos en `data/raw/` nunca se modifican ni se sobrescriben una vez guardados.
- `data/processed/` sí se regenera cada vez que corre el pipeline completo, pero el
  archivo final se nombra con fecha: `dataset_final_<AAAA-MM-DD>.csv`, conservando
  versiones anteriores para poder comparar resultados si el dataset cambia.
- Los archivos grandes (`data/raw`, `data/interim`, datasets `.csv` pesados) están
  excluidos del repositorio Git (ver `.gitignore`); solo se versiona el código que
  los genera, no los datos en sí.

## 6. Formato elegido y justificación

Se usa **CSV** como formato principal por su compatibilidad universal con pandas,
Excel y las herramientas del equipo, dado que el volumen de datos esperado
(vacantes activas en México) no justifica aún el uso de formatos columnares como
Parquet. Si el dataset consolidado supera los ~500 MB, se evaluará migrar
`data/processed/` a Parquet para mejorar tiempos de lectura.
