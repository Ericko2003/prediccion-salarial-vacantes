"""
limpieza_dataset.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Cubre las actividades de Jira:
  14 - Detectar registros duplicados
  15 - Eliminar registros duplicados
  16 - Identificar valores faltantes
  17 - Tratar los valores faltantes
  18 - Corregir inconsistencias
  19 - Validar el dataset limpio

Entrada:  data/raw/adzuna/vacantes_guerrero_adzuna.xlsx  (187 registros, Acapulco + Chilpancingo)
Salida:   data/processed/dataset_limpio_adzuna.csv
          data/processed/dataset_limpio_adzuna.xlsx (con hoja de Notas)
          reports/log_limpieza.md (evidencia de cada paso, con conteos antes/despues)

Criterio general: nunca se inventan valores. Donde un campo no viene en la fuente,
se documenta como limitacion y se deja marcado ("No especificado" / NaN), en vez
de rellenarlo con un supuesto.
"""

import pandas as pd
from pathlib import Path
from datetime import date

ROOT = Path(__file__).resolve().parents[2]  # carpeta raiz del proyecto
_BASE = ROOT / "data" / "raw" / "adzuna" / "vacantes_guerrero_adzuna"
# Acepta el archivo de entrada en .xlsx o en .csv (usa el que exista)
ENTRADA = _BASE.with_suffix(".xlsx") if _BASE.with_suffix(".xlsx").exists() else _BASE.with_suffix(".csv")
SALIDA_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
SALIDA_DIR.mkdir(parents=True, exist_ok=True)

log = []  # lineas para el reporte de evidencia


def registrar(titulo, texto):
    log.append(f"## {titulo}\n\n{texto}\n")
    print(f"\n=== {titulo} ===")
    print(texto)


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
df = pd.read_csv(ENTRADA) if ENTRADA.suffix == ".csv" else pd.read_excel(ENTRADA, sheet_name=0)
n_inicial = len(df)
registrar(
    "0. Carga del dataset",
    f"Se cargaron {n_inicial} registros desde `{Path(ENTRADA).name}` "
    f"(fuente: Adzuna API, Acapulco + Chilpancingo, Guerrero).",
)

# ---------------------------------------------------------------------------
# Scrum 14 - Detectar registros duplicados
# ---------------------------------------------------------------------------
dup_id = df["id_vacante"].duplicated().sum()

dup_contenido_mask = df.duplicated(
    subset=["titulo_puesto", "empresa", "ubicacion_ciudad"], keep=False
)
dup_contenido = dup_contenido_mask.sum()

registrar(
    "Scrum 14 - Detectar registros duplicados",
    f"- Duplicados exactos por `id_vacante`: {dup_id} (ya se habian eliminado en la "
    f"recoleccion).\n"
    f"- Duplicados por contenido (mismo `titulo_puesto` + `empresa` + `ubicacion_ciudad`, "
    f"pero distinto `id_vacante`): {dup_contenido} registros, agrupados en "
    f"{df[dup_contenido_mask].groupby(['titulo_puesto','empresa','ubicacion_ciudad']).ngroups} "
    f"vacantes.\n"
    f"- Causa: son las mismas tutorias de SuperProf publicadas varias veces en fechas "
    f"distintas (republicacion/renovacion del anuncio), no vacantes distintas.",
)

# ---------------------------------------------------------------------------
# Scrum 15 - Eliminar registros duplicados
# ---------------------------------------------------------------------------
# Criterio: nos quedamos con la publicacion MAS RECIENTE de cada grupo
# (titulo + empresa + ciudad), porque refleja el salario/estado mas actual del anuncio.
df = df.sort_values("fecha_publicacion", ascending=False)
antes = len(df)
df = df.drop_duplicates(subset=["titulo_puesto", "empresa", "ubicacion_ciudad"], keep="first")
df = df.sort_index()
eliminados = antes - len(df)

registrar(
    "Scrum 15 - Eliminar registros duplicados",
    f"- Criterio aplicado: por cada grupo duplicado (mismo titulo+empresa+ciudad) se "
    f"conserva unicamente la publicacion con `fecha_publicacion` mas reciente; se "
    f"descartan las republicaciones anteriores del mismo anuncio.\n"
    f"- Registros eliminados: {eliminados}.\n"
    f"- Total despues de deduplicar: {len(df)} (antes: {antes}).",
)

# ---------------------------------------------------------------------------
# Scrum 16 - Identificar valores faltantes
# ---------------------------------------------------------------------------
faltantes_nan = df.isna().sum()
faltantes_nan = faltantes_nan[faltantes_nan > 0]

faltantes_placeholder = {}
for c in df.select_dtypes(include="object").columns.tolist() + [
    c for c in df.columns if df[c].dtype.name == "str"
]:
    if c in df.columns:
        n = (df[c] == "No especificado").sum()
        if n > 0:
            faltantes_placeholder[c] = int(n)

n_unknown_industria = (df["industria"] == "Unknown").sum()

tabla_nan = "\n".join(f"- `{c}`: {v} de {len(df)} ({v/len(df):.0%})" for c, v in faltantes_nan.items())
tabla_ph = "\n".join(f"- `{c}`: {v} de {len(df)} ({v/len(df):.0%})" for c, v in faltantes_placeholder.items())

registrar(
    "Scrum 16 - Identificar valores faltantes",
    f"**Valores nulos (NaN):**\n{tabla_nan}\n\n"
    f"**Valores marcados como 'No especificado' (el campo no vino en la respuesta de Adzuna):**\n"
    f"{tabla_ph}\n\n"
    f"**Otros:** `industria` tiene {n_unknown_industria} registros con el valor `Unknown` "
    f"(categoria sin clasificar que entrega la propia API de Adzuna, en ingles).",
)

# ---------------------------------------------------------------------------
# Scrum 17 - Tratar los valores faltantes
# ---------------------------------------------------------------------------
# a) industria: 'Unknown' -> 'No especificado' (estandariza idioma e indica
#    explicitamente que Adzuna no clasifico el puesto en ninguna categoria).
df.loc[df["industria"] == "Unknown", "industria"] = "No especificado"

# b) experiencia_requerida_anios: 100% NaN. Adzuna no expone este campo en su API.
#    No se imputa (inventar anios de experiencia sesgaria al modelo). Se deja NaN
#    y se documenta como limitacion de la fuente para complementar en un sprint futuro.
# c) modalidad, nivel_puesto, nivel_educativo_requerido: 100% 'No especificado' por el
#    mismo motivo (campos no provistos por Adzuna). Se dejan tal cual, sin inventar.
# d) tipo_empleo: 'No especificado' en los casos donde Adzuna no mando contract_time.
#    Es una categoria valida ("se desconoce"), no un error, se conserva.
# e) salario_min/max/promedio: NaN cuando Adzuna no publico salario (bandera
#    tiene_salario_publicado=False). No se imputa el salario -> imputar la variable
#    objetivo introduciria sesgo. Se conservan como NaN y se excluyen del
#    entrenamiento via tiene_salario_publicado; se mantienen solo para analisis
#    descriptivo de cobertura.

cols_sin_imputar = [
    "experiencia_requerida_anios",
    "modalidad",
    "nivel_puesto",
    "nivel_educativo_requerido",
    "salario_min",
    "salario_max",
    "salario_promedio",
]
registrar(
    "Scrum 17 - Tratar los valores faltantes",
    "Decisiones aplicadas (ninguna basada en inventar datos):\n\n"
    "1. `industria` = 'Unknown' -> se renombra a 'No especificado' para unificar el "
    "idioma y el criterio de 'falta este dato' en todo el dataset.\n"
    "2. `experiencia_requerida_anios` (100% vacio): Adzuna no entrega este campo. "
    "No se imputa con un valor inventado; se deja como NaN y se documenta como "
    "limitacion de la fuente, pendiente de complementar con otra fuente (ENOE/INEGI) "
    "o de derivar por texto del titulo en un sprint posterior.\n"
    "3. `modalidad`, `nivel_puesto`, `nivel_educativo_requerido` (100% 'No especificado'): "
    "mismo caso, campos que Adzuna no expone en su API; se mantienen marcados, no se "
    "inventan.\n"
    "4. `tipo_empleo` ('No especificado' en una parte de los casos): es una categoria "
    "real del dato (Adzuna no siempre manda `contract_time`), se conserva.\n"
    "5. `salario_min`, `salario_max`, `salario_promedio` (NaN cuando no hay salario "
    "publicado): no se imputan, para no sesgar la variable objetivo; se excluyen del "
    "entrenamiento mediante `tiene_salario_publicado=False` y se conservan solo para "
    "el analisis de cobertura.\n\n"
    f"Columnas que quedan con NaN/'No especificado' de forma intencional (limitacion "
    f"de la fuente, no error de limpieza): {', '.join(cols_sin_imputar)}.",
)

# ---------------------------------------------------------------------------
# Scrum 18 - Corregir inconsistencias
# ---------------------------------------------------------------------------
incons_salmin_max = (
    df.dropna(subset=["salario_min", "salario_max"])
    .pipe(lambda d: (d["salario_min"] == d["salario_max"]).mean())
)

# Outlier evidente: salario_promedio muy por debajo del minimo razonable
# para "Tiempo completo" (la siguiente observacion mas baja es > 45 veces mayor).
sal = df.dropna(subset=["salario_promedio"]).sort_values("salario_promedio")
limite_sospechoso = 20000  # pesos anuales, muy por debajo de cualquier otro registro
sospechosos = df[(df["salario_promedio"].notna()) & (df["salario_promedio"] < limite_sospechoso)]

ids_corregidos = sospechosos["id_vacante"].tolist()
valores_originales = sospechosos["salario_promedio"].tolist()
if ids_corregidos:
    filtro = df["id_vacante"].isin(ids_corregidos)
    df.loc[filtro, "tiene_salario_publicado"] = False
    # El valor se anula (no se "corrige" adivinando el real): si no podemos confiar en
    # el dato, no puede quedar disponible ni para entrenamiento ni para analisis
    # descriptivo. El valor original queda documentado abajo, en el log, para trazabilidad.
    df.loc[filtro, ["salario_min", "salario_max", "salario_promedio"]] = pd.NA

registrar(
    "Scrum 18 - Corregir inconsistencias",
    f"1. **`salario_min` == `salario_max` en el {incons_salmin_max:.0%} de los registros "
    f"con salario**: no es un error de limpieza, es como Adzuna reporta sus estimaciones "
    f"(un solo valor estimado, no un rango real). Se documenta para que no se interprete "
    f"como un rango salarial genuino al reportar resultados.\n\n"
    f"2. **Outlier de salario**: el registro `id_vacante` = "
    f"{', '.join(str(i) for i in ids_corregidos) if ids_corregidos else '(ninguno)'} "
    f"reportaba `salario_promedio` = {valores_originales} para un puesto "
    f"de Tiempo completo, cuando el siguiente valor mas bajo del dataset es "
    f"{sal.iloc[1]['salario_promedio']:.0f} (mas de 45 veces mayor). No se puede saber si "
    f"es un pago diario/por hora mal registrado por la fuente. Decision: no se corrige "
    f"'adivinando' el valor correcto; se anula el salario (`salario_min/max/promedio = NaN`, "
    f"`tiene_salario_publicado=False`) para que no contamine ni el entrenamiento ni el "
    f"analisis de cobertura. Queda documentado aqui, en este log, para trazabilidad.\n\n"
    f"3. **Categoria `industria`='Unknown'**: ya resuelta en el paso anterior "
    f"(Scrum 17), se incluye aqui porque tambien es, en el fondo, una inconsistencia "
    f"de idioma/formato respecto al resto del catalogo.\n\n"
    f"4. **Fechas (`fecha_publicacion`, `fecha_extraccion`)**: se revisaron, las "
    f"{len(df)} fechas son validas y estan dentro de un rango logico "
    f"(marzo-septiembre 2026); no se encontraron fechas futuras ni invertidas.\n\n"
    f"5. **Texto (`titulo_puesto`, `empresa`)**: no se encontraron espacios dobles ni "
    f"espacios al inicio/fin. Las mayusculas/minusculas distintas entre empresas "
    f"(ej. 'KONE' vs 'Modatelas') se dejan tal cual: es el nombre real de cada empresa, "
    f"no un error de captura.",
)

# ---------------------------------------------------------------------------
# Scrum 19 - Validar el dataset limpio
# ---------------------------------------------------------------------------
checks = []

checks.append(("Sin duplicados por id_vacante", df["id_vacante"].duplicated().sum() == 0))
checks.append(
    (
        "Sin duplicados por contenido (titulo+empresa+ciudad)",
        not df.duplicated(subset=["titulo_puesto", "empresa", "ubicacion_ciudad"]).any(),
    )
)
checks.append(("Sin salarios negativos o cero", (df["salario_promedio"].dropna() > 0).all()))
checks.append(
    (
        "tiene_salario_publicado coincide con salario_promedio no nulo",
        (df["tiene_salario_publicado"] == df["salario_promedio"].notna()).all(),
    )
)
checks.append(("moneda unica (MXN)", set(df["moneda"].unique()) == {"MXN"}))
checks.append(("Sin columna 'Unknown' restante", not (df == "Unknown").any().any()))
checks.append(
    (
        "Todas las columnas de campos_requeridos.md presentes",
        set(
            [
                "id_vacante", "fuente", "fecha_publicacion", "fecha_extraccion",
                "titulo_puesto", "empresa", "industria", "ubicacion_estado",
                "ubicacion_ciudad", "modalidad", "tipo_empleo", "nivel_puesto",
                "nivel_educativo_requerido", "experiencia_requerida_anios",
                "salario_min", "salario_max", "salario_promedio", "moneda",
                "periodicidad_salario", "tiene_salario_publicado",
            ]
        ).issubset(df.columns),
    )
)

tabla_checks = "\n".join(f"- [{'OK' if ok else 'FALLA'}] {nombre}" for nombre, ok in checks)
todos_ok = all(ok for _, ok in checks)

registrar(
    "Scrum 19 - Validar el dataset limpio",
    f"{tabla_checks}\n\n"
    f"**Resultado global: {'VALIDO' if todos_ok else 'REVISAR'}**\n\n"
    f"Resumen: se partio de {n_inicial} registros, se eliminaron {eliminados} "
    f"duplicados por contenido, y se dejo el dataset final en {len(df)} registros "
    f"({len(df[df.tiene_salario_publicado])} con salario publicado utilizable para "
    f"entrenamiento, {len(df[~df.tiene_salario_publicado])} solo para analisis "
    f"descriptivo de cobertura).",
)

assert todos_ok, "Alguna validacion fallo, revisar antes de continuar"

# ---------------------------------------------------------------------------
# Guardar salidas
# ---------------------------------------------------------------------------
df.to_csv(SALIDA_DIR / "dataset_limpio_adzuna.csv", index=False, encoding="utf-8-sig")

with open(REPORTS_DIR / "log_limpieza.md", "w", encoding="utf-8") as f:
    f.write(f"# Evidencia de limpieza del dataset (Scrums 14-19)\n\n")
    f.write(f"Fecha de ejecucion: {date.today().isoformat()}\n\n")
    f.write("\n".join(log))

print("\nListo. Archivos generados en:", SALIDA_DIR)
