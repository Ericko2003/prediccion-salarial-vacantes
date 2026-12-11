"""
limpieza_dataset.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Actividades del anteproyecto: 12 (consolidar), 13 (revisar cantidad) y 14-19 (limpieza de datos).

Entradas (data/raw/adzuna/):
  - vacantes_guerrero_adzuna.csv (o .xlsx): extraccion original de Guerrero (Acapulco y Chilpancingo,
    publicaciones de marzo a septiembre de 2026).
  - vacantes_mexico_adzuna_<fecha>.csv: extraccion nacional de los 32 estados (src/etl/recoleccion_adzuna.py).
Salida:  data/processed/dataset_limpio_adzuna.csv, reports/log_limpieza.md
"""

from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "adzuna"
_BASE = RAW / "vacantes_guerrero_adzuna"
ENTRADA_GUERRERO = _BASE.with_suffix(".xlsx") if _BASE.with_suffix(".xlsx").exists() else _BASE.with_suffix(".csv")
ENTRADAS_NACIONAL = sorted(RAW.glob("vacantes_mexico_adzuna_*.csv"))
SALIDA_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
SALIDA_DIR.mkdir(parents=True, exist_ok=True)

# Salario minimo general 2026: $9,582 mensuales (ENOE 2026-T2, columna `salario`; ver log_enoe.md)
SALARIO_MINIMO_ANUAL = 9582 * 12
UMBRAL_SALARIO = SALARIO_MINIMO_ANUAL * 0.5   # por debajo: dato inverosimil para un salario anual
VIGENCIA_DIAS = 365                           # solo vacantes publicadas en el ultimo anio

COLUMNAS_REQUERIDAS = [
    "id_vacante", "fuente", "fecha_publicacion", "fecha_extraccion", "titulo_puesto", "empresa", "industria",
    "ubicacion_estado", "ubicacion_ciudad", "modalidad", "tipo_empleo", "nivel_puesto",
    "nivel_educativo_requerido", "experiencia_requerida_anios", "salario_min", "salario_max",
    "salario_promedio", "moneda", "periodicidad_salario", "tiene_salario_publicado",
]
log = []


def registrar(titulo, texto):
    log.append(f"## {titulo}\n\n{texto}\n")
    print(f"\n=== {titulo} ===\n{texto}")


# ---------------------------------------------------------------------------
# Scrum 12 - Consolidar los datos obtenidos
# ---------------------------------------------------------------------------
gro = pd.read_csv(ENTRADA_GUERRERO) if ENTRADA_GUERRERO.suffix == ".csv" else pd.read_excel(ENTRADA_GUERRERO)
gro["lote"] = "Guerrero (mar-sep 2026)"
partes = [gro]
for f in ENTRADAS_NACIONAL:
    nac = pd.read_csv(f)
    nac["lote"] = f"Nacional ({nac['fecha_extraccion'].iloc[0]})"
    partes.append(nac)
df = pd.concat(partes, ignore_index=True)
df["id_vacante"] = df["id_vacante"].astype(str)
for c in ("titulo_puesto", "empresa", "ubicacion_estado", "ubicacion_ciudad"):
    df[c] = df[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
n_inicial = len(df)
por_lote = df["lote"].value_counts()

registrar(
    "Scrum 12 - Consolidar los datos obtenidos",
    f"Se unieron {len(partes)} extracciones de Adzuna en una sola tabla con las mismas 20 columnas "
    f"(`campos_requeridos`) mas la columna `lote`, que indica de que extraccion viene cada vacante:\n"
    + "\n".join(f"- {l}: {n} registros" for l, n in por_lote.items())
    + f"\n\nTotal consolidado: {n_inicial} registros. La extraccion nacional agrega tres columnas que la original "
    f"no tenia (`salario_es_estimado`, `descripcion`, `tipo_contrato`); en las vacantes de la extraccion original "
    f"quedan vacias.",
)

# ---------------------------------------------------------------------------
# Scrum 13 - Revisar la cantidad de registros
# ---------------------------------------------------------------------------
dist_estado = df["ubicacion_estado"].value_counts()
registrar(
    "Scrum 13 - Revisar la cantidad de registros",
    f"- Estados representados: {dist_estado.size}; ciudades: {df['ubicacion_ciudad'].nunique()}; "
    f"empresas: {df['empresa'].nunique()}.\n"
    f"- Vacantes por estado: minimo {dist_estado.min()} ({dist_estado.idxmin()}), maximo {dist_estado.max()} "
    f"({dist_estado.idxmax()}), mediana {dist_estado.median():.0f}.\n"
    f"- Guerrero (estado foco del estudio): {dist_estado.get('Guerrero', 0)} registros.\n"
    f"- Con salario: {int(df['tiene_salario_publicado'].sum())} ({df['tiene_salario_publicado'].mean():.0%}).",
)

# ---------------------------------------------------------------------------
# Scrum 14 - Detectar registros duplicados
# ---------------------------------------------------------------------------
dup_id = int(df["id_vacante"].duplicated().sum())
clave = ["titulo_puesto", "empresa", "ubicacion_ciudad"]
mask_cont = df.duplicated(subset=clave, keep=False)
registrar(
    "Scrum 14 - Detectar registros duplicados",
    f"- Duplicados por `id_vacante` (la misma vacante en las dos extracciones): {dup_id}.\n"
    f"- Duplicados por contenido (mismo titulo + empresa + ciudad con distinto id): {int(mask_cont.sum())} registros "
    f"en {df[mask_cont].groupby(clave).ngroups} grupos. Son republicaciones del mismo anuncio en fechas distintas "
    f"(por ejemplo, las tutorias de SuperProf en la extraccion de Guerrero).",
)

# ---------------------------------------------------------------------------
# Scrum 15 - Eliminar registros duplicados
# ---------------------------------------------------------------------------
antes = len(df)
df = df.sort_values(["fecha_extraccion", "fecha_publicacion"], ascending=False)
df = df.drop_duplicates("id_vacante", keep="first")
df = df.drop_duplicates(subset=clave, keep="first").sort_index()
eliminados = antes - len(df)
registrar(
    "Scrum 15 - Eliminar registros duplicados",
    f"- Criterio: de cada vacante repetida se conserva la extraccion y la publicacion mas recientes (reflejan el "
    f"salario y estado mas actuales del anuncio).\n- Registros eliminados: {eliminados}. Quedan {len(df)}.",
)

# ---------------------------------------------------------------------------
# Criterio de seleccion (Scrum 4): vigencia del anuncio
# ---------------------------------------------------------------------------
dias = (pd.to_datetime(df["fecha_extraccion"]) - pd.to_datetime(df["fecha_publicacion"])).dt.days
antiguas = int((dias > VIGENCIA_DIAS).sum())
df = df[dias <= VIGENCIA_DIAS].copy()
registrar(
    "Criterio de seleccion - Vigencia del anuncio",
    f"Se conservan solo las vacantes publicadas como maximo {VIGENCIA_DIAS} dias antes de su extraccion, para que "
    f"los salarios correspondan al mismo periodo (2026) que la ENOE usada como referencia. Se excluyeron "
    f"{antiguas} vacantes mas antiguas. Quedan {len(df)}.",
)

# ---------------------------------------------------------------------------
# Scrum 16 - Identificar valores faltantes
# ---------------------------------------------------------------------------
nan = df[COLUMNAS_REQUERIDAS].isna().sum()
nan = nan[nan > 0]
ph = {c: int((df[c] == "No especificado").sum()) for c in COLUMNAS_REQUERIDAS
      if df[c].dtype == object and (df[c] == "No especificado").any()}
n_unknown = int((df["industria"] == "Unknown").sum())
registrar(
    "Scrum 16 - Identificar valores faltantes",
    "**Valores nulos (NaN):**\n" + "\n".join(f"- `{c}`: {v} de {len(df)} ({v / len(df):.0%})" for c, v in nan.items())
    + "\n\n**'No especificado' (la API no entrega el campo):**\n"
    + "\n".join(f"- `{c}`: {v} de {len(df)} ({v / len(df):.0%})" for c, v in ph.items())
    + f"\n\n**Otros:** `industria` = 'Unknown' en {n_unknown} registros ({n_unknown / len(df):.0%}).",
)

# ---------------------------------------------------------------------------
# Scrum 17 - Tratar los valores faltantes
# ---------------------------------------------------------------------------
df.loc[df["industria"] == "Unknown", "industria"] = "No especificado"
registrar(
    "Scrum 17 - Tratar los valores faltantes",
    "Decisiones (ninguna inventa datos):\n\n"
    "1. `industria` = 'Unknown' -> 'No especificado' (unifica idioma y criterio).\n"
    "2. `experiencia_requerida_anios`, `modalidad`, `nivel_puesto`, `nivel_educativo_requerido`: Adzuna no los "
    "entrega; no se imputan. Se aproximan con variables derivadas del titulo (Scrum 20) y con la ENOE.\n"
    "3. `tipo_empleo` = 'No especificado': categoria real (Adzuna no siempre manda `contract_time`), se conserva.\n"
    "4. Salario nulo: no se imputa la variable objetivo; esas vacantes se excluyen del entrenamiento mediante "
    "`tiene_salario_publicado=False`.",
)

# ---------------------------------------------------------------------------
# Scrum 18 - Corregir inconsistencias
# ---------------------------------------------------------------------------
con_sal = df.dropna(subset=["salario_min", "salario_max"])
igual = (con_sal["salario_min"] == con_sal["salario_max"]).mean()
igual_por_lote = con_sal.groupby("lote").apply(lambda g: (g["salario_min"] == g["salario_max"]).mean(), include_groups=False)
sosp = df[df["salario_promedio"].notna() & (df["salario_promedio"] < UMBRAL_SALARIO)]
ejemplos = sosp.sort_values("salario_promedio").head(6)
df.loc[sosp.index, "tiene_salario_publicado"] = False
df.loc[sosp.index, ["salario_min", "salario_max", "salario_promedio"]] = pd.NA
estimados = df.loc[df["tiene_salario_publicado"], "salario_es_estimado"]

registrar(
    "Scrum 18 - Corregir inconsistencias",
    f"1. **Salarios inverosimiles:** {len(sosp)} vacantes declaraban un salario anual menor a ${UMBRAL_SALARIO:,.0f} "
    f"(la mitad del salario minimo anual 2026, ${SALARIO_MINIMO_ANUAL:,}). Suelen ser pagos por hora, por dia o "
    f"por semana capturados como anuales, o vacantes remotas pagadas en otra moneda. No se corrigen adivinando: "
    f"se anula el salario (`tiene_salario_publicado=False`). Ejemplos:\n"
    + "\n".join(f"   - '{r.titulo_puesto[:60]}' ({r.ubicacion_estado}): ${r.salario_promedio:,.0f}" for r in ejemplos.itertuples())
    + f"\n2. **Rango salarial:** `salario_min` = `salario_max` en el {igual:.0%} de las vacantes con salario ("
    + ", ".join(f"{l}: {v:.0%}" for l, v in igual_por_lote.items())
    + "). En el resto se usa el punto medio del rango (`salario_promedio`).\n"
    f"3. **Salario estimado vs. publicado:** la extraccion nacional trae el indicador `salary_is_predicted` de Adzuna: "
    f"{(estimados == 0).sum()} salarios publicados por el empleador y {(estimados == 1).sum()} estimados por Adzuna. "
    f"En la extraccion de Guerrero ese dato no se guardo ({estimados.isna().sum()} salarios sin indicador).\n"
    f"4. **Fechas:** publicaciones entre {df['fecha_publicacion'].min()} y {df['fecha_publicacion'].max()}; "
    f"ninguna posterior a su fecha de extraccion: "
    f"{'OK' if (pd.to_datetime(df['fecha_publicacion']) <= pd.to_datetime(df['fecha_extraccion'])).all() else 'REVISAR'}.\n"
    f"5. **Texto:** se quitaron espacios dobles y al inicio/fin en titulo, empresa, estado y ciudad.",
)

# ---------------------------------------------------------------------------
# Scrum 19 - Validar el dataset limpio
# ---------------------------------------------------------------------------
checks = [
    ("Sin duplicados por id_vacante", not df["id_vacante"].duplicated().any()),
    ("Sin duplicados por contenido (titulo+empresa+ciudad)", not df.duplicated(subset=clave).any()),
    (f"Salarios >= ${UMBRAL_SALARIO:,.0f}", (df["salario_promedio"].dropna() >= UMBRAL_SALARIO).all()),
    ("tiene_salario_publicado coincide con salario_promedio no nulo",
     (df["tiene_salario_publicado"] == df["salario_promedio"].notna()).all()),
    ("Moneda unica (MXN)", set(df["moneda"].unique()) == {"MXN"}),
    ("Sin categorias 'Unknown'", not (df["industria"] == "Unknown").any()),
    ("Las 20 columnas requeridas presentes", set(COLUMNAS_REQUERIDAS).issubset(df.columns)),
    ("Estado conocido en todas las vacantes", not df["ubicacion_estado"].isin(["No especificado", "nan"]).any()),
]
todos_ok = all(ok for _, ok in checks)
n_sal = int(df["tiene_salario_publicado"].sum())
gro_sal = int(df.loc[df["ubicacion_estado"] == "Guerrero", "tiene_salario_publicado"].sum())
registrar(
    "Scrum 19 - Validar el dataset limpio",
    "\n".join(f"- [{'OK' if ok else 'FALLA'}] {n}" for n, ok in checks)
    + f"\n\n**Resultado global: {'VALIDO' if todos_ok else 'REVISAR'}**\n\n"
    f"Resumen: {n_inicial} registros consolidados -> {len(df)} despues de limpiar; {n_sal} con salario utilizable "
    f"para entrenamiento, de los cuales {gro_sal} son de Guerrero. Estados con salario: "
    f"{df.loc[df['tiene_salario_publicado'], 'ubicacion_estado'].nunique()}.",
)
assert todos_ok, "Alguna validacion fallo, revisar antes de continuar"

df.to_csv(SALIDA_DIR / "dataset_limpio_adzuna.csv", index=False, encoding="utf-8-sig")
with open(REPORTS_DIR / "log_limpieza.md", "w", encoding="utf-8") as f:
    f.write("# Evidencia de consolidacion y limpieza del dataset (Scrums 12-19)\n\n")
    f.write(f"Fecha de ejecucion: {date.today().isoformat()}\n\n")
    f.write("\n".join(log))
print("\nListo. Archivos generados en:", SALIDA_DIR)
