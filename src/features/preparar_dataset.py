import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

from variables_derivadas import (
    agregar_variables, CATEGORICAS_DERIVADAS, BINARIAS_DERIVADAS,
    NUMERICAS_DERIVADAS, EXTERNAS, DESCRIPCION,
)

ROOT = Path(__file__).resolve().parents[2]  # carpeta raiz del proyecto
ENTRADA = ROOT / "data" / "processed" / "dataset_limpio_adzuna.csv"
SALIDA_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
SALIDA_DIR.mkdir(parents=True, exist_ok=True)

log = []


def registrar(titulo, texto):
    log.append(f"## {titulo}\n\n{texto}\n")
    print(f"\n=== {titulo} ===")
    print(texto)


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
df = pd.read_csv(ENTRADA)
n_inicial = len(df)
registrar(
    "0. Carga del dataset limpio",
    f"Se cargaron {n_inicial} registros desde `{Path(ENTRADA).name}` "
    f"(salida de Scrums 14-19, limpieza_dataset.py).",
)

# ---------------------------------------------------------------------------
# Scrum 20 - Seleccionar variables relevantes
# ---------------------------------------------------------------------------
# Revisamos, columna por columna, cuanta informacion real tiene cada variable
# predictora definida en campos_requeridos.md (Scrum 10), con los datos YA
# recolectados (no en teoria).
candidatas = [
    "industria", "ubicacion_estado", "ubicacion_ciudad", "modalidad",
    "tipo_empleo", "nivel_puesto", "nivel_educativo_requerido",
    "experiencia_requerida_anios",
]

reporte_cobertura = {}
for c in candidatas:
    if df[c].dtype == object or str(df[c].dtype) == "str":
        vacio = (df[c] == "No especificado").sum()
    else:
        vacio = df[c].isna().sum()
    reporte_cobertura[c] = 1 - (vacio / len(df))

seleccionadas = []
descartadas = []
for c, cobertura in reporte_cobertura.items():
    # Se descarta una variable predictora si tiene 0% de cobertura real
    # (serial constante, no aporta nada al modelo) o si es constante
    # (un solo valor, aunque no sea "No especificado").
    n_valores_unicos = df[c].nunique(dropna=True)
    if cobertura == 0 or n_valores_unicos <= 1:
        descartadas.append((c, cobertura, n_valores_unicos))
    else:
        seleccionadas.append((c, cobertura, n_valores_unicos))

# Con el dataset nacional, la ubicacion se representa con el estado (32 categorias). La ciudad tiene
# ~200 valores distintos, la mayoria con muy pocas vacantes: como variable one-hot agregaria ~200 columnas
# casi vacias y favoreceria el sobreajuste, por lo que se descarta para el modelo (se usa en el EDA).
seleccionadas = [x for x in seleccionadas if x[0] != "ubicacion_ciudad"]
descartadas.append(("ubicacion_ciudad", reporte_cobertura["ubicacion_ciudad"], df["ubicacion_ciudad"].nunique()))

cols_numericas = [c for c, _, _ in seleccionadas if pd.api.types.is_numeric_dtype(df[c])]
cols_categoricas = [c for c, _, _ in seleccionadas if c not in cols_numericas]

# ---------------------------------------------------------------------------
# Scrum 20 (ampliacion) - Ingenieria de caracteristicas
# ---------------------------------------------------------------------------
# Con solo 3 variables utiles el modelo no distingue entre puestos muy distintos
# de la misma industria/ciudad. Se derivan variables adicionales de columnas que
# Adzuna SI entrega (titulo_puesto, empresa, fechas). Ver variables_derivadas.py.
df = agregar_variables(df)
cols_categoricas = cols_categoricas + CATEGORICAS_DERIVADAS
assert df["ingreso_ref_enoe"].notna().all(), "Falta correr src/etl/enoe_referencia.py"
cols_numericas = cols_numericas + BINARIAS_DERIVADAS + NUMERICAS_DERIVADAS + EXTERNAS

def _resumen_derivada(c):
    if c in CATEGORICAS_DERIVADAS:
        dist = df[c].value_counts()
        return ", ".join(f"{k} ({v})" for k, v in dist.items())
    if c in BINARIAS_DERIVADAS:
        return f"{int(df[c].sum())} de {len(df)} vacantes con valor 1"
    return f"min {df[c].min()}, mediana {df[c].median():.0f}, max {df[c].max()}"

tabla_derivadas = "\n".join(
    f"- `{c}`: {DESCRIPCION[c]}\n  Distribucion: {_resumen_derivada(c)}"
    for c in CATEGORICAS_DERIVADAS + BINARIAS_DERIVADAS + NUMERICAS_DERIVADAS + EXTERNAS
)
registrar(
    "Scrum 20 (ampliacion) - Variables derivadas",
    f"Para ampliar el modelo mas alla de 3 variables se agregaron "
    f"{len(CATEGORICAS_DERIVADAS) + len(BINARIAS_DERIVADAS) + len(NUMERICAS_DERIVADAS) + len(EXTERNAS)} "
    f"variables nuevas:\n\n"
    f"- {len(CATEGORICAS_DERIVADAS) + len(BINARIAS_DERIVADAS) + len(NUMERICAS_DERIVADAS)} derivadas de los "
    f"datos de Adzuna con reglas deterministas (palabras clave del titulo, conteo por empresa y "
    f"diferencia de fechas). No se inventan datos: si el titulo no menciona algo, la variable queda "
    f"en su categoria por defecto o en 0.\n"
    f"- {len(EXTERNAS)} de una fuente externa, la ENOE 2026-2T del INEGI: el ingreso mediano del grupo "
    f"de ocupacion al que corresponde el puesto (ver `log_enoe.md`).\n\n{tabla_derivadas}\n\n"
    f"Total de variables predictoras: {len(cols_categoricas) + len(cols_numericas)} "
    f"({len(cols_categoricas)} categoricas: {', '.join(cols_categoricas)}; "
    f"{len(cols_numericas)} numericas/binarias: {', '.join(cols_numericas)}).",
)

tabla_sel = "\n".join(
    f"- `{c}`: {cob:.0%} de cobertura real, {nun} valor(es) distinto(s) -> SE USA"
    for c, cob, nun in seleccionadas
)
tabla_desc = "\n".join(
    f"- `{c}`: {cob:.0%} de cobertura real, {nun} valor(es) distinto(s) -> SE DESCARTA"
    for c, cob, nun in descartadas
)

registrar(
    "Scrum 20 - Seleccionar variables relevantes",
    f"Se evaluo la cobertura REAL de cada variable predictora definida en "
    f"`campos_requeridos.md`, no solo si estaba en el diseno teorico.\n\n"
    f"**Variables que SI se usan como features:**\n{tabla_sel if tabla_sel else '(ninguna)'}\n\n"
    f"**Variables que se DESCARTAN** (sin informacion real en los datos recolectados "
    f"de Adzuna, aunque esten en el diseno original):\n{tabla_desc}\n\n"
    f"Motivo: Adzuna no expone `modalidad`, `nivel_puesto`, `nivel_educativo_requerido` "
    f"ni `experiencia_requerida_anios` en su API publica; quedaron en 'No especificado' "
    f"o vacias al 100% desde la etapa de limpieza (Scrum 16-17). Usar una columna "
    f"constante como feature no aporta nada al modelo y se descarta explicitamente en "
    f"vez de dejarla por inercia. Esto es una limitacion de la fuente de datos; se compensa "
    f"en parte con variables derivadas del titulo y con la ENOE/INEGI (ver ampliacion abajo).\n\n"
    f"`ubicacion_ciudad` si tiene informacion, pero con {df['ubicacion_ciudad'].nunique()} ciudades "
    f"distintas (la mayoria con muy pocas vacantes) se descarta para el modelo: la ubicacion entra como "
    f"`ubicacion_estado` ({df['ubicacion_estado'].nunique()} estados).",
)

# ---------------------------------------------------------------------------
# Scrum 23 - Procesar la informacion salarial (variable objetivo)
# ---------------------------------------------------------------------------
# Solo se puede entrenar con registros que SI tienen salario publicado
# (tiene_salario_publicado=True); el resto se descarta para el modelo
# (quedan solo para analisis descriptivo de cobertura, ya hecho en Scrum 19).
df_mod = df[df["tiene_salario_publicado"]].copy()
n_con_salario = len(df_mod)

df_mod["log_salario"] = np.log1p(df_mod["salario_promedio"])##-

registrar(
    "Scrum 23 - Procesar la informacion salarial",
    f"- Registros con salario publicado (usables para entrenar): {n_con_salario} de "
    f"{n_inicial} ({n_con_salario/n_inicial:.0%}).\n"
    f"- Los {n_inicial - n_con_salario} registros sin salario se excluyen del modelo "
    f"(ya se usaron solo para el analisis de cobertura del Scrum 19).\n"
    f"- Se crea tambien `log_salario` (logaritmo de `salario_promedio` + 1): los salarios "
    f"tienen distribucion sesgada a la derecha (unos pocos valores muy altos), y "
    f"transformarlos a escala logaritmica suele ayudar a que Random Forest / XGBoost "
    f"entrenen mejor. Se deja como columna adicional, no se descarta la original, para "
    f"poder comparar ambas versiones del modelo en el sprint de modelado.\n"
    f"- Rango de `salario_promedio` en estos {n_con_salario} registros: "
    f"${df_mod['salario_promedio'].min():,.0f} - ${df_mod['salario_promedio'].max():,.0f} MXN "
    f"(promedio ${df_mod['salario_promedio'].mean():,.0f}).",
)

# ---------------------------------------------------------------------------
# Scrum 21 y 22 - Estandarizar variables numericas / Transformar categoricas
# ---------------------------------------------------------------------------
# Se arma un ColumnTransformer: escala las numericas (StandardScaler) y
# codifica las categoricas (OneHotEncoder). Ahora mismo no hay variables
# numericas seleccionadas (ver Scrum 20), pero el pipeline queda listo para
# cuando se incorpore una fuente que si traiga experiencia_requerida_anios u
# otra variable numerica.
transformador = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), cols_numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cols_categoricas),
    ],
    remainder="drop",
)

registrar(
    "Scrum 21 - Estandarizar las variables",
    f"Variables numericas seleccionadas para escalar: {cols_numericas if cols_numericas else '(ninguna, ver Scrum 20)'}.\n"
    f"Se usa `StandardScaler` (resta la media, divide entre la desviacion estandar), "
    f"que es el metodo estandar antes de entrenar modelos que combinan variables "
    f"numericas y categoricas. Las variables numericas provienen de la ingenieria de "
    f"caracteristicas (Scrum 20, ampliacion); las binarias (0/1) tambien se escalan "
    f"para mantener un solo tratamiento numerico. El preprocesador ajustado se guarda en "
    f"`models/preprocesador.joblib` para transformar vacantes nuevas al predecir.",
)

registrar(
    "Scrum 22 - Transformar variables categoricas",
    f"Variables categoricas codificadas con `OneHotEncoder`: {cols_categoricas}.\n"
    f"Se eligio one-hot (una columna binaria por categoria) en vez de codificacion "
    f"ordinal porque estas variables no tienen un orden natural (ej. 'industria' no es "
    f"mayor o menor que otra). `handle_unknown='ignore'` evita que el pipeline truene "
    f"si en el futuro aparece una categoria nueva que no estaba en el entrenamiento.",
)

# ---------------------------------------------------------------------------
# Scrum 24 - Preparar las caracteristicas del dataset
# ---------------------------------------------------------------------------
X = df_mod[cols_numericas + cols_categoricas]
y = df_mod["salario_promedio"]
y_log = df_mod["log_salario"]

X_transformado = transformador.fit_transform(X)
# Se guarda el preprocesador para transformar vacantes nuevas al predecir.
joblib.dump(
    {"transformador": transformador, "cols_numericas": cols_numericas,
     "cols_categoricas": cols_categoricas},
    MODELS_DIR / "preprocesador.joblib",
)
nombres_columnas_finales = (
    cols_numericas
    + list(transformador.named_transformers_["cat"].get_feature_names_out(cols_categoricas))
)

registrar(
    "Scrum 24 - Preparar las caracteristicas del dataset",
    f"- Matriz de entrada (`X`) antes de transformar: {X.shape[0]} filas x {X.shape[1]} columnas "
    f"({', '.join(X.columns)}).\n"
    f"- Matriz final (`X_transformado`), despues de escalar + one-hot: {X_transformado.shape[0]} "
    f"filas x {X_transformado.shape[1]} columnas.\n"
    f"- Variable objetivo (`y`): `salario_promedio` (y su version `y_log` en escala logaritmica).\n"
    f"- Columnas finales generadas: {nombres_columnas_finales}",
)

# ---------------------------------------------------------------------------
# Scrum 25 - Dividir los datos para entrenamiento
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test, ylog_train, ylog_test = train_test_split(
    X_transformado, y, y_log, test_size=0.2, random_state=42,
    # Estratificado por Guerrero (estado foco): el conjunto de prueba conserva su proporcion de vacantes
    stratify=(df_mod["ubicacion_estado"] == "Guerrero"),
)

registrar(
    "Scrum 25 - Dividir los datos para entrenamiento",
    f"- Division 80/20 con `random_state=42` (reproducible), estratificada para que Guerrero (estado foco) "
    f"tenga la misma proporcion en entrenamiento y prueba.\n"
    f"- Entrenamiento: {X_train.shape[0]} registros.\n"
    f"- Prueba: {X_test.shape[0]} registros "
    f"({int((df_mod['ubicacion_estado'] == 'Guerrero').sum() * 0.2):d} aprox. de Guerrero).\n"
    f"- Ademas del conjunto de prueba, los resultados se confirman con validacion cruzada repetida "
    f"(`validacion_investigacion.py`), que usa todos los registros y da intervalos de confianza.",
)

# ---------------------------------------------------------------------------
# Guardar salidas
# ---------------------------------------------------------------------------
train_df = pd.DataFrame(X_train, columns=nombres_columnas_finales)
train_df["salario_promedio"] = y_train.values
train_df["log_salario"] = ylog_train.values

test_df = pd.DataFrame(X_test, columns=nombres_columnas_finales)
test_df["salario_promedio"] = y_test.values
test_df["log_salario"] = ylog_test.values

train_df.to_csv(SALIDA_DIR / "train.csv", index=False, encoding="utf-8-sig")
test_df.to_csv(SALIDA_DIR / "test.csv", index=False, encoding="utf-8-sig")

with open(REPORTS_DIR / "log_preparacion.md", "w", encoding="utf-8") as f:
    f.write("# Evidencia de preparacion de datos para modelado (Scrums 20-25)\n\n")
    f.write("\n".join(log))

print("\nListo. Archivos generados en:", SALIDA_DIR)
