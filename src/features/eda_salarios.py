"""
eda_salarios.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Cubre las actividades de Jira (segun el tablero actual):
  25 (antes "26" en la hoja original) - Analizar la distribucion salarial
  27 (antes "28") - Analizar salarios por ubicacion
  29 (antes "30") - Generar visualizaciones exploratorias

NO cubre (documentado como bloqueado, no se inventa nada):
  26 - Analizar salarios por experiencia -> Adzuna no entrega experiencia_requerida_anios
  28 - Analizar habilidades requeridas -> Adzuna no entrega un campo de skills/requisitos

Entrada:  data/processed/dataset_limpio_adzuna.csv
Salida:   reports/figures/01_distribucion_salarial.png
          reports/figures/02_salario_por_ciudad.png
          reports/figures/03_salario_por_industria.png
          reports/figures/04_salario_por_tipo_empleo.png
          reports/log_eda.md
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # carpeta raiz del proyecto
ENTRADA = ROOT / "data" / "processed" / "dataset_limpio_adzuna.csv"
SALIDA_DIR = ROOT / "reports" / "figures"
SALIDA_DIR.mkdir(parents=True, exist_ok=True)

# Paleta simple y consistente para todas las graficas
COLOR_PRINCIPAL = "#2F5233"   # mismo verde usado en los Excel entregados antes
COLOR_SECUNDARIO = "#8BA888"
plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
})

log = []


def registrar(titulo, texto):
    log.append(f"## {titulo}\n\n{texto}\n")
    print(f"\n=== {titulo} ===")
    print(texto)


df = pd.read_csv(ENTRADA)
df_sal = df[df["tiene_salario_publicado"]].copy()

registrar(
    "0. Dataset usado",
    f"Se usan los {len(df_sal)} registros con salario publicado (de {len(df)} totales), "
    f"salida de `limpieza_dataset.py` (Scrums 14-19).",
)

# ---------------------------------------------------------------------------
# Scrum 25 (tablero) - Analizar la distribucion salarial
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(df_sal["salario_promedio"], bins=20, color=COLOR_PRINCIPAL, edgecolor="white")
ax.set_title("Distribución del salario promedio anual (vacantes Guerrero)")
ax.set_xlabel("Salario promedio (MXN)")
ax.set_ylabel("Número de vacantes")
ax.axvline(df_sal["salario_promedio"].median(), color="#C0392B", linestyle="--", linewidth=1.5,
           label=f"Mediana: ${df_sal['salario_promedio'].median():,.0f}")
ax.legend()
fig.tight_layout()
fig.savefig(SALIDA_DIR / "01_distribucion_salarial.png", dpi=150)
plt.close(fig)

registrar(
    "Scrum 25 (tablero) - Analizar la distribucion salarial",
    f"- Media: ${df_sal['salario_promedio'].mean():,.0f} MXN/anio.\n"
    f"- Mediana: ${df_sal['salario_promedio'].median():,.0f} MXN/anio.\n"
    f"- Minimo: ${df_sal['salario_promedio'].min():,.0f}, Maximo: ${df_sal['salario_promedio'].max():,.0f}.\n"
    f"- La media esta por encima de la mediana -> distribucion sesgada a la derecha "
    f"(hay vacantes con salarios muy altos que jalan el promedio hacia arriba). Esto "
    f"confirma que usar `log_salario` (Scrum 23) es una buena idea para el modelado.\n"
    f"- Grafica: `figures/01_distribucion_salarial.png`.",
)

# ---------------------------------------------------------------------------
# Scrum 27 (tablero) - Analizar salarios por ubicacion
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4.5))
ciudades = df_sal["ubicacion_ciudad"].unique()
datos_por_ciudad = [df_sal[df_sal["ubicacion_ciudad"] == c]["salario_promedio"] for c in ciudades]
bp = ax.boxplot(datos_por_ciudad, tick_labels=ciudades, patch_artist=True)
for patch in bp["boxes"]:
    patch.set_facecolor(COLOR_SECUNDARIO)
ax.set_title("Salario promedio por ciudad")
ax.set_ylabel("Salario promedio (MXN)")
fig.tight_layout()
fig.savefig(SALIDA_DIR / "02_salario_por_ciudad.png", dpi=150)
plt.close(fig)

resumen_ciudad = df_sal.groupby("ubicacion_ciudad")["salario_promedio"].agg(["count", "mean", "median"])
tabla_ciudad = "\n".join(
    f"- {c}: {int(r['count'])} vacantes, media ${r['mean']:,.0f}, mediana ${r['median']:,.0f}"
    for c, r in resumen_ciudad.iterrows()
)

registrar(
    "Scrum 27 (tablero) - Analizar salarios por ubicacion",
    f"{tabla_ciudad}\n\n"
    f"Grafica: `figures/02_salario_por_ciudad.png`. Con tan pocas vacantes de "
    f"Chilpancingo (comparado con Acapulco), esta comparacion es preliminar: no alcanza "
    f"todavia para afirmar con seguridad que una ciudad paga mejor que otra.",
)

# ---------------------------------------------------------------------------
# Scrum 29 (tablero) - Generar visualizaciones exploratorias (adicionales)
# ---------------------------------------------------------------------------
top_industrias = df_sal["industria"].value_counts().head(8).index
fig, ax = plt.subplots(figsize=(7, 4.5))
resumen_ind = (
    df_sal[df_sal["industria"].isin(top_industrias)]
    .groupby("industria")["salario_promedio"].median()
    .sort_values()
)
ax.barh(resumen_ind.index, resumen_ind.values, color=COLOR_PRINCIPAL)
ax.set_title("Salario mediano por industria")
ax.set_xlabel("Salario promedio mediano (MXN)")
fig.tight_layout()
fig.savefig(SALIDA_DIR / "03_salario_por_industria.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4.5))
tipos = df_sal["tipo_empleo"].unique()
datos_tipo = [df_sal[df_sal["tipo_empleo"] == t]["salario_promedio"] for t in tipos]
bp = ax.boxplot(datos_tipo, tick_labels=tipos, patch_artist=True)
for patch in bp["boxes"]:
    patch.set_facecolor(COLOR_SECUNDARIO)
ax.set_title("Salario promedio por tipo de empleo")
ax.set_ylabel("Salario promedio (MXN)")
plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
fig.tight_layout()
fig.savefig(SALIDA_DIR / "04_salario_por_tipo_empleo.png", dpi=150)
plt.close(fig)

registrar(
    "Scrum 29 (tablero) - Generar visualizaciones exploratorias",
    f"Dos graficas adicionales:\n"
    f"- `figures/03_salario_por_industria.png`: salario mediano por industria "
    f"(top {len(top_industrias)} industrias con mas vacantes).\n"
    f"- `figures/04_salario_por_tipo_empleo.png`: salario por tipo de empleo "
    f"(tiempo completo / medio tiempo / no especificado).",
)

registrar(
    "Pendientes bloqueados (no se inventa informacion)",
    "- **Scrum 26 - Analizar salarios por experiencia**: NO se puede hacer. Adzuna no "
    "entrega `experiencia_requerida_anios` en ningun registro (0% de cobertura, "
    "confirmado en Scrum 20). Se necesita otra fuente que si traiga este dato, o "
    "extraerlo del texto del titulo/descripcion con NLP en un sprint futuro.\n"
    "- **Scrum 28 - Analizar habilidades requeridas**: NO se puede hacer. Adzuna no "
    "expone un campo de habilidades/requisitos estructurado; la descripcion completa "
    "del puesto se descarto desde `campos_requeridos.md` (Scrum 10) por requerir NLP "
    "fuera del alcance actual.",
)

with open(SALIDA_DIR.parent / "log_eda.md", "w", encoding="utf-8") as f:
    f.write("# Evidencia de analisis exploratorio (EDA)\n\n")
    f.write("\n".join(log))

print("\nListo. Graficas y log en:", SALIDA_DIR.parent)
