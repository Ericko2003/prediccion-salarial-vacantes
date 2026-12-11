"""
eda_salarios.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Actividades del anteproyecto (Sprint 6 - Analisis exploratorio):
  26 - Analizar la distribucion salarial
  27 - Analizar salarios por experiencia     (parcial: Adzuna no entrega anios de experiencia;
                                              se usa lo que menciona el titulo y el nivel jerarquico)
  28 - Analizar salarios por ubicacion
  29 - Analizar salarios por industria
  30 - Analizar habilidades requeridas      (parcial: Adzuna no entrega un campo de habilidades;
                                              se usan los requisitos que menciona el titulo)
  31 - Generar visualizaciones exploratorias

Entrada:  data/processed/dataset_limpio_adzuna.csv
Salida:   reports/figures/01_distribucion_salarial.png
          reports/figures/02_salario_por_ciudad.png
          reports/figures/03_salario_por_industria.png
          reports/figures/04_salario_por_tipo_empleo.png
          reports/figures/09_salario_por_experiencia.png
          reports/figures/10_salario_por_area.png
          reports/figures/11_requisitos_titulo.png
          reports/log_eda.md
"""

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

from variables_derivadas import agregar_variables, normalizar, PATRON_PROFESIONAL

ROOT = Path(__file__).resolve().parents[2]  # carpeta raiz del proyecto
ENTRADA = ROOT / "data" / "processed" / "dataset_limpio_adzuna.csv"
SALIDA_DIR = ROOT / "reports" / "figures"
SALIDA_DIR.mkdir(parents=True, exist_ok=True)

COLOR_PRINCIPAL = "#2F5233"
COLOR_SECUNDARIO = "#8BA888"
COLOR_ACENTO = "#C0392B"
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


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(SALIDA_DIR / nombre, dpi=150)
    plt.close(fig)


def resumen_por(col, orden=None):
    r = df_sal.groupby(col)["salario_promedio"].agg(["count", "mean", "median"])
    if orden is not None:
        r = r.reindex([o for o in orden if o in r.index])
    return r


def kruskal(col, datos=None, min_n=5):
    """Prueba de Kruskal-Wallis (diferencia de salarios entre grupos) y tamano de efecto epsilon^2."""
    datos = df_sal if datos is None else datos
    grupos = [g["salario_promedio"].values for _, g in datos.groupby(col) if len(g) >= min_n]
    if len(grupos) < 2:
        return "prueba no aplicable (menos de 2 grupos con 5+ vacantes)"
    h, p = stats.kruskal(*grupos)
    eps2 = h / (sum(len(g) for g in grupos) - 1)
    efecto = "efecto grande" if eps2 >= 0.26 else "efecto moderado" if eps2 >= 0.08 else "efecto pequeno"
    p_txt = "< 0.001" if p < 0.001 else f"{p:.3f}"
    return (f"Kruskal-Wallis H = {h:.1f}, p = {p_txt}, epsilon^2 = {eps2:.2f} ({efecto}) -> "
            f"{'diferencias significativas' if p < 0.05 else 'sin diferencias significativas'} (grupos con {min_n}+ vacantes)")


def tabla_md(r):
    return "\n".join(
        f"- {i}: {int(x['count'])} vacantes, media ${x['mean']:,.0f}, mediana ${x['median']:,.0f}"
        + (" (muestra muy chica)" if x["count"] < 5 else "")
        for i, x in r.iterrows()
    )


df = agregar_variables(pd.read_csv(ENTRADA))
df_sal = df[df["tiene_salario_publicado"]].copy()

registrar(
    "0. Dataset usado",
    f"Se usan los {len(df_sal)} registros con salario publicado (de {len(df)} totales), "
    f"salida de `limpieza_dataset.py` (Scrums 14-19), con las variables derivadas de "
    f"`variables_derivadas.py` (Scrum 20).",
)

# ---------------------------------------------------------------------------
# Scrum 26 - Analizar la distribucion salarial
# ---------------------------------------------------------------------------
mediana = df_sal["salario_promedio"].median()
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(df_sal["salario_promedio"], bins=20, color=COLOR_PRINCIPAL, edgecolor="white")
ax.set_title("Distribución del salario promedio anual (vacantes Guerrero)")
ax.set_xlabel("Salario promedio (MXN)")
ax.set_ylabel("Número de vacantes")
ax.axvline(mediana, color=COLOR_ACENTO, linestyle="--", linewidth=1.5, label=f"Mediana: ${mediana:,.0f}")
ax.legend()
guardar(fig, "01_distribucion_salarial.png")

q1, q3 = df_sal["salario_promedio"].quantile([0.25, 0.75])
registrar(
    "Scrum 26 - Analizar la distribucion salarial",
    f"- Media: ${df_sal['salario_promedio'].mean():,.0f} MXN/anio.\n"
    f"- Mediana: ${mediana:,.0f} MXN/anio.\n"
    f"- Rango intercuartil: ${q1:,.0f} - ${q3:,.0f} (la mitad central de las vacantes).\n"
    f"- Minimo: ${df_sal['salario_promedio'].min():,.0f}, Maximo: ${df_sal['salario_promedio'].max():,.0f}.\n"
    f"- La media esta por encima de la mediana -> distribucion sesgada a la derecha "
    f"(hay vacantes con salarios muy altos que jalan el promedio hacia arriba). Esto "
    f"justifica crear `log_salario` (Scrum 23).\n"
    f"- Grafica: `figures/01_distribucion_salarial.png`.",
)

# ---------------------------------------------------------------------------
# Scrum 27 - Analizar salarios por experiencia (parcial)
# ---------------------------------------------------------------------------
ORDEN_NIVEL = ["Base", "Tecnico", "Supervision", "Gerencial", "Profesional"]
r_nivel = resumen_por("nivel_jerarquico", ORDEN_NIVEL)
r_exp = resumen_por("menciona_experiencia").rename(index={0: "No menciona experiencia", 1: "Pide experiencia"})

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [2.2, 1]})
datos = [df_sal.loc[df_sal["nivel_jerarquico"] == n, "salario_promedio"] for n in r_nivel.index]
bp = axes[0].boxplot(datos, tick_labels=[f"{n}\n(n={len(d)})" for n, d in zip(r_nivel.index, datos)],
                     patch_artist=True)
for p in bp["boxes"]:
    p.set_facecolor(COLOR_SECUNDARIO)
axes[0].set_title("Por nivel jerárquico del puesto")
axes[0].set_ylabel("Salario promedio (MXN)")
axes[1].bar([f"{i}\n(n={int(x['count'])})" for i, x in r_exp.iterrows()], r_exp["median"],
            color=[COLOR_SECUNDARIO, COLOR_PRINCIPAL])
axes[1].set_title("Mención de experiencia")
axes[1].set_ylabel("Salario mediano (MXN)")
fig.suptitle("Salario y experiencia / nivel del puesto", fontweight="bold")
guardar(fig, "09_salario_por_experiencia.png")

registrar(
    "Scrum 27 - Analizar salarios por experiencia (parcial)",
    f"Adzuna no entrega `experiencia_requerida_anios` (0% de cobertura, Scrum 16-17), asi que "
    f"no se puede analizar por anios de experiencia. Se usan dos aproximaciones derivadas del "
    f"titulo del puesto (Scrum 20):\n\n"
    f"**Nivel jerarquico del puesto** (aproxima la experiencia/seniority que exige el puesto):\n"
    f"{tabla_md(r_nivel)}\n\n"
    f"Prueba: {kruskal('nivel_jerarquico')}.\n\n"
    f"**Mencion explicita de experiencia en el titulo:**\n{tabla_md(r_exp)}\n\n"
    f"Lectura: el nivel con mayor salario mediano es {r_nivel['median'].idxmax()} "
    f"(${r_nivel['median'].max():,.0f}) y el de menor, {r_nivel['median'].idxmin()} (${r_nivel['median'].min():,.0f}). "
    f"{int(df_sal['menciona_experiencia'].sum())} vacantes con salario piden experiencia en el titulo"
    f"{' (muestra chica, comparacion indicativa)' if df_sal['menciona_experiencia'].sum() < 30 else ''}. "
    f"El analisis de la experiencia mencionada en la descripcion del puesto esta en el Scrum 30.\n"
    f"Grafica: `figures/09_salario_por_experiencia.png`.",
)

# ---------------------------------------------------------------------------
# Scrum 28 - Analizar salarios por ubicacion
# ---------------------------------------------------------------------------
r_estado = resumen_por("ubicacion_estado").sort_values("median")
gro_sal = df_sal[df_sal["ubicacion_estado"] == "Guerrero"]
r_ciudad = gro_sal.groupby("ubicacion_ciudad")["salario_promedio"].agg(["count", "mean", "median"])
r_ciudad = r_ciudad[r_ciudad["count"] >= 5].sort_values("count", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 7), gridspec_kw={"width_ratios": [1.4, 1]})
axes[0].barh([f"{e} (n={int(r['count'])})" for e, r in r_estado.iterrows()], r_estado["median"],
             color=[COLOR_ACENTO if e == "Guerrero" else COLOR_SECUNDARIO for e in r_estado.index])
axes[0].axvline(mediana, color=COLOR_PRINCIPAL, linestyle="--", linewidth=1.2, label="Mediana nacional")
axes[0].set_title("Salario mediano por estado (Guerrero en rojo)"); axes[0].set_xlabel("MXN anuales")
axes[0].tick_params(axis="y", labelsize=7.5); axes[0].legend(fontsize=8)
datos = [gro_sal.loc[gro_sal["ubicacion_ciudad"] == c, "salario_promedio"] for c in r_ciudad.index]
bp = axes[1].boxplot(datos, tick_labels=[f"{c[:14]}\n(n={len(d)})" for c, d in zip(r_ciudad.index, datos)],
                     patch_artist=True)
for p in bp["boxes"]:
    p.set_facecolor(COLOR_SECUNDARIO)
axes[1].set_title("Ciudades de Guerrero"); axes[1].set_ylabel("Salario anual (MXN)")
axes[1].tick_params(axis="x", labelsize=8)
guardar(fig, "02_salario_por_ciudad.png")

grupos_est = [g["salario_promedio"].values for _, g in df_sal.groupby("ubicacion_estado")]
p_est = stats.kruskal(*grupos_est).pvalue
grupos_cd = [g["salario_promedio"].values for _, g in gro_sal.groupby("ubicacion_ciudad") if len(g) >= 5]
p_cd = stats.kruskal(*grupos_cd).pvalue if len(grupos_cd) > 1 else float("nan")
pos_gro = list(r_estado.index).index("Guerrero") + 1 if "Guerrero" in r_estado.index else None
registrar(
    "Scrum 28 - Analizar salarios por ubicacion",
    f"**Por estado** ({len(r_estado)} estados, de menor a mayor mediana):\n{tabla_md(r_estado)}\n\n"
    f"- Prueba de Kruskal-Wallis entre estados: p = {p_est:.4f} -> "
    f"{'las diferencias salariales entre estados son estadisticamente significativas' if p_est < 0.05 else 'no hay diferencias significativas entre estados'}.\n"
    f"- **Guerrero** ocupa el lugar {pos_gro} de {len(r_estado)} (de menor a mayor mediana), con una mediana de "
    f"${gro_sal['salario_promedio'].median():,.0f} frente a ${mediana:,.0f} nacional.\n\n"
    f"**Ciudades de Guerrero** (5+ vacantes):\n{tabla_md(r_ciudad)}\n\n"
    f"- Kruskal-Wallis entre ciudades de Guerrero: p = {p_cd:.4f}.\n"
    f"Grafica: `figures/02_salario_por_ciudad.png`. La comparacion entre estados con la ENOE esta en `log_enoe.md`.",
)

# ---------------------------------------------------------------------------
# Scrum 29 - Analizar salarios por industria
# ---------------------------------------------------------------------------
r_ind = resumen_por("industria").sort_values("count", ascending=False)
top = r_ind.head(8).sort_values("median")
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.barh([f"{i} (n={int(x['count'])})" for i, x in top.iterrows()], top["median"], color=COLOR_PRINCIPAL)
ax.set_title("Salario mediano por industria")
ax.set_xlabel("Salario promedio mediano (MXN)")
guardar(fig, "03_salario_por_industria.png")

registrar(
    "Scrum 29 - Analizar salarios por industria",
    f"{tabla_md(r_ind)}\n\nPrueba: {kruskal('industria')}.\n\n"
    f"Grafica: `figures/03_salario_por_industria.png`. Industria con mayor mediana (5+ vacantes): "
    f"{r_ind[r_ind['count'] >= 5]['median'].idxmax()} (${r_ind[r_ind['count'] >= 5]['median'].max():,.0f}). "
    f"'No especificado' es la categoria que Adzuna deja sin clasificar ({int(r_ind.loc['No especificado', 'count']) if 'No especificado' in r_ind.index else 0} vacantes). "
    f"Las vacantes de educacion de SuperProf (Guerrero) tienen salarios atipicamente altos (ver Scrum 45 y `log_enoe.md`).",
)

# ---------------------------------------------------------------------------
# Scrum 30 - Analizar habilidades requeridas (parcial)
# ---------------------------------------------------------------------------
REQUISITOS = {
    "Experiencia previa": r"experiencia",
    "Licenciatura / carrera profesional": r"(?:licenciatura|titulad|ingenier|carrera profesional|" + PATRON_PROFESIONAL[5:],
    "Bachillerato / preparatoria": r"(?:bachillerato|preparatoria|\bprepa\b|medio superior)",
    "Idioma ingles": r"ingl.s",
    "Licencia de manejo": r"licencia",
    "Computacion / paqueteria office": r"(?:excel|office|paqueter.a|computaci.n|\bsap\b)",
    "Especialidad tecnica": r"(?:t.cnico|especialista|especialidad|certificaci.n)",
    "Disponibilidad (viajar/turnos)": r"(?:viajar|for.neo|turno|rotativo|disponibilidad de horario)",
    "Ventas / trato con clientes": r"(?:venta|vendedor|cliente|comercial|promotor)",
}
# El analisis usa titulo + descripcion del puesto. La descripcion solo existe en la extraccion nacional
# (la API entrega un fragmento de ~500 caracteres), asi que se analizan las vacantes que la tienen.
tiene_desc = df_sal["descripcion"].fillna("").str.len() > 50 if "descripcion" in df_sal else pd.Series(False, index=df_sal.index)
base_req = df_sal[tiene_desc] if tiene_desc.sum() >= 100 else df_sal
textos = (base_req["titulo_puesto"].fillna("") + " " + base_req.get("descripcion", pd.Series("", index=base_req.index)).fillna("")).map(normalizar)
mediana_req = base_req["salario_promedio"].median()
filas_req = []
for req, patron in REQUISITOS.items():
    m = textos.str.contains(patron, regex=True, flags=re.IGNORECASE)
    con, sin = base_req.loc[m, "salario_promedio"], base_req.loc[~m, "salario_promedio"]
    p_mw = stats.mannwhitneyu(con, sin).pvalue if len(con) >= 5 and len(sin) >= 5 else float("nan")
    filas_req.append({"requisito": req, "vacantes": int(m.sum()), "pct": m.mean(),
                      "mediana_con": con.median() if len(con) else float("nan"), "mediana_sin": sin.median(),
                      "p_mw": p_mw})
req_df = pd.DataFrame(filas_req).sort_values("vacantes")
req_df.round(4).to_csv(SALIDA_DIR.parent / "requisitos_salario.csv", index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
axes[0].barh(req_df["requisito"], req_df["vacantes"], color=COLOR_SECUNDARIO)
axes[0].set_title("Vacantes que lo mencionan")
axes[0].set_xlabel("Número de vacantes")
axes[1].barh(req_df["requisito"], req_df["mediana_con"], color=COLOR_PRINCIPAL)
axes[1].axvline(mediana_req, color=COLOR_ACENTO, linestyle="--", linewidth=1.2, label="Mediana general")
axes[1].set_title("Salario mediano cuando se menciona")
axes[1].set_xlabel("MXN anuales")
axes[1].legend(loc="lower right")
fig.suptitle(f"Requisitos / habilidades en título y descripción ({len(base_req)} vacantes)", fontweight="bold")
guardar(fig, "11_requisitos_titulo.png")


def _p(p):
    return "n/a" if pd.isna(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")


tabla_req = "| Requisito | Vacantes | % | Mediana si se pide | Mediana si no | p (Mann-Whitney) |\n|---|---|---|---|---|---|\n" + "\n".join(
    f"| {r.requisito} | {r.vacantes} | {r.pct:.0%} | ${r.mediana_con:,.0f} | ${r.mediana_sin:,.0f} | {_p(r.p_mw)}"
    f"{' *' if r.p_mw < 0.05 else ''} |"
    for r in req_df.sort_values("vacantes", ascending=False).itertuples()
)
sig = req_df[req_df["p_mw"] < 0.05]
premia = sig[sig["mediana_con"] > sig["mediana_sin"]]["requisito"].tolist()
castiga = sig[sig["mediana_con"] < sig["mediana_sin"]]["requisito"].tolist()
registrar(
    "Scrum 30 - Analizar habilidades requeridas",
    f"Adzuna no entrega un campo estructurado de habilidades. La extraccion nacional si incluye un fragmento de la "
    f"descripcion del puesto (~500 caracteres), por lo que se buscaron requisitos y habilidades con palabras clave en "
    f"el **titulo y la descripcion** de las {len(base_req)} vacantes con salario que la tienen. La prueba de "
    f"Mann-Whitney compara el salario de las vacantes que piden cada requisito con las que no (* = p < 0.05).\n\n"
    f"{tabla_req}\n\n"
    f"Lectura: se asocian con salarios **mayores**: {', '.join(premia) if premia else 'ninguno de forma significativa'}; "
    f"con salarios **menores**: {', '.join(castiga) if castiga else 'ninguno de forma significativa'}. "
    f"Limitaciones: la descripcion esta truncada, por lo que un requisito no mencionado puede existir en el anuncio "
    f"completo; la deteccion por palabras clave no distingue requisitos obligatorios de deseables. Un analisis "
    f"mas fino requiere la descripcion completa y tecnicas de NLP (trabajo futuro).\n"
    f"Tabla: `reports/requisitos_salario.csv`. Grafica: `figures/11_requisitos_titulo.png`.",
)

# ---------------------------------------------------------------------------
# Scrum 31 - Generar visualizaciones exploratorias
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4.5))
r_tipo = resumen_por("tipo_empleo")
datos = [df_sal.loc[df_sal["tipo_empleo"] == t, "salario_promedio"] for t in r_tipo.index]
bp = ax.boxplot(datos, tick_labels=[f"{t}\n(n={len(d)})" for t, d in zip(r_tipo.index, datos)],
                patch_artist=True)
for p in bp["boxes"]:
    p.set_facecolor(COLOR_SECUNDARIO)
ax.set_title("Salario promedio por tipo de empleo")
ax.set_ylabel("Salario promedio (MXN)")
guardar(fig, "04_salario_por_tipo_empleo.png")

r_area = resumen_por("area_funcional").sort_values("median")
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.barh([f"{i} (n={int(x['count'])})" for i, x in r_area.iterrows()], r_area["median"], color=COLOR_PRINCIPAL)
ax.axvline(mediana, color=COLOR_ACENTO, linestyle="--", linewidth=1.2, label="Mediana general")
ax.set_title("Salario mediano por área funcional del puesto")
ax.set_xlabel("Salario promedio mediano (MXN)")
ax.legend(loc="lower right")
guardar(fig, "10_salario_por_area.png")

registrar(
    "Scrum 31 - Generar visualizaciones exploratorias",
    "Graficas generadas en `reports/figures/`:\n"
    "- `01_distribucion_salarial.png`: histograma del salario (Scrum 26).\n"
    "- `02_salario_por_ciudad.png`: salario por ciudad (Scrum 28).\n"
    "- `03_salario_por_industria.png`: salario mediano por industria (Scrum 29).\n"
    "- `04_salario_por_tipo_empleo.png`: salario por tipo de empleo.\n"
    "- `09_salario_por_experiencia.png`: salario por nivel jerarquico y mencion de experiencia (Scrum 27).\n"
    "- `10_salario_por_area.png`: salario mediano por area funcional.\n"
    "- `11_requisitos_titulo.png`: requisitos mencionados en el titulo y su salario (Scrum 30).\n\n"
    f"**Salario por tipo de empleo:**\n{tabla_md(r_tipo)}\n\n"
    f"Prueba (tipo de empleo): {kruskal('tipo_empleo')}.\n\n"
    f"**Salario por area funcional:**\n{tabla_md(r_area.sort_values('count', ascending=False))}\n\n"
    f"Prueba (area funcional): {kruskal('area_funcional')}.",
)

with open(SALIDA_DIR.parent / "log_eda.md", "w", encoding="utf-8") as f:
    f.write("# Evidencia de analisis exploratorio (Scrums 26-31)\n\n")
    f.write("\n".join(log))

print("\nListo. Graficas y log en:", SALIDA_DIR.parent)
