"""
analisis_modelo_final.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Actividades del anteproyecto (Sprint 9 - Interpretacion de resultados):
  44 - Analizar la importancia de variables
  45 - Analizar patrones salariales
  46 - Comparar resultados por experiencia     (parcial: usa nivel jerarquico y mencion de
                                                experiencia derivados del titulo)
  47 - Comparar resultados por ubicacion
  48 - Interpretar los resultados del modelo   (genera el texto con los numeros reales)

Requiere haber corrido antes ajuste_hiperparametros.py (usa models/modelo_final.joblib).

Uso:
  python src/models/analisis_modelo_final.py            (guarda las graficas en reports/figures)
  python src/models/analisis_modelo_final.py --mostrar  (ademas las abre al terminar, en Windows)

Salida: reports/figures/06_importancia_variables.png
        reports/figures/07_patrones_salariales.png
        reports/figures/08_error_por_ciudad.png
        reports/log_analisis_modelo_final.md
"""

import json
import os
import sys

import joblib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "features"))
from variables_derivadas import (agregar_variables, CATEGORICAS_ORIGINALES, CATEGORICAS_DERIVADAS,
                                 BINARIAS_DERIVADAS, NUMERICAS_DERIVADAS, EXTERNAS)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score

from utils_datos import cargar_train_test, DATA_DIR, MODELS_DIR, REPORTS_DIR

MOSTRAR = "--mostrar" in sys.argv
FIG_DIR = REPORTS_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
VERDE, VERDE_CLARO, ROJO = "#2F5233", "#8BA888", "#C0392B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
figuras = []

modelo = joblib.load(MODELS_DIR / "modelo_final.joblib")
info = json.loads((MODELS_DIR / "modelo_final_info.json").read_text(encoding="utf-8"))
X_train, y_train, X_test, y_test = cargar_train_test()
X_all = pd.concat([X_train, X_test], ignore_index=True)
y_all = pd.concat([y_train, y_test], ignore_index=True)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

PREFIJOS = {"industria_": "Industria", "ubicacion_estado_": "Estado", "tipo_empleo_": "Tipo de empleo",
            "nivel_jerarquico_": "Nivel jerarquico", "area_funcional_": "Area funcional"}
NOMBRES = {"menciona_experiencia": "Menciona experiencia", "es_temporal": "Es temporal",
           "menciona_comisiones": "Menciona comisiones", "requiere_titulo_profesional": "Titulo profesional",
           "n_vacantes_empresa": "Vacantes de la empresa", "dias_publicada": "Dias publicada",
           "palabras_titulo": "Palabras del titulo", "ingreso_ref_enoe": "Ingreso ref. ENOE"}


def variable_de(col):
    for p, nombre in PREFIJOS.items():
        if col.startswith(p):
            return nombre
    return NOMBRES.get(col, col)


# ---------------------------------------------------------------------------
# Scrum 44 - Importancia de variables
# ---------------------------------------------------------------------------
imp = pd.Series(modelo.feature_importances_, index=X_train.columns)
imp_var = imp.groupby(variable_de).sum().sort_values(ascending=False)
top_cols = imp.sort_values(ascending=False).head(8)

perm = permutation_importance(modelo, X_test, y_test, n_repeats=30, random_state=42,
                              scoring="neg_mean_absolute_error")
perm_s = pd.Series(perm.importances_mean, index=X_train.columns).sort_values(ascending=False).head(5)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
imp_var.sort_values().plot.barh(ax=axes[0], color=VERDE)
axes[0].set_title("Importancia por variable"); axes[0].set_xlabel("Proporcion de la importancia total")
top_cols.sort_values().rename(lambda c: c.replace("industria_", "ind: ").replace("tipo_empleo_", "tipo: ")
                              .replace("ubicacion_estado_", "estado: ").replace("nivel_jerarquico_", "nivel: ")
                              .replace("area_funcional_", "area: ")).plot.barh(ax=axes[1], color=VERDE_CLARO)
axes[1].set_title("Top 8 columnas"); axes[1].set_xlabel("Importancia")
fig.suptitle(f"Importancia de variables - modelo final: {info['modelo']}", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "06_importancia_variables.png", dpi=150); plt.close(fig)
figuras.append(FIG_DIR / "06_importancia_variables.png")

tabla_var = "\n".join(f"- {v}: {p:.1%}" for v, p in imp_var.items())
tabla_top = "\n".join(f"- `{c}`: {v:.1%}" for c, v in top_cols.items())
tabla_perm = "\n".join(f"- `{c}`: {v:,.0f} MXN de aumento en el error al barajarla" for c, v in perm_s.items())

# ---------------------------------------------------------------------------
# Scrum 45 - Patrones salariales (sobre el dataset limpio, con empresa)
# ---------------------------------------------------------------------------
df = agregar_variables(pd.read_csv(DATA_DIR / "dataset_limpio_adzuna.csv"))
s = df[df["tiene_salario_publicado"]].copy()
s["es_superprof"] = s["empresa"].str.strip().str.lower() == "superprof"
por_ind = s.groupby("industria")["salario_promedio"].agg(["count", "median"]).sort_values("count", ascending=False)
tabla_ind = "\n".join(
    f"- {i}: {int(r['count'])} vacantes, mediana ${r['median']:,.0f}" + (" (muestra muy chica)" if r["count"] < 5 else "")
    for i, r in por_ind.iterrows())
n_sp = int(s["es_superprof"].sum())
med_sp = s.loc[s["es_superprof"], "salario_promedio"].median()
med_resto = s.loc[~s["es_superprof"], "salario_promedio"].median()
edu = s[s["industria"] == "Empleos en educación"]
edu_todo_sp = len(edu) > 0 and bool(edu["es_superprof"].all())

fig, ax = plt.subplots(figsize=(6.5, 4.5))
bp = ax.boxplot([s.loc[~s["es_superprof"], "salario_promedio"], s.loc[s["es_superprof"], "salario_promedio"]],
                tick_labels=[f"Otras empresas ({len(s) - n_sp})", f"SuperProf ({n_sp})"], patch_artist=True)
for p, c in zip(bp["boxes"], (VERDE_CLARO, ROJO)):
    p.set_facecolor(c)
ax.set_ylabel("Salario promedio anual (MXN)"); ax.set_title("Salarios: SuperProf vs. el resto", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "07_patrones_salariales.png", dpi=150); plt.close(fig)
figuras.append(FIG_DIR / "07_patrones_salariales.png")

# ---------------------------------------------------------------------------
# Scrum 47 - Resultados por ubicacion (predicciones fuera de muestra, todos los estados)
# ---------------------------------------------------------------------------
pred_oof = cross_val_predict(clone(modelo), X_all, y_all, cv=kf)
cols_estado = [c for c in X_all.columns if c.startswith("ubicacion_estado_")]
estado = X_all[cols_estado].idxmax(axis=1).str.replace("ubicacion_estado_", "", regex=False).values
filas_c = []
for c in sorted(set(estado)):
    m = estado == c
    filas_c.append((c, int(m.sum()), mean_absolute_error(y_all[m], pred_oof[m]), y_all[m].median()))
filas_c.sort(key=lambda r: r[2])
mae_global = mean_absolute_error(y_all, pred_oof)
fig, ax = plt.subplots(figsize=(8, 7.5))
ax.barh([f"{c} (n={n})" for c, n, _, _ in filas_c], [e for _, _, e, _ in filas_c],
        color=[ROJO if c == "Guerrero" else VERDE_CLARO for c, _, _, _ in filas_c])
ax.axvline(mae_global, color=VERDE, linestyle="--", linewidth=1.2, label=f"MAE global ${mae_global:,.0f}")
ax.set_xlabel("MAE (MXN)"); ax.set_title("Error del modelo por estado (Guerrero en rojo)", fontweight="bold")
ax.tick_params(axis="y", labelsize=7.5); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "08_error_por_ciudad.png", dpi=150); plt.close(fig)
figuras.append(FIG_DIR / "08_error_por_ciudad.png")
rango_gro = [i for i, f in enumerate(filas_c) if f[0] == "Guerrero"]
pos_gro = rango_gro[0] + 1 if rango_gro else None
gro_f = filas_c[rango_gro[0]] if rango_gro else None
tabla_ciudad = (
    f"- Error global (todas las vacantes): MAE ${mae_global:,.0f}.\n"
    + (f"- **Guerrero**: {gro_f[1]} vacantes, MAE ${gro_f[2]:,.0f}, salario mediano ${gro_f[3]:,.0f}; lugar {pos_gro} de "
       f"{len(filas_c)} estados ordenados de menor a mayor error.\n" if gro_f else "")
    + f"- Estados con menor error: " + ", ".join(f"{c} (${e:,.0f})" for c, _, e, _ in filas_c[:3]) + ".\n"
    + f"- Estados con mayor error: " + ", ".join(f"{c} (${e:,.0f})" for c, _, e, _ in filas_c[-3:]) + "."
)

# ---------------------------------------------------------------------------
# Scrum 46 - Comparar resultados por experiencia (parcial)
# ---------------------------------------------------------------------------
# Adzuna no entrega anios de experiencia. Se usan las variables derivadas que la
# aproximan: nivel_jerarquico y menciona_experiencia. Analisis "que pasaria si":
# a cada una de las vacantes con salario se le asigna cada nivel (o se activa/desactiva
# la mencion de experiencia), dejando todo lo demas igual, y se promedia la prediccion.
prep = joblib.load(MODELS_DIR / "preprocesador.joblib")
cols_prep = prep["cols_numericas"] + prep["cols_categoricas"]


def prediccion_promedio(datos):
    Xt = pd.DataFrame(prep["transformador"].transform(datos[cols_prep]), columns=X_train.columns)
    return float(modelo.predict(Xt).mean())


ORDEN_NIVEL = ["Base", "Tecnico", "Supervision", "Gerencial", "Profesional"]
pred_nivel = {n: prediccion_promedio(s.assign(nivel_jerarquico=n)) for n in ORDEN_NIVEL}
pred_exp = {e: prediccion_promedio(s.assign(menciona_experiencia=v))
            for e, v in (("No menciona experiencia", 0), ("Pide experiencia", 1))}
n_por_nivel = s["nivel_jerarquico"].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [2.2, 1]})
axes[0].bar([f"{n}\n(n={n_por_nivel.get(n, 0)})" for n in ORDEN_NIVEL], list(pred_nivel.values()), color=VERDE)
axes[0].set_title("Si todas las vacantes tuvieran este nivel"); axes[0].set_ylabel("Salario predicho promedio (MXN)")
axes[1].bar(list(pred_exp.keys()), list(pred_exp.values()), color=[VERDE_CLARO, VERDE])
axes[1].set_title("Mención de experiencia")
fig.suptitle(f"Predicción del modelo final según nivel / experiencia", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "13_prediccion_por_experiencia.png", dpi=150); plt.close(fig)
figuras.append(FIG_DIR / "13_prediccion_por_experiencia.png")

base_nivel = pred_nivel["Base"]
tabla_nivel = "\n".join(
    f"- {n} (n={n_por_nivel.get(n, 0)} vacantes reales): ${p:,.0f} ({(p / base_nivel - 1):+.0%} vs. Base)"
    for n, p in pred_nivel.items())
efecto_exp = pred_exp["Pide experiencia"] - pred_exp["No menciona experiencia"]

# ---------------------------------------------------------------------------
# Verificacion para la interpretacion: ¿cambia el modelo sin SuperProf?
# ---------------------------------------------------------------------------
def cv_resultado(datos):
    X = pd.concat([pd.get_dummies(datos[CATEGORICAS_ORIGINALES + CATEGORICAS_DERIVADAS]),
                   datos[BINARIAS_DERIVADAS + NUMERICAS_DERIVADAS + EXTERNAS]], axis=1).astype(float)
    y = datos["salario_promedio"]
    mae = -cross_val_score(clone(modelo), X, y, cv=kf, scoring="neg_mean_absolute_error").mean()
    r2 = cross_val_score(clone(modelo), X, y, cv=kf, scoring="r2").mean()
    return len(datos), mae, r2

n1, mae1, r21 = cv_resultado(s)
n2, mae2, r22 = cv_resultado(s[~s["es_superprof"]])

# ---------------------------------------------------------------------------
# Scrum 48 - Interpretacion (con los numeros calculados arriba)
# ---------------------------------------------------------------------------
var_top = imp_var.index[0]
texto = f"""# Evidencia: analisis del modelo final (Scrums 44-48)

Modelo final: **{info['modelo']}** con {info['hiperparametros']} (ver `log_ajuste_hiperparametros.md`).

## Scrum 44 - Importancia de variables
Por variable (suma de sus categorias):
{tabla_var}

Top 8 categorias individuales:
{tabla_top}

Verificacion con importancia por permutacion (conjunto de prueba, 30 repeticiones):
{tabla_perm}

Grafica: `figures/06_importancia_variables.png`. La variable con mas peso es **{var_top}**.

## Scrum 45 - Patrones salariales
Salario mediano por industria (solo vacantes con salario):
{tabla_ind}

- Vacantes de SuperProf con salario: {n_sp} de {len(s)}; mediana ${med_sp:,.0f} frente a ${med_resto:,.0f} del resto.
- {"TODAS las vacantes de la industria educacion con salario son de SuperProf (una sola empresa)." if edu_todo_sp else "No todas las vacantes de educacion son de SuperProf."}
Grafica: `figures/07_patrones_salariales.png`.

## Scrum 46 - Comparar resultados por experiencia
**Parcial.** Adzuna no entrega `experiencia_requerida_anios` (0% de cobertura), asi que se usan las dos
variables derivadas que la aproximan. Analisis "que pasaria si": a las {len(s)} vacantes con salario se les
asigna cada valor, dejando todo lo demas igual, y se promedia la prediccion del modelo final.

Salario predicho promedio segun el nivel jerarquico:
{tabla_nivel}

Segun la mencion de experiencia en el titulo: ${pred_exp['No menciona experiencia']:,.0f} sin mencion vs
${pred_exp['Pide experiencia']:,.0f} con mencion (diferencia de ${efecto_exp:+,.0f}). Solo
{int(s['menciona_experiencia'].sum())} vacantes reales con salario piden experiencia, asi que este efecto es poco confiable.

Grafica: `figures/13_prediccion_por_experiencia.png`.

## Scrum 47 - Resultados por ubicacion
Error del modelo por estado, con predicciones fuera de muestra (validacion cruzada, {len(X_all)} registros):
{tabla_ciudad}

Grafica: `figures/08_error_por_ciudad.png`. Con unas 50 vacantes por estado (mas en Guerrero), el error por estado tiene un margen amplio; las diferencias pequenas entre estados no son concluyentes.

## Scrum 48 - Interpretacion de los resultados
1. El modelo se apoya sobre todo en **{var_top}** ({imp_var.iloc[0]:.0%} de la importancia).
2. **Cuidado con la industria de educacion:** {"todas esas vacantes son de una sola empresa (SuperProf)" if edu_todo_sp else "estas vacantes se concentran en pocas empresas"}, con salarios anuales muy por encima del resto. Es posible que el modelo este aprendiendo "es SuperProf" y no "educacion paga mas", y que esos salarios sean tarifas por hora anualizadas por Adzuna. Esto debe verificarse antes de sacar conclusiones.
3. Comprobacion: validacion cruzada con todas las vacantes (n={n1}): MAE ${mae1:,.0f}, R2 {r21:.2f}; sin SuperProf (n={n2}): MAE ${mae2:,.0f}, R2 {r22:.2f}. {"El R2 cae al quitar SuperProf, lo que indica que buena parte del poder predictivo viene de esa sola empresa." if r22 < r21 - 0.05 else "El desempeno no cambia mucho al quitar SuperProf."}
4. Variables: ademas de las 3 de Adzuna (industria, estado, tipo de empleo) el modelo usa {len(CATEGORICAS_DERIVADAS) + len(BINARIAS_DERIVADAS) + len(NUMERICAS_DERIVADAS)} variables derivadas del titulo, la empresa y las fechas (nivel jerarquico, area funcional, menciones de experiencia/temporalidad/comisiones, titulo profesional, vacantes por empresa, dias publicada y palabras del titulo) y 1 variable externa de la ENOE/INEGI (`ingreso_ref_enoe`, ingreso mediano del grupo de ocupacion en Guerrero; ver `log_enoe.md`).
5. Limitaciones: unas 50 vacantes por estado (mas en Guerrero) extraidas en una sola fecha por lote; el nivel jerarquico y el area se infieren por palabras clave del titulo (no son un campo oficial de la vacante); Adzuna sigue sin entregar experiencia en anios ni escolaridad; los salarios pueden ser estimaciones de la plataforma.
"""
(REPORTS_DIR / "log_analisis_modelo_final.md").write_text(texto, encoding="utf-8")
print(texto)

if MOSTRAR and hasattr(os, "startfile"):
    for f in figuras:
        os.startfile(str(f))
