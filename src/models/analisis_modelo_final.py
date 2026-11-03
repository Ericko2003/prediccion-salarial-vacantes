"""
analisis_modelo_final.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Cubre las actividades de Jira:
  44 - Analizar la importancia de variables
  45 - Analizar patrones salariales
  47 - Comparar resultados por ubicacion
  48 - Interpretar los resultados del modelo   (genera el texto con los numeros reales)
NO cubre:
  46 - Comparar resultados por experiencia -> bloqueado: Adzuna no entrega experiencia.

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

PREFIJOS = {"industria_": "Industria", "ubicacion_ciudad_": "Ciudad", "tipo_empleo_": "Tipo de empleo"}


def variable_de(col):
    for p, nombre in PREFIJOS.items():
        if col.startswith(p):
            return nombre
    return col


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
                              .replace("ubicacion_ciudad_", "ciudad: ")).plot.barh(ax=axes[1], color=VERDE_CLARO)
axes[1].set_title("Top 8 columnas (categorias)"); axes[1].set_xlabel("Importancia")
fig.suptitle(f"Importancia de variables - modelo final: {info['modelo']}", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "06_importancia_variables.png", dpi=150); plt.close(fig)
figuras.append(FIG_DIR / "06_importancia_variables.png")

tabla_var = "\n".join(f"- {v}: {p:.1%}" for v, p in imp_var.items())
tabla_top = "\n".join(f"- `{c}`: {v:.1%}" for c, v in top_cols.items())
tabla_perm = "\n".join(f"- `{c}`: {v:,.0f} MXN de aumento en el error al barajarla" for c, v in perm_s.items())

# ---------------------------------------------------------------------------
# Scrum 45 - Patrones salariales (sobre el dataset limpio, con empresa)
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_DIR / "dataset_limpio_adzuna.csv")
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
# Scrum 47 - Resultados por ubicacion (predicciones fuera de muestra, 113 registros)
# ---------------------------------------------------------------------------
pred_oof = cross_val_predict(clone(modelo), X_all, y_all, cv=kf)
ciudad = np.where(X_all["ubicacion_ciudad_Acapulco"] == 1, "Acapulco", "Chilpancingo")
filas_c = []
for c in ("Acapulco", "Chilpancingo"):
    m = ciudad == c
    filas_c.append((c, int(m.sum()), mean_absolute_error(y_all[m], pred_oof[m]), y_all[m].median()))
fig, ax = plt.subplots(figsize=(5.5, 4.2))
ax.bar([f"{c}\n(n={n})" for c, n, _, _ in filas_c], [e for _, _, e, _ in filas_c], color=VERDE)
ax.set_ylabel("MAE (MXN)"); ax.set_title("Error del modelo por ciudad", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "08_error_por_ciudad.png", dpi=150); plt.close(fig)
figuras.append(FIG_DIR / "08_error_por_ciudad.png")
tabla_ciudad = "\n".join(f"- {c}: {n} vacantes, MAE ${e:,.0f}, salario mediano ${med:,.0f}" for c, n, e, med in filas_c)

# ---------------------------------------------------------------------------
# Verificacion para la interpretacion: ¿cambia el modelo sin SuperProf?
# ---------------------------------------------------------------------------
def cv_resultado(datos):
    X = pd.get_dummies(datos[["industria", "ubicacion_ciudad", "tipo_empleo"]]).astype(float)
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
**Bloqueado.** Adzuna no entrega `experiencia_requerida_anios` (0% de cobertura). Pendiente hasta contar con otra fuente.

## Scrum 47 - Resultados por ubicacion
Error del modelo por ciudad, con predicciones fuera de muestra (validacion cruzada, {len(X_all)} registros):
{tabla_ciudad}

Grafica: `figures/08_error_por_ciudad.png`. La muestra de Chilpancingo es chica; la comparacion es preliminar.

## Scrum 48 - Interpretacion de los resultados
1. El modelo se apoya sobre todo en **{var_top}** ({imp_var.iloc[0]:.0%} de la importancia).
2. **Cuidado con la industria de educacion:** {"todas esas vacantes son de una sola empresa (SuperProf)" if edu_todo_sp else "estas vacantes se concentran en pocas empresas"}, con salarios anuales muy por encima del resto. Es posible que el modelo este aprendiendo "es SuperProf" y no "educacion paga mas", y que esos salarios sean tarifas por hora anualizadas por Adzuna. Esto debe verificarse antes de sacar conclusiones.
3. Comprobacion: validacion cruzada con todas las vacantes (n={n1}): MAE ${mae1:,.0f}, R2 {r21:.2f}; sin SuperProf (n={n2}): MAE ${mae2:,.0f}, R2 {r22:.2f}. {"El R2 cae al quitar SuperProf, lo que indica que buena parte del poder predictivo viene de esa sola empresa." if r22 < r21 - 0.05 else "El desempeno no cambia mucho al quitar SuperProf."}
4. Limitaciones: pocos datos, solo tres variables (Adzuna no entrega experiencia, nivel de puesto ni escolaridad) y salarios que pueden ser estimaciones de la plataforma.
"""
(REPORTS_DIR / "log_analisis_modelo_final.md").write_text(texto, encoding="utf-8")
print(texto)

if MOSTRAR and hasattr(os, "startfile"):
    for f in figuras:
        os.startfile(str(f))
