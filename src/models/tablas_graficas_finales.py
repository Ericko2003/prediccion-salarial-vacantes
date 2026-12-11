"""
tablas_graficas_finales.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Actividad del anteproyecto (Sprint 10 - Documentacion y cierre):
  52 - Elaborar tablas y graficas finales

Reune en un solo lugar los resultados para el reporte:
  - Tabla del dataset (registros, variables, division entrenamiento/prueba).
  - Tabla de variables predictoras (originales y derivadas).
  - Tabla comparativa de los 4 modelos (Random Forest y XGBoost, iniciales y ajustados),
    todos medidos igual: conjunto de prueba + validacion cruzada de 5 pliegues (todas las vacantes con salario).
  - Figura resumen de 4 paneles para el reporte / presentacion.

Requiere haber corrido todo el pipeline antes (ver ejecutar_todo.py en la raiz).
Salida: reports/tabla_resultados_finales.csv, reports/tablas_finales.md,
        reports/figures/14_resumen_final.png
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from xgboost import XGBRegressor

from utils_datos import cargar_train_test, DATA_DIR, MODELS_DIR, REPORTS_DIR

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "features"))
from variables_derivadas import (CATEGORICAS_ORIGINALES, CATEGORICAS_DERIVADAS,
                                 BINARIAS_DERIVADAS, NUMERICAS_DERIVADAS, EXTERNAS, DESCRIPCION)

VERDE, VERDE_CLARO, ROJO = "#2F5233", "#8BA888", "#C0392B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

X_train, y_train, X_test, y_test = cargar_train_test()
X_all = pd.concat([X_train, X_test], ignore_index=True)
y_all = pd.concat([y_train, y_test], ignore_index=True)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
info = json.loads((MODELS_DIR / "modelo_final_info.json").read_text(encoding="utf-8"))
modelo_final = joblib.load(MODELS_DIR / "modelo_final.joblib")
df = pd.read_csv(DATA_DIR / "dataset_limpio_adzuna.csv")

# ---------------------------------------------------------------------------
# Tabla 1 - Dataset
# ---------------------------------------------------------------------------
n_vars = len(CATEGORICAS_ORIGINALES) + len(CATEGORICAS_DERIVADAS) + len(BINARIAS_DERIVADAS) + len(NUMERICAS_DERIVADAS) + len(EXTERNAS)
tabla_dataset = f"""| Concepto | Valor |
|---|---|
| Fuentes | Adzuna API (vacantes de los 32 estados; Guerrero como estado foco) + ENOE 2026-2T, INEGI (variable externa y referencia) |
| Vacantes con salario en Guerrero | {int((df['tiene_salario_publicado'] & (df['ubicacion_estado'] == 'Guerrero')).sum())} |
| Vacantes despues de limpieza | {len(df)} |
| Vacantes con salario publicado (usadas para el modelo) | {int(df['tiene_salario_publicado'].sum())} |
| Variables predictoras | {n_vars} ({len(CATEGORICAS_ORIGINALES)} de Adzuna + {n_vars - len(CATEGORICAS_ORIGINALES) - len(EXTERNAS)} derivadas + {len(EXTERNAS)} de la ENOE) |
| Columnas despues de one-hot | {X_train.shape[1]} |
| Entrenamiento / prueba | {len(X_train)} / {len(X_test)} (80/20, random_state=42) |
| Variable objetivo | salario_promedio (MXN anuales) |
| Salario mediano | ${df['salario_promedio'].median():,.0f} |"""

# ---------------------------------------------------------------------------
# Tabla 2 - Variables predictoras
# ---------------------------------------------------------------------------
filas_var = [f"| `{c}` | Adzuna | Categorica |" for c in CATEGORICAS_ORIGINALES]
filas_var += [f"| `{c}` | Derivada | Categorica - {DESCRIPCION[c]} |" for c in CATEGORICAS_DERIVADAS]
filas_var += [f"| `{c}` | Derivada | Binaria - {DESCRIPCION[c]} |" for c in BINARIAS_DERIVADAS]
filas_var += [f"| `{c}` | Derivada | Numerica - {DESCRIPCION[c]} |" for c in NUMERICAS_DERIVADAS]
filas_var += [f"| `{c}` | ENOE (INEGI) | Numerica - {DESCRIPCION[c]} |" for c in EXTERNAS]
tabla_variables = "| Variable | Origen | Tipo y descripcion |\n|---|---|---|\n" + "\n".join(filas_var)

# ---------------------------------------------------------------------------
# Tabla 3 - Comparacion de modelos (todos medidos con el mismo procedimiento)
# ---------------------------------------------------------------------------
params_aj = {n: m["params"] for n, m in info.get("metricas", {}).items()}
configs = {
    "Random Forest (inicial)": joblib.load(MODELS_DIR / "random_forest.joblib"),
    "XGBoost (inicial)": joblib.load(MODELS_DIR / "xgboost.joblib"),
}
if "Random Forest" in params_aj:
    configs["Random Forest (ajustado)"] = RandomForestRegressor(random_state=42, **params_aj["Random Forest"])
if "XGBoost" in params_aj:
    configs["XGBoost (ajustado)"] = XGBRegressor(random_state=42, **params_aj["XGBoost"])

filas = []
for nombre, m in configs.items():
    m_fit = clone(m).fit(X_train, y_train)
    pred = m_fit.predict(X_test)
    cv = cross_validate(clone(m), X_all, y_all, cv=kf, scoring={"mae": "neg_mean_absolute_error", "r2": "r2"})
    filas.append({
        "modelo": nombre,
        "final": nombre == f"{info['modelo']} (ajustado)",
        "mae_prueba": mean_absolute_error(y_test, pred),
        "r2_prueba": r2_score(y_test, pred),
        "mae_cv": -cv["test_mae"].mean(),
        "mae_cv_std": cv["test_mae"].std(),
        "r2_cv": cv["test_r2"].mean(),
    })
res = pd.DataFrame(filas)
res.round(4).to_csv(REPORTS_DIR / "tabla_resultados_finales.csv", index=False, encoding="utf-8-sig")
mae_base = mean_absolute_error(y_test, np.full(len(y_test), y_train.median()))

tabla_modelos = "| Modelo | MAE prueba | R2 prueba | MAE validacion cruzada | R2 validacion cruzada |\n|---|---|---|---|---|\n"
tabla_modelos += "\n".join(
    f"| {'**' if r.final else ''}{r.modelo}{' (final)**' if r.final else ''} | ${r.mae_prueba:,.0f} | {r.r2_prueba:.2f} | "
    f"${r.mae_cv:,.0f} (±${r.mae_cv_std:,.0f}) | {r.r2_cv:.2f} |"
    for r in res.itertuples())
tabla_modelos += f"\n| Referencia: predecir siempre la mediana | ${mae_base:,.0f} | - | - | - |"

# ---------------------------------------------------------------------------
# Figura resumen (4 paneles)
# ---------------------------------------------------------------------------
PREFIJOS = {"industria_": "Industria", "ubicacion_estado_": "Estado", "tipo_empleo_": "Tipo de empleo",
            "nivel_jerarquico_": "Nivel jerárquico", "area_funcional_": "Área funcional"}
NOMBRES = {"menciona_experiencia": "Menciona experiencia", "es_temporal": "Es temporal",
           "menciona_comisiones": "Menciona comisiones", "requiere_titulo_profesional": "Título profesional",
           "n_vacantes_empresa": "Vacantes de la empresa", "dias_publicada": "Días publicada",
           "palabras_titulo": "Palabras del título", "ingreso_ref_enoe": "Ingreso ref. ENOE"}


def variable_de(col):
    for p, nombre in PREFIJOS.items():
        if col.startswith(p):
            return nombre
    return NOMBRES.get(col, col)


imp = pd.Series(modelo_final.feature_importances_, index=X_train.columns).groupby(variable_de).sum().sort_values()
sal = df.loc[df["tiene_salario_publicado"], "salario_promedio"]
pred_final = modelo_final.predict(X_test)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
ax = axes[0, 0]
ax.hist(sal, bins=20, color=VERDE, edgecolor="white")
ax.axvline(sal.median(), color=ROJO, linestyle="--", label=f"Mediana ${sal.median():,.0f}")
ax.set_title("1. Distribución del salario anual"); ax.set_xlabel("MXN"); ax.legend()

ax = axes[0, 1]
y_pos = np.arange(len(res))
ax.barh(y_pos, res["mae_cv"], xerr=res["mae_cv_std"], capsize=3,
        color=[VERDE if f else VERDE_CLARO for f in res["final"]])
ax.axvline(mae_base, color=ROJO, linestyle="--", linewidth=1, label="Predecir la mediana")
ax.set_yticks(y_pos, res["modelo"]); ax.invert_yaxis()
ax.set_title("2. Error (MAE) en validación cruzada"); ax.set_xlabel("MXN (menor es mejor)"); ax.legend(fontsize=8)

ax = axes[1, 0]
ax.barh(imp.index, imp.values, color=VERDE)
ax.set_title(f"3. Importancia de variables ({info['modelo']})"); ax.set_xlabel("Proporción de la importancia")

ax = axes[1, 1]
lim = max(y_test.max(), pred_final.max()) * 1.05
ax.scatter(y_test, pred_final, color=VERDE, alpha=0.8)
ax.plot([0, lim], [0, lim], color=ROJO, linestyle="--", label="Predicción perfecta")
ax.set_title("4. Real vs. predicho (prueba, modelo final)"); ax.set_xlabel("Salario real (MXN)")
ax.set_ylabel("Salario predicho (MXN)"); ax.legend()

fig.suptitle("Predicción salarial de vacantes en México (foco: Guerrero) - resumen de resultados", fontweight="bold", fontsize=13)
fig.tight_layout()
fig.savefig(REPORTS_DIR / "figures" / "14_resumen_final.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# Indice de graficas
# ---------------------------------------------------------------------------
GRAFICAS = {
    "01_distribucion_salarial.png": "Distribucion del salario (Scrum 26)",
    "02_salario_por_ciudad.png": "Salario por estado y ciudades de Guerrero (Scrum 28)",
    "03_salario_por_industria.png": "Salario mediano por industria (Scrum 29)",
    "04_salario_por_tipo_empleo.png": "Salario por tipo de empleo (Scrum 31)",
    "05_real_vs_predicho.png": "Real vs. predicho, modelos iniciales (Scrum 37)",
    "06_importancia_variables.png": "Importancia de variables, modelo final (Scrum 44)",
    "07_patrones_salariales.png": "SuperProf vs. resto de empresas (Scrum 45)",
    "08_error_por_ciudad.png": "Error del modelo por estado (Scrum 47)",
    "09_salario_por_experiencia.png": "Salario por nivel jerarquico y experiencia (Scrum 27)",
    "10_salario_por_area.png": "Salario por area funcional (Scrum 31)",
    "11_requisitos_titulo.png": "Requisitos mencionados en el titulo (Scrum 30)",
    "12_comparacion_modelos.png": "Comparacion MAE / R2 de los modelos (Scrums 38-40)",
    "13_prediccion_por_experiencia.png": "Prediccion segun nivel / experiencia (Scrum 46)",
    "14_resumen_final.png": "Resumen final de 4 paneles (Scrum 52)",
    "15_vacantes_vs_enoe.png": "Vacantes vs. ingreso ENOE en Guerrero (fuente complementaria)",
    "16_vacantes_vs_enoe_ocupacion.png": "Vacantes vs. ENOE por grupo de ocupacion",
    "17_enoe_edad_escolaridad.png": "Ingreso ENOE por edad y escolaridad (Scrums 27 y 46)",
}
faltantes = [g for g in GRAFICAS if not (REPORTS_DIR / "figures" / g).exists()]
tabla_graficas = "| Archivo | Contenido |\n|---|---|\n" + "\n".join(
    f"| `figures/{g}` | {d}{' **(FALTA)**' if g in faltantes else ''} |" for g, d in GRAFICAS.items())

texto = f"""# Tablas y graficas finales (Scrum 52)

## Tabla 1. Resumen del dataset
{tabla_dataset}

## Tabla 2. Variables predictoras
{tabla_variables}

## Tabla 3. Comparacion de modelos
Todos los modelos se midieron con el mismo procedimiento: entrenados con {len(X_train)} registros y evaluados en
los {len(X_test)} de prueba, mas validacion cruzada de 5 pliegues sobre los {len(X_all)} registros. El modelo final
se eligio por validacion cruzada dentro del entrenamiento (Scrum 43), no por estos numeros.

{tabla_modelos}

## Tabla 4. Graficas generadas
{tabla_graficas}

Figura resumen para el reporte / presentacion: `figures/14_resumen_final.png`.
"""
(REPORTS_DIR / "tablas_finales.md").write_text(texto, encoding="utf-8")
print(texto)
