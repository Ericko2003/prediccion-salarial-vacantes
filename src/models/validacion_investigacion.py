"""
validacion_investigacion.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Validacion experimental de los resultados. Amplia las actividades del anteproyecto:
  20 / 44  - Estudio de ablacion: aporte de cada grupo de variables
  23       - Variable objetivo en escala logaritmica vs. escala original
  32 / 40  - Comparacion contra modelos de referencia (mediana, regresion Ridge)
  38-40    - Validacion cruzada repetida (5x5) con intervalos de confianza y pruebas de significancia
  41-43    - Validacion cruzada anidada (estimacion no optimista del procedimiento de ajuste)
  44       - Importancia por permutacion con validacion cruzada y dependencia parcial
  45 / 48  - Analisis de errores por segmento
  18 / 54  - Analisis de sensibilidad (sin SuperProf, solo salarios con cifra mensual redonda)
  54 / 55  - Curva de aprendizaje (¿mas datos mejorarian el modelo?)

Metodologia:
  - Todo se evalua con validacion cruzada repetida (5 pliegues x 5 repeticiones = 25 evaluaciones)
    sobre todas las vacantes con salario. Con un solo conjunto de prueba, una sola cifra es
    inestable; 25 evaluaciones dan una media y un intervalo de confianza.
  - El preprocesamiento (escalado y one-hot) va dentro de un Pipeline, por lo que se ajusta solo con
    los datos de entrenamiento de cada pliegue (sin fuga de informacion).
  - Intervalos y pruebas t con la correccion de Nadeau y Bengio (2003) para validacion cruzada.
  - Todos los modelos se evaluan sobre los mismos pliegues, por lo que las comparaciones son pareadas.

Requiere haber corrido antes ajuste_hiperparametros.py (usa sus mejores hiperparametros).
Salida: reports/log_validacion_investigacion.md, reports/validacion_*.csv, reports/errores_oof.csv,
        reports/figures/18_ a 24_*.png
"""

import json
import textwrap
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import (GridSearchCV, KFold, RepeatedKFold, ShuffleSplit,
                                     cross_validate, learning_curve)
from xgboost import XGBRegressor

from utils_datos import (CATEGORICAS, NUMERICAS, CATEGORICAS_ORIGINALES, CATEGORICAS_DERIVADAS,
                         BINARIAS_DERIVADAS, EXTERNAS, FIG_DIR, MODELS_DIR, REPORTS_DIR,
                         cargar_dataset_modelo, construir_pipeline, intervalo_corregido,
                         prueba_t_corregida)

inicio = time.time()
VERDE, VERDE_CLARO, GRIS, ROJO = "#2F5233", "#8BA888", "#9E9E9E", "#C0392B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
SEMILLA = 42
CV = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEMILLA)
SCORING = {"mae": "neg_mean_absolute_error", "r2": "r2"}

df = cargar_dataset_modelo()
X, y = df[CATEGORICAS + NUMERICAS], df["salario_promedio"]
info = json.loads((MODELS_DIR / "modelo_final_info.json").read_text(encoding="utf-8"))
PARAMS = {n: m["params"] for n, m in info["metricas"].items()}
FINAL = info["modelo"]
log = []


def registrar(titulo, texto):
    log.append(f"## {titulo}\n\n{texto}\n")
    print(f"\n=== {titulo} ({time.time() - inicio:.0f} s) ===\n{texto}")


def modelo(nombre):
    if nombre == "Random Forest":
        return RandomForestRegressor(random_state=SEMILLA, n_jobs=1, **PARAMS["Random Forest"])
    if nombre == "XGBoost":
        return XGBRegressor(random_state=SEMILLA, n_jobs=1, **PARAMS["XGBoost"])
    if nombre == "Ridge":
        return RidgeCV(alphas=np.logspace(-2, 3, 30))
    if nombre == "Mediana":
        return DummyRegressor(strategy="median")
    raise ValueError(nombre)


def evaluar(estimador, datos=None, categoricas=CATEGORICAS, numericas=NUMERICAS, cv=CV):
    datos = df if datos is None else datos
    r = cross_validate(estimador, datos[categoricas + numericas], datos["salario_promedio"],
                       cv=cv, scoring=SCORING, n_jobs=-1)
    return -r["test_mae"], r["test_r2"]


def fmt_ic(x, dinero=True):
    m, lo, hi = intervalo_corregido(x)
    return f"${m:,.0f} [${lo:,.0f}, ${hi:,.0f}]" if dinero else f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------------------
# 1. Comparacion contra modelos de referencia (Scrums 32 y 38-40)
# ---------------------------------------------------------------------------
NOMBRES = ["Mediana", "Ridge", "Random Forest", "XGBoost"]
res = {n: evaluar(construir_pipeline(modelo(n))) for n in NOMBRES}
filas = []
for n in NOMBRES:
    mae, r2 = res[n]
    m, lo, hi = intervalo_corregido(mae)
    mr, lor, hir = intervalo_corregido(r2)
    filas.append({"modelo": n, "mae": m, "mae_ic_inf": lo, "mae_ic_sup": hi,
                  "r2": mr, "r2_ic_inf": lor, "r2_ic_sup": hir})
comp = pd.DataFrame(filas)
comp.round(4).to_csv(REPORTS_DIR / "validacion_modelos.csv", index=False, encoding="utf-8-sig")

pruebas = []
for n in NOMBRES:
    if n != FINAL:
        d, p = prueba_t_corregida(res[FINAL][0], res[n][0])
        pruebas.append(f"- {FINAL} vs. {n}: diferencia de MAE ${d:+,.0f} (p = {fmt_p(p)}) -> "
                       + ("diferencia **significativa** (p < 0.05)" if p < 0.05 else "**sin diferencia significativa**"))
d_rf_xgb, p_rf_xgb = prueba_t_corregida(res["Random Forest"][0], res["XGBoost"][0])
mejor_ml = comp.set_index("modelo").loc[["Random Forest", "XGBoost"], "mae"].idxmin()
d_ml_ridge, p_ml_ridge = prueba_t_corregida(res[mejor_ml][0], res["Ridge"][0])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, col, titulo in [(axes[0], "mae", "MAE (MXN, menor es mejor)"), (axes[1], "r2", "R² (mayor es mejor)")]:
    err = [comp[col] - comp[f"{col}_ic_inf"], comp[f"{col}_ic_sup"] - comp[col]]
    colores = [GRIS, VERDE_CLARO, VERDE_CLARO, VERDE_CLARO]
    colores[NOMBRES.index(FINAL)] = VERDE
    ax.bar(comp["modelo"], comp[col], yerr=err, capsize=5, color=colores)
    ax.set_title(titulo)
axes[1].axhline(0, color="black", linewidth=0.8)
fig.suptitle("Validación cruzada repetida 5x5 (media e IC 95%)", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "18_comparacion_validacion_repetida.png", dpi=150); plt.close(fig)

registrar(
    "1. Comparacion contra modelos de referencia (Scrums 32 y 38-40)",
    f"Validacion cruzada repetida (5 pliegues x 5 repeticiones = 25 evaluaciones) sobre las {len(df)} vacantes.\n"
    f"Referencias: **Mediana** (predice siempre la mediana del entrenamiento) y **Ridge** (regresion lineal "
    f"regularizada; el alfa se elige por validacion interna). Entre corchetes, intervalo de confianza del 95%.\n\n"
    "| Modelo | MAE | R2 |\n|---|---|---|\n"
    + "\n".join(f"| {'**' + n + ' (final)**' if n == FINAL else n} | {fmt_ic(res[n][0])} | {fmt_ic(res[n][1], False)} |"
                for n in NOMBRES)
    + f"\n\nPruebas t pareadas corregidas (Nadeau y Bengio, 2003) sobre el MAE:\n" + "\n".join(pruebas)
    + f"\n- Random Forest vs. XGBoost: diferencia ${d_rf_xgb:+,.0f} (p = {fmt_p(p_rf_xgb)}).\n\n"
    f"Lectura: los modelos de arboles {'superan' if comp.set_index('modelo').loc[mejor_ml, 'mae'] < comp.set_index('modelo').loc['Mediana', 'mae'] else 'no superan'} "
    f"claramente a la mediana. Frente a la regresion Ridge, el mejor modelo de arboles ({mejor_ml}) tiene una diferencia "
    f"de ${d_ml_ridge:+,.0f} en MAE (p = {fmt_p(p_ml_ridge)}), "
    + ("por lo que los modelos de arboles si aportan sobre un modelo lineal."
       if p_ml_ridge < 0.05 and d_ml_ridge < 0 else
       "es decir, con estos datos un modelo lineal regularizado rinde de forma comparable; la ventaja de "
       "Random Forest / XGBoost no es estadisticamente concluyente con estos datos.")
    + f" Entre Random Forest y XGBoost {'no hay' if p_rf_xgb >= 0.05 else 'si hay'} diferencia significativa.\n"
    f"Grafica: `figures/18_comparacion_validacion_repetida.png`. Tabla: `reports/validacion_modelos.csv`.",
)

# ---------------------------------------------------------------------------
# 2. Escala logaritmica de la variable objetivo (Scrum 23)
# ---------------------------------------------------------------------------
filas_log = []
for n in ["Ridge", "Random Forest", "XGBoost"]:
    log_est = TransformedTargetRegressor(regressor=construir_pipeline(modelo(n)), func=np.log1p, inverse_func=np.expm1)
    mae_log, r2_log = evaluar(log_est)
    d, p = prueba_t_corregida(mae_log, res[n][0])
    filas_log.append((n, res[n][0], mae_log, r2_log, d, p))
tabla_log = "\n".join(
    f"| {n} | {fmt_ic(a)} | {fmt_ic(b)} | {fmt_ic(r, False)} | ${d:+,.0f} (p = {fmt_p(p)}) |"
    for n, a, b, r, d, p in filas_log)
mejora_log = [n for n, _, _, _, d, p in filas_log if d < 0 and p < 0.05]
registrar(
    "2. Escala logaritmica de la variable objetivo (Scrum 23)",
    "En el Scrum 23 se creo `log_salario` para comparar ambas versiones. Aqui se entrena con log(1 + salario) y la "
    "prediccion se regresa a pesos antes de medir el error, para que el MAE sea comparable.\n\n"
    "| Modelo | MAE escala original | MAE escala log | R2 escala log | Diferencia (log - original) |\n|---|---|---|---|---|\n"
    f"{tabla_log}\n\n"
    + (f"Lectura: la escala logaritmica mejora significativamente a: {', '.join(mejora_log)}."
       if mejora_log else
       "Lectura: la escala logaritmica no mejora significativamente a ningun modelo; se conserva la escala original "
       "(mas facil de interpretar en pesos)."),
)

# ---------------------------------------------------------------------------
# 3. Estudio de ablacion (Scrums 20 y 44)
# ---------------------------------------------------------------------------
TITULO_NUM = BINARIAS_DERIVADAS + ["palabras_titulo"]
CONJUNTOS = [
    ("A. Solo Adzuna (3 variables)", CATEGORICAS_ORIGINALES, []),
    ("B. + variables del titulo", CATEGORICAS_ORIGINALES + CATEGORICAS_DERIVADAS, TITULO_NUM),
    ("C. + empresa y fechas", CATEGORICAS_ORIGINALES + CATEGORICAS_DERIVADAS, TITULO_NUM + ["n_vacantes_empresa", "dias_publicada"]),
    ("D. + ENOE (modelo completo)", CATEGORICAS, NUMERICAS),
]
abl = {}
filas_abl = []
for nombre_m in ["Ridge", "Random Forest", "XGBoost"]:
    for nombre_c, cats, nums in CONJUNTOS:
        mae, r2 = evaluar(construir_pipeline(modelo(nombre_m), cats, nums), categoricas=cats, numericas=nums)
        abl[(nombre_m, nombre_c)] = (mae, r2)
        m, lo, hi = intervalo_corregido(mae)
        filas_abl.append({"modelo": nombre_m, "conjunto": nombre_c, "n_variables": len(cats) + len(nums),
                          "mae": m, "mae_ic_inf": lo, "mae_ic_sup": hi, "r2": intervalo_corregido(r2)[0]})
abl_df = pd.DataFrame(filas_abl)
abl_df.round(4).to_csv(REPORTS_DIR / "validacion_ablacion.csv", index=False, encoding="utf-8-sig")

lineas_abl, pasos_sig = [], []
for nombre_m in ["Ridge", "Random Forest", "XGBoost"]:
    for i, (nombre_c, cats, nums) in enumerate(CONJUNTOS):
        mae, r2 = abl[(nombre_m, nombre_c)]
        txt_paso = "-"
        if i > 0:
            d, p = prueba_t_corregida(mae, abl[(nombre_m, CONJUNTOS[i - 1][0])][0])
            txt_paso = f"${d:+,.0f} (p = {fmt_p(p)})"
            if p < 0.05:
                pasos_sig.append(f"{nombre_m}: {nombre_c} ({'mejora' if d < 0 else 'empeora'})")
        lineas_abl.append(f"| {nombre_m} | {nombre_c} | {len(cats) + len(nums)} | {fmt_ic(mae)} | {fmt_ic(r2, False)} | {txt_paso} |")
d_total, p_total = prueba_t_corregida(abl[(FINAL, CONJUNTOS[-1][0])][0], abl[(FINAL, CONJUNTOS[0][0])][0])
r2_a, r2_d = np.mean(abl[(FINAL, CONJUNTOS[0][0])][1]), np.mean(abl[(FINAL, CONJUNTOS[-1][0])][1])

fig, ax = plt.subplots(figsize=(9, 4.5))
ancho = 0.27
for j, (nombre_m, color) in enumerate([("Ridge", GRIS), ("Random Forest", VERDE_CLARO), ("XGBoost", VERDE)]):
    sub = abl_df[abl_df["modelo"] == nombre_m]
    xx = np.arange(len(sub)) + (j - 1) * ancho
    ax.bar(xx, sub["mae"], ancho, yerr=[sub["mae"] - sub["mae_ic_inf"], sub["mae_ic_sup"] - sub["mae"]],
           capsize=3, color=color, label=nombre_m)
ax.set_xticks(np.arange(len(CONJUNTOS)), [c[0].replace(". ", ".\n", 1) for c in CONJUNTOS])
ax.set_ylabel("MAE (MXN)"); ax.legend()
ax.set_title("Estudio de ablación: error según las variables incluidas (IC 95%)", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "19_ablacion.png", dpi=150); plt.close(fig)

registrar(
    "3. Estudio de ablacion: aporte de cada grupo de variables (Scrums 20 y 44)",
    "Se agregan las variables por grupos y se mide el error en los mismos 25 pliegues. La ultima columna compara cada "
    "conjunto con el anterior (prueba t pareada corregida).\n\n"
    "| Modelo | Conjunto de variables | Variables | MAE | R2 | Cambio vs. anterior |\n|---|---|---|---|---|---|\n"
    + "\n".join(lineas_abl)
    + f"\n\nModelo final ({FINAL}): de 3 a {len(CATEGORICAS) + len(NUMERICAS)} variables, el MAE cambia ${d_total:+,.0f} "
    f"(p = {fmt_p(p_total)}) y el R2 pasa de {r2_a:.2f} a {r2_d:.2f}.\n"
    + (f"Pasos con cambio significativo: {'; '.join(pasos_sig)}.\n" if pasos_sig else
       "Ningun paso individual produce un cambio estadisticamente significativo.\n")
    + "Lectura: " + ("ampliar las variables **mejora significativamente** el modelo final, lo que justifica la "
                     "ingenieria de caracteristicas." if p_total < 0.05 and d_total < 0 else
                     "la mejora al ampliar las variables no alcanza significancia estadistica; "
                     "se reporta como tendencia.")
    + "\nGrafica: `figures/19_ablacion.png`. Tabla: `reports/validacion_ablacion.csv`.",
)

# ---------------------------------------------------------------------------
# 4. Validacion cruzada anidada (Scrums 41-43)
# ---------------------------------------------------------------------------
REJILLAS = {
    "Random Forest": (RandomForestRegressor(random_state=SEMILLA, n_jobs=1),
                      {"modelo__n_estimators": [100, 200, 400], "modelo__max_depth": [3, 5, 8, None],
                       "modelo__min_samples_leaf": [1, 2, 4]}),
    "XGBoost": (XGBRegressor(random_state=SEMILLA, n_jobs=1),
                {"modelo__n_estimators": [100, 200, 400], "modelo__max_depth": [2, 3, 4],
                 "modelo__learning_rate": [0.03, 0.05, 0.1], "modelo__reg_lambda": [1, 5]}),
}
externo = KFold(n_splits=5, shuffle=True, random_state=SEMILLA)
mae_anid, r2_anid, elegidos = [], [], []
for tr, te in externo.split(X):
    mejores = {}
    for nombre_m, (est, rejilla) in REJILLAS.items():
        gs = GridSearchCV(construir_pipeline(est), rejilla, cv=KFold(3, shuffle=True, random_state=SEMILLA),
                          scoring="neg_mean_absolute_error", n_jobs=-1)
        gs.fit(X.iloc[tr], y.iloc[tr])
        mejores[nombre_m] = gs
    ganador = max(mejores, key=lambda n: mejores[n].best_score_)
    pred = mejores[ganador].predict(X.iloc[te])
    mae_anid.append(mean_absolute_error(y.iloc[te], pred))
    r2_anid.append(r2_score(y.iloc[te], pred))
    elegidos.append(ganador)
optimista = info["metricas"][FINAL]["cv_mae"]
conteo = pd.Series(elegidos).value_counts()
registrar(
    "4. Validacion cruzada anidada (Scrums 41-43)",
    "El ajuste de hiperparametros eligio la mejor combinacion mirando la misma validacion cruzada con la que se reporta "
    "el error, lo que tiende a dar una cifra optimista. En la validacion anidada, todo el procedimiento (buscar "
    "hiperparametros de ambos modelos y elegir el mejor) se repite dentro de cada pliegue externo (5 pliegues externos; "
    "busqueda interna con 3 pliegues), y se mide en datos que ese procedimiento nunca vio.\n\n"
    f"- MAE anidado (estimacion no optimista): {fmt_ic(mae_anid)}\n"
    f"- R2 anidado: {fmt_ic(r2_anid, False)}\n"
    f"- MAE de validacion cruzada reportado en el ajuste (optimista, solo entrenamiento): ${optimista:,.0f}\n"
    f"- Modelo elegido en los pliegues externos: {', '.join(f'{k} {v} de {len(elegidos)} veces' for k, v in conteo.items())}.\n\n"
    f"Lectura: el error esperado del procedimiento completo en vacantes nuevas es de unos ${np.mean(mae_anid):,.0f}. "
    + ("La eleccion del modelo cambia entre pliegues, lo que confirma que Random Forest y XGBoost rinden de forma "
       "parecida con estos datos." if len(conteo) > 1 else f"Siempre se elige {conteo.index[0]}, lo que respalda la eleccion."),
)

# ---------------------------------------------------------------------------
# 5. Analisis de sensibilidad (Scrums 18 y 54)
# ---------------------------------------------------------------------------
ESCENARIOS = [
    ("Todas las vacantes", df),
    ("Sin SuperProf", df[~df["es_superprof"]]),
    ("Solo salarios publicados por el empleador", df[df["salario_es_estimado"] == 0]),
    ("Sin la extraccion original de Guerrero", df[~df["lote"].str.startswith("Guerrero")]),
]
COLORES_SENS = [VERDE, VERDE_CLARO, GRIS, "#B0BEC5"]
cv_sens = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEMILLA)
filas_sens, lineas_sens = [], []
for nombre_e, datos in ESCENARIOS:
    datos = datos.reset_index(drop=True)
    mae, r2 = evaluar(construir_pipeline(modelo(FINAL)), datos, cv=cv_sens)
    mae_med, _ = evaluar(construir_pipeline(modelo("Mediana")), datos, cv=cv_sens)
    mejora = 1 - np.mean(mae) / np.mean(mae_med)
    grupos = [g["salario_promedio"].values for _, g in datos.groupby("nivel_jerarquico") if len(g) >= 3]
    p_nivel = stats.kruskal(*grupos).pvalue
    med = datos.groupby("nivel_jerarquico")["salario_promedio"].median()
    razon = med.get("Profesional", np.nan) / med.get("Base", np.nan)
    filas_sens.append({"escenario": nombre_e, "n": len(datos), "mediana_salario": datos["salario_promedio"].median(),
                       "mae": np.mean(mae), "r2": np.mean(r2), "mejora_vs_mediana": mejora,
                       "p_kruskal_nivel": p_nivel, "razon_profesional_base": razon})
    lineas_sens.append(f"| {nombre_e} | {len(datos)} | ${datos['salario_promedio'].median():,.0f} | {fmt_ic(mae)} | "
                       f"{fmt_ic(r2, False)} | {mejora:.0%} | {fmt_p(p_nivel)} | {razon:.2f} |")
sens = pd.DataFrame(filas_sens)
sens.round(4).to_csv(REPORTS_DIR / "validacion_sensibilidad.csv", index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
etiquetas_sens = sens["escenario"].map(lambda t: textwrap.fill(t, 16))
axes[0].bar(etiquetas_sens, sens["r2"], color=COLORES_SENS[:len(sens)])
axes[0].axhline(0, color="black", linewidth=0.8); axes[0].set_title("R² del modelo final")
axes[1].bar(etiquetas_sens, sens["mejora_vs_mediana"] * 100, color=COLORES_SENS[:len(sens)])
axes[1].set_title("Reducción del MAE vs. predecir la mediana (%)")
for ax in axes:
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Análisis de sensibilidad", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "20_sensibilidad.png", dpi=150); plt.close(fig)

s_sp = sens.set_index("escenario").loc["Sin SuperProf"]
registrar(
    "5. Analisis de sensibilidad: ¿se sostienen los resultados sin los datos dudosos? (Scrums 18 y 54)",
    "Fuentes de duda en la variable objetivo: (a) SuperProf, cuyo salario parece una tarifa por hora anualizada "
    "(ver `log_enoe.md`); (b) la extraccion original de Guerrero no guardo si el salario lo publico el empleador o lo "
    "estimo Adzuna; la extraccion nacional si (`salary_is_predicted`). Se repite la evaluacion del modelo final "
    "quitando cada fuente de duda. Como la escala de salarios cambia entre escenarios, se "
    "compara tambien la **reduccion del MAE frente a predecir la mediana** del mismo escenario.\n\n"
    "| Escenario | n | Mediana salario | MAE | R2 | Mejora vs. mediana | p Kruskal-Wallis (nivel) | Razon mediana Profesional/Base |\n"
    "|---|---|---|---|---|---|---|---|\n" + "\n".join(lineas_sens)
    + f"\n\nLectura: sin SuperProf el R2 del modelo es {s_sp['r2']:.2f} y la mejora frente a la mediana es de "
    f"{s_sp['mejora_vs_mediana']:.0%}. "
    + ("Esto indica que buena parte de la capacidad explicativa del modelo completo proviene de separar las vacantes "
       "de SuperProf del resto, y que dentro del resto del mercado el salario es mucho mas dificil de predecir con "
       "las variables disponibles. " if s_sp["r2"] < sens.iloc[0]["r2"] - 0.15 else
       "El desempeno se mantiene sin SuperProf, por lo que el modelo no depende de esa empresa. ")
    + ("La diferencia salarial por nivel jerarquico se mantiene significativa en todos los escenarios."
       if (sens["p_kruskal_nivel"] < 0.05).all() else
       "La diferencia salarial por nivel jerarquico no es significativa en todos los escenarios: "
       + ", ".join(f"{r.escenario} (p = {fmt_p(r.p_kruskal_nivel)})" for r in sens.itertuples() if r.p_kruskal_nivel >= 0.05) + ".")
    + "\nGrafica: `figures/20_sensibilidad.png`.",
)

# ---------------------------------------------------------------------------
# 6. Curva de aprendizaje (Scrums 54 y 55)
# ---------------------------------------------------------------------------
tamanos = np.linspace(0.25, 1.0, 7)
cv_lc = ShuffleSplit(n_splits=15, test_size=0.2, random_state=SEMILLA)
n_tr, sc_tr, sc_va = learning_curve(construir_pipeline(modelo(FINAL)), X, y, train_sizes=tamanos, cv=cv_lc,
                                    scoring="neg_mean_absolute_error", n_jobs=-1)
mae_tr, mae_va = -sc_tr.mean(axis=1), -sc_va.mean(axis=1)
sd_va = sc_va.std(axis=1)
pendiente = np.polyfit(n_tr[-4:], mae_va[-4:], 1)[0]  # cambio de MAE por cada vacante adicional
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(n_tr, mae_tr, "o-", color=VERDE_CLARO, label="Entrenamiento")
ax.plot(n_tr, mae_va, "o-", color=VERDE, label="Validación")
ax.fill_between(n_tr, mae_va - sd_va, mae_va + sd_va, color=VERDE, alpha=0.15)
ax.set_xlabel("Vacantes usadas para entrenar"); ax.set_ylabel("MAE (MXN)")
ax.set_title(f"Curva de aprendizaje ({FINAL})", fontweight="bold"); ax.legend()
fig.tight_layout(); fig.savefig(FIG_DIR / "21_curva_aprendizaje.png", dpi=150); plt.close(fig)
registrar(
    "6. Curva de aprendizaje (Scrums 54 y 55)",
    "Se entrena el modelo final con cantidades crecientes de vacantes (15 particiones aleatorias 80/20).\n\n"
    "| Vacantes de entrenamiento | MAE entrenamiento | MAE validacion |\n|---|---|---|\n"
    + "\n".join(f"| {n} | ${a:,.0f} | ${b:,.0f} |" for n, a, b in zip(n_tr, mae_tr, mae_va))
    + f"\n\nEn el tramo final, cada vacante adicional cambia el MAE de validacion en ${pendiente:+,.0f} en promedio "
    f"(unos ${pendiente * 100:+,.0f} por cada 100 vacantes). Brecha final entre entrenamiento y validacion: "
    f"${mae_va[-1] - mae_tr[-1]:,.0f}.\n"
    + ("Lectura: la curva de validacion sigue bajando y hay una brecha grande con el entrenamiento: el modelo esta "
       "limitado por la cantidad de datos, y **conseguir mas vacantes deberia mejorarlo** (trabajo futuro)."
       if pendiente < 0 else
       "Lectura: la curva de validacion ya no baja; mas vacantes del mismo tipo probablemente no mejoren mucho el "
       "modelo. La mejora tendria que venir de **variables mas informativas** (descripcion del puesto, experiencia, "
       "escolaridad requerida).")
    + "\nGrafica: `figures/21_curva_aprendizaje.png`.",
)

# ---------------------------------------------------------------------------
# 7. Importancia por permutacion con validacion cruzada (Scrum 44)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEMILLA)
variables = CATEGORICAS + NUMERICAS
aumentos = {v: [] for v in variables}
for tr, te in RepeatedKFold(n_splits=5, n_repeats=2, random_state=SEMILLA).split(X):
    m = clone(construir_pipeline(modelo(FINAL))).fit(X.iloc[tr], y.iloc[tr])
    Xte, yte = X.iloc[te], y.iloc[te]
    base = mean_absolute_error(yte, m.predict(Xte))
    for v in variables:
        difs = []
        for _ in range(5):
            Xp = Xte.copy()
            Xp[v] = rng.permutation(Xp[v].values)
            difs.append(mean_absolute_error(yte, m.predict(Xp)) - base)
        aumentos[v].append(np.mean(difs))
imp = pd.DataFrame({"variable": variables, "aumento_mae": [np.mean(aumentos[v]) for v in variables],
                    "ic_inf": [intervalo_corregido(aumentos[v])[1] for v in variables],
                    "ic_sup": [intervalo_corregido(aumentos[v])[2] for v in variables]}).sort_values("aumento_mae")
imp.round(2).to_csv(REPORTS_DIR / "validacion_importancia.csv", index=False, encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(imp["variable"], imp["aumento_mae"], xerr=[imp["aumento_mae"] - imp["ic_inf"], imp["ic_sup"] - imp["aumento_mae"]],
        capsize=3, color=[VERDE if lo > 0 else GRIS for lo in imp["ic_inf"]])
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Aumento del MAE al desordenar la variable (MXN)")
ax.set_title(f"Importancia por permutación con validación cruzada ({FINAL})", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "22_importancia_permutacion_cv.png", dpi=150); plt.close(fig)
relevantes = imp[imp["ic_inf"] > 0].sort_values("aumento_mae", ascending=False)
registrar(
    "7. Importancia por permutacion con validacion cruzada (Scrum 44)",
    "La importancia del Scrum 44 se calculo con un solo conjunto de prueba. Aqui se repite en 10 pliegues: en cada uno "
    "se desordena una variable (todas sus columnas one-hot a la vez) y se mide cuanto aumenta el error. Una variable "
    "es relevante si su intervalo de confianza queda por encima de 0.\n\n"
    "| Variable | Aumento del MAE | IC 95% |\n|---|---|---|\n"
    + "\n".join(f"| `{r.variable}` | ${r.aumento_mae:,.0f} | [${r.ic_inf:,.0f}, ${r.ic_sup:,.0f}] |"
                for r in imp.sort_values("aumento_mae", ascending=False).itertuples())
    + f"\n\nVariables con aporte significativo: {', '.join(f'`{v}`' for v in relevantes['variable']) if len(relevantes) else 'ninguna'}.\n"
    "Grafica: `figures/22_importancia_permutacion_cv.png` (en verde, las significativas).",
)

# ---------------------------------------------------------------------------
# 8. Dependencia parcial (Scrum 44)
# ---------------------------------------------------------------------------
final_todo = construir_pipeline(modelo(FINAL)).fit(X, y)


def dependencia(col, valores):
    return [float(final_todo.predict(X.assign(**{col: v})).mean()) for v in valores]


PD_NUM = ["ingreso_ref_enoe", "n_vacantes_empresa", "palabras_titulo", "dias_publicada"]
PD_CAT = ["nivel_jerarquico", "area_funcional"]
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
for ax, col in zip(axes.flat[:4], PD_NUM):
    vals = np.unique(np.quantile(X[col], np.linspace(0.02, 0.98, 15)))
    ax.plot(vals, dependencia(col, vals), "o-", color=VERDE)
    ax.set_title(col); ax.set_ylabel("Salario predicho promedio")
textos_pd = []
for ax, col in zip(axes.flat[4:], PD_CAT):
    cats = sorted(X[col].unique())
    pd_vals = pd.Series(dependencia(col, cats), index=cats).sort_values()
    ax.barh(pd_vals.index, pd_vals.values, color=VERDE_CLARO)
    ax.set_title(col); ax.tick_params(axis="y", labelsize=8)
    textos_pd.append(f"- `{col}`: de ${pd_vals.iloc[0]:,.0f} ({pd_vals.index[0]}) a ${pd_vals.iloc[-1]:,.0f} ({pd_vals.index[-1]}).")
for col in PD_NUM:
    vals = np.quantile(X[col], [0.1, 0.9])
    a, b = dependencia(col, vals)
    textos_pd.append(f"- `{col}`: al pasar del percentil 10 ({vals[0]:,.0f}) al 90 ({vals[1]:,.0f}), el salario predicho cambia ${b - a:+,.0f}.")
fig.suptitle(f"Dependencia parcial: efecto promedio de cada variable en la predicción ({FINAL})", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "23_dependencia_parcial.png", dpi=150); plt.close(fig)
registrar(
    "8. Dependencia parcial (Scrum 44)",
    "Muestra hacia donde mueve el salario predicho cada variable, manteniendo todo lo demas igual (promedio sobre las "
    f"{len(df)} vacantes, modelo final entrenado con todas):\n\n" + "\n".join(textos_pd)
    + "\n\nGrafica: `figures/23_dependencia_parcial.png`. Nota: describe el comportamiento del modelo, no una relacion causal.",
)

# ---------------------------------------------------------------------------
# 9. Analisis de errores (Scrums 45 y 48)
# ---------------------------------------------------------------------------
preds = np.zeros((5, len(df)))
for r in range(5):
    for tr, te in KFold(5, shuffle=True, random_state=r).split(X):
        preds[r, te] = clone(construir_pipeline(modelo(FINAL))).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
df["pred_oof"] = preds.mean(axis=0)
df["error"] = df["pred_oof"] - df["salario_promedio"]
df["error_abs"] = df["error"].abs()
df["error_pct"] = df["error_abs"] / df["salario_promedio"]
df[["id_vacante", "titulo_puesto", "empresa", "industria", "ubicacion_ciudad", "nivel_jerarquico", "area_funcional",
    "salario_promedio", "pred_oof", "error", "error_pct"]].round(2).sort_values("error_pct", ascending=False).to_csv(
    REPORTS_DIR / "errores_oof.csv", index=False, encoding="utf-8-sig")


def por_segmento(col, min_n=10):
    g = df.groupby(col).agg(n=("error", "size"), mae=("error_abs", "mean"), sesgo=("error", "mean"),
                            error_pct_mediano=("error_pct", "median"))
    return g[g["n"] >= min_n].sort_values("mae", ascending=False)


segmentos = {"Area funcional": "area_funcional", "Nivel jerarquico": "nivel_jerarquico",
             "Estado": "ubicacion_estado", "Tipo de empleo": "tipo_empleo"}
texto_seg = []
for titulo_s, col in segmentos.items():
    g = por_segmento(col)
    texto_seg.append(f"**{titulo_s}** (segmentos con 10+ vacantes):\n\n| Segmento | n | MAE | Sesgo medio | Error % mediano |\n|---|---|---|---|---|\n"
                     + "\n".join(f"| {i} | {int(r.n)} | ${r.mae:,.0f} | ${r.sesgo:+,.0f} | {r.error_pct_mediano:.0%} |" for i, r in g.iterrows()))
peores = df.sort_values("error_abs", ascending=False).head(8)
tabla_peores = "\n".join(f"| {r.titulo_puesto[:55]} | {r.empresa[:25]} | ${r.salario_promedio:,.0f} | ${r.pred_oof:,.0f} | ${r.error:+,.0f} |"
                         for r in peores.itertuples())
n_sp_peores = int(peores["es_superprof"].sum())
sub_pred = (df["error"] > 0).mean()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
lim = df[["salario_promedio", "pred_oof"]].max().max() * 1.05
for es_sp, color, etiqueta in [(False, VERDE, "Otras empresas"), (True, ROJO, "SuperProf")]:
    m = df["es_superprof"] == es_sp
    axes[0].scatter(df.loc[m, "salario_promedio"], df.loc[m, "pred_oof"], color=color, alpha=0.75, label=etiqueta)
axes[0].plot([0, lim], [0, lim], "--", color=GRIS)
axes[0].set_xlabel("Salario real (MXN)"); axes[0].set_ylabel("Predicción fuera de muestra (MXN)")
axes[0].set_title(f"Real vs. predicho ({len(df)} vacantes)"); axes[0].legend()
g = por_segmento("area_funcional").sort_values("mae")
axes[1].barh(g.index, g["mae"], color=VERDE_CLARO); axes[1].set_xlabel("MAE (MXN)")
axes[1].set_title("Error por área funcional")
fig.suptitle(f"Análisis de errores del modelo final ({FINAL})", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "24_analisis_errores.png", dpi=150); plt.close(fig)

registrar(
    "9. Analisis de errores (Scrums 45 y 48)",
    f"Predicciones fuera de muestra para las {len(df)} vacantes (promedio de 5 validaciones cruzadas de 5 pliegues). "
    "Sesgo medio = prediccion - real (positivo: el modelo sobreestima).\n\n"
    + "\n\n".join(texto_seg)
    + "\n\n**Vacantes con mayor error absoluto:**\n\n| Titulo | Empresa | Real | Predicho | Error |\n|---|---|---|---|---|\n"
    + tabla_peores
    + f"\n\nLectura: el modelo sobreestima el {sub_pred:.0%} de las vacantes. {n_sp_peores} de las 8 vacantes con mayor "
    f"error son de SuperProf. Los errores grandes se concentran en salarios atipicos (muy altos para su tipo de puesto), "
    f"que el modelo tiende a llevar hacia el promedio de su grupo: es el comportamiento esperado de un modelo con "
    f"pocas variables y pocos datos. Detalle por vacante: `reports/errores_oof.csv`.\n"
    "Grafica: `figures/24_analisis_errores.png`.",
)

# ---------------------------------------------------------------------------
# 10. Guerrero: ¿los datos nacionales mejoran la prediccion del estado foco?
# ---------------------------------------------------------------------------
# Para cada pliegue de las vacantes de Guerrero se comparan tres estrategias, evaluadas sobre las MISMAS
# vacantes de prueba de Guerrero:
#   (a) mediana de Guerrero, (b) modelo entrenado solo con Guerrero, (c) modelo entrenado con todo el pais
#   (todas las vacantes de otros estados + las de Guerrero de entrenamiento).
es_gro = (df["ubicacion_estado"] == "Guerrero").values
idx_gro, idx_resto = np.where(es_gro)[0], np.where(~es_gro)[0]
res_gro = {"Mediana de Guerrero": [], "Modelo solo Guerrero": [], "Modelo nacional": []}
r2_gro = {k: [] for k in res_gro}
for tr_g, te_g in RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEMILLA).split(idx_gro):
    tr, te = idx_gro[tr_g], idx_gro[te_g]
    yte = y.iloc[te]
    preds_g = {
        "Mediana de Guerrero": np.full(len(te), y.iloc[tr].median()),
        "Modelo solo Guerrero": clone(construir_pipeline(modelo(FINAL))).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te]),
        "Modelo nacional": clone(construir_pipeline(modelo(FINAL))).fit(
            X.iloc[np.r_[idx_resto, tr]], y.iloc[np.r_[idx_resto, tr]]).predict(X.iloc[te]),
    }
    for k, p in preds_g.items():
        res_gro[k].append(mean_absolute_error(yte, p))
        r2_gro[k].append(r2_score(yte, p))
d_nac_sol, p_nac_sol = prueba_t_corregida(res_gro["Modelo nacional"], res_gro["Modelo solo Guerrero"])
d_nac_med, p_nac_med = prueba_t_corregida(res_gro["Modelo nacional"], res_gro["Mediana de Guerrero"])
pd.DataFrame({k: v for k, v in res_gro.items()}).to_csv(REPORTS_DIR / "validacion_guerrero.csv", index=False,
                                                        encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(7, 4.2))
nombres_g = list(res_gro)
medias = [intervalo_corregido(res_gro[k]) for k in nombres_g]
ax.bar(nombres_g, [m[0] for m in medias], yerr=[[m[0] - m[1] for m in medias], [m[2] - m[0] for m in medias]],
       capsize=5, color=[GRIS, VERDE_CLARO, VERDE])
ax.set_ylabel("MAE en vacantes de Guerrero (MXN)")
ax.set_title(f"Predicción en Guerrero ({len(idx_gro)} vacantes, IC 95%)", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "26_guerrero_nacional_vs_local.png", dpi=150); plt.close(fig)
registrar(
    "10. Guerrero: ¿los datos nacionales mejoran la prediccion del estado foco?",
    f"Pregunta central de la ampliacion nacional. Se evalua solo sobre las {len(idx_gro)} vacantes de Guerrero "
    "(validacion cruzada 5x3 dentro de Guerrero); las tres estrategias se prueban en las mismas vacantes:\n\n"
    "| Estrategia | MAE en Guerrero | R2 en Guerrero |\n|---|---|---|\n"
    + "\n".join(f"| {k} | {fmt_ic(res_gro[k])} | {fmt_ic(r2_gro[k], False)} |" for k in nombres_g)
    + f"\n\n- Modelo nacional vs. modelo solo Guerrero: diferencia de MAE ${d_nac_sol:+,.0f} (p = {fmt_p(p_nac_sol)}).\n"
    f"- Modelo nacional vs. mediana de Guerrero: diferencia de MAE ${d_nac_med:+,.0f} (p = {fmt_p(p_nac_med)}).\n\n"
    "Lectura: "
    + ("entrenar con vacantes de todo el pais **mejora significativamente** la prediccion de los salarios de "
       "Guerrero frente a usar solo datos del estado; la ampliacion nacional del dataset queda justificada."
       if d_nac_sol < 0 and p_nac_sol < 0.05 else
       "entrenar con vacantes de todo el pais da un error en Guerrero "
       + ("menor" if d_nac_sol < 0 else "mayor")
       + " que usar solo datos del estado, pero la diferencia no es estadisticamente significativa.")
    + "\nGrafica: `figures/26_guerrero_nacional_vs_local.png`.",
)

# ---------------------------------------------------------------------------
# Guardar log
# ---------------------------------------------------------------------------
encabezado = (
    "# Validacion experimental de los resultados\n\n"
    f"Vacantes: {len(df)}. Modelo final evaluado: **{FINAL}** con {PARAMS[FINAL]}.\n"
    "Metodo: validacion cruzada repetida con preprocesamiento dentro de cada pliegue; intervalos de confianza y "
    "pruebas t con la correccion de Nadeau y Bengio (2003). Semilla aleatoria fija (42) para reproducibilidad.\n"
    f"Tiempo de ejecucion: {time.time() - inicio:.0f} s.\n\n"
)
(REPORTS_DIR / "log_validacion_investigacion.md").write_text(encabezado + "\n".join(log), encoding="utf-8")
print(f"\nListo en {time.time() - inicio:.0f} s.")
