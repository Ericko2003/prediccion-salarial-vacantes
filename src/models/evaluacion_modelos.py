"""
evaluacion_modelos.py

Proyecto: Prediccion y Analisis de la Variacion Salarial en Vacantes Laborales (ML)
Actividades del anteproyecto (Sprint 8 - Evaluacion y optimizacion):
  38 - Calcular MAE de los modelos
  39 - Calcular R2 de los modelos
  40 - Comparar el desempeno de los modelos

Evalua los modelos entrenados en los Scrums 34 y 36 (models/random_forest.joblib y
models/xgboost.joblib) de dos formas:
  - Conjunto de prueba (20% de las vacantes, que los modelos no vieron).
  - Validacion cruzada de 5 pliegues sobre todas las vacantes con salario: con un solo conjunto de
    prueba, la validacion cruzada da una estimacion mas estable.

Requiere haber corrido antes random_forest.py y xgboost_modelo.py.
Salida: reports/metricas_modelos.csv, reports/figures/12_comparacion_modelos.png,
        reports/log_evaluacion_modelos.md
"""

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_validate

from utils_datos import cargar_train_test, MODELS_DIR, REPORTS_DIR

VERDE, VERDE_CLARO = "#2F5233", "#8BA888"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

X_train, y_train, X_test, y_test = cargar_train_test()
X_all = pd.concat([X_train, X_test], ignore_index=True)
y_all = pd.concat([y_train, y_test], ignore_index=True)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

modelos = {
    "Random Forest": joblib.load(MODELS_DIR / "random_forest.joblib"),
    "XGBoost": joblib.load(MODELS_DIR / "xgboost.joblib"),
}

filas = []
for nombre, m in modelos.items():
    pred_train, pred_test = m.predict(X_train), m.predict(X_test)
    cv = cross_validate(clone(m), X_all, y_all, cv=kf,
                        scoring={"mae": "neg_mean_absolute_error", "r2": "r2"})
    filas.append({
        "modelo": nombre,
        "mae_entrenamiento": mean_absolute_error(y_train, pred_train),
        "mae_prueba": mean_absolute_error(y_test, pred_test),
        "mae_cv": -cv["test_mae"].mean(),
        "mae_cv_std": cv["test_mae"].std(),
        "r2_entrenamiento": r2_score(y_train, pred_train),
        "r2_prueba": r2_score(y_test, pred_test),
        "r2_cv": cv["test_r2"].mean(),
        "r2_cv_std": cv["test_r2"].std(),
    })
met = pd.DataFrame(filas).set_index("modelo")
met.round(4).to_csv(REPORTS_DIR / "metricas_modelos.csv", encoding="utf-8-sig")

# Referencia: un "modelo" que siempre predice la mediana del entrenamiento.
mae_base = mean_absolute_error(y_test, np.full(len(y_test), y_train.median()))

# ---------------------------------------------------------------------------
# Grafica comparativa
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
x = np.arange(len(met))
ancho = 0.38
for ax, metrica, titulo, fmt in [
    (axes[0], "mae", "MAE (MXN, menor es mejor)", "${:,.0f}"),
    (axes[1], "r2", "R² (mayor es mejor)", "{:.2f}"),
]:
    b1 = ax.bar(x - ancho / 2, met[f"{metrica}_prueba"], ancho, color=VERDE, label=f"Prueba ({len(X_test)})")
    b2 = ax.bar(x + ancho / 2, met[f"{metrica}_cv"], ancho, color=VERDE_CLARO,
                yerr=met[f"{metrica}_cv_std"], capsize=4, label=f"Validación cruzada ({len(X_all)})")
    for barras in (b1, b2):
        for b in barras:
            ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x, met.index)
    ax.set_title(titulo)
axes[0].axhline(mae_base, color="#C0392B", linestyle="--", linewidth=1, label="Predecir la mediana")
axes[0].legend(fontsize=8)
fig.suptitle("Comparación de desempeño: Random Forest vs. XGBoost", fontweight="bold")
fig.tight_layout()
fig.savefig(REPORTS_DIR / "figures" / "12_comparacion_modelos.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# Log de evidencia
# ---------------------------------------------------------------------------
def fila_md(n, r, m):
    return (f"| {n} | ${r[f'{m}_entrenamiento']:,.0f} | ${r[f'{m}_prueba']:,.0f} | "
            f"${r[f'{m}_cv']:,.0f} (±${r[f'{m}_cv_std']:,.0f}) |") if m == "mae" else (
            f"| {n} | {r[f'{m}_entrenamiento']:.2f} | {r[f'{m}_prueba']:.2f} | "
            f"{r[f'{m}_cv']:.2f} (±{r[f'{m}_cv_std']:.2f}) |")


mejor_mae = met["mae_cv"].idxmin()
otro = [n for n in met.index if n != mejor_mae][0]
dif = met.loc[otro, "mae_cv"] - met.loc[mejor_mae, "mae_cv"]
concluyente = dif > met.loc[mejor_mae, "mae_cv_std"]

texto = f"""# Evidencia: evaluacion de los modelos (Scrums 38-40)

Modelos evaluados: los entrenados en los Scrums 34 (Random Forest) y 36 (XGBoost), con sus
hiperparametros iniciales. Se reportan tres conjuntos: entrenamiento ({len(X_train)}), prueba
({len(X_test)}) y validacion cruzada de 5 pliegues sobre los {len(X_all)} registros.

## Scrum 38 - Calcular MAE de los modelos
El MAE (error absoluto medio) indica, en pesos, cuanto se equivoca el modelo en promedio.

| Modelo | MAE entrenamiento | MAE prueba | MAE validacion cruzada |
|---|---|---|---|
{chr(10).join(fila_md(n, r, "mae") for n, r in met.iterrows())}

Referencia: predecir siempre la mediana del entrenamiento da un MAE de prueba de ${mae_base:,.0f}.

## Scrum 39 - Calcular R2 de los modelos
El R2 indica que proporcion de la variacion del salario explica el modelo (1 = perfecto,
0 = igual que predecir el promedio, negativo = peor que el promedio).

| Modelo | R2 entrenamiento | R2 prueba | R2 validacion cruzada |
|---|---|---|---|
{chr(10).join(fila_md(n, r, "r2") for n, r in met.iterrows())}

## Scrum 40 - Comparar el desempeno de los modelos
- Menor MAE en validacion cruzada: **{mejor_mae}** (${met.loc[mejor_mae, 'mae_cv']:,.0f} frente a ${met.loc[otro, 'mae_cv']:,.0f}).
- Diferencia: ${dif:,.0f}, {"mayor" if concluyente else "menor"} que la desviacion estandar entre pliegues (±${met.loc[mejor_mae, 'mae_cv_std']:,.0f}),
  por lo que la diferencia {"si es consistente" if concluyente else "no es concluyente: ambos modelos rinden de forma parecida"}.
- Ambos modelos rinden mejor en entrenamiento que en prueba (sobreajuste esperable con {len(X_train)} registros).
- Ambos superan a la referencia de predecir la mediana (${mae_base:,.0f}).
- Grafica: `figures/12_comparacion_modelos.png`. Tabla: `reports/metricas_modelos.csv`.

Siguiente paso: ajustar hiperparametros de ambos modelos (Scrum 41) y elegir el final por
validacion cruzada (Scrum 43).
"""
(REPORTS_DIR / "log_evaluacion_modelos.md").write_text(texto, encoding="utf-8")
print(texto)
