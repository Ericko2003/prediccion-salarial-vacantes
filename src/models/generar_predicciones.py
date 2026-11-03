import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

from utils_datos import cargar_train_test, MODELS_DIR, REPORTS_DIR

X_train, y_train, X_test, y_test = cargar_train_test()
rf = joblib.load(MODELS_DIR / "random_forest.joblib")
xgb = joblib.load(MODELS_DIR / "xgboost.joblib")

# ---------------------------------------------------------------------------
# 1) Predicciones sobre el conjunto de prueba (datos que el modelo NO vio)
# ---------------------------------------------------------------------------
pred = pd.DataFrame({
    "salario_real": y_test.values,
    "pred_random_forest": rf.predict(X_test).round(0),
    "pred_xgboost": xgb.predict(X_test).round(0),
})
pred["error_abs_rf"] = (pred["salario_real"] - pred["pred_random_forest"]).abs()
pred["error_abs_xgb"] = (pred["salario_real"] - pred["pred_xgboost"]).abs()
pred.to_csv(REPORTS_DIR / "predicciones_test.csv", index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
limite = max(pred["salario_real"].max(), pred[["pred_random_forest", "pred_xgboost"]].max().max()) * 1.05
for ax, col, titulo in [(axes[0], "pred_random_forest", "Random Forest"),
                        (axes[1], "pred_xgboost", "XGBoost")]:
    ax.scatter(pred["salario_real"], pred[col], color="#2F5233", alpha=0.8)
    ax.plot([0, limite], [0, limite], color="#C0392B", linestyle="--", label="Prediccion perfecta")
    ax.set_title(titulo)
    ax.set_xlabel("Salario real (MXN)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Salario predicho (MXN)")
axes[0].legend()
fig.suptitle("Salario real vs. predicho (conjunto de prueba)", fontweight="bold")
fig.tight_layout()
(REPORTS_DIR / "figures").mkdir(exist_ok=True)
fig.savefig(REPORTS_DIR / "figures" / "05_real_vs_predicho.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 2) Prediccion para vacantes NUEVAS (ejemplos)
# ---------------------------------------------------------------------------
def predecir_vacante(industria, ciudad, tipo_empleo):
    """Arma una fila con las columnas one-hot del modelo y devuelve la prediccion de ambos modelos."""
    fila = pd.DataFrame(0, index=[0], columns=X_train.columns)
    for col in (f"industria_{industria}", f"ubicacion_ciudad_{ciudad}", f"tipo_empleo_{tipo_empleo}"):
        if col in fila.columns:
            fila[col] = 1
        else:
            print(f"Aviso: la categoria '{col}' no existe en el entrenamiento, se ignora.")
    return rf.predict(fila)[0], xgb.predict(fila)[0]


ejemplos = [
    ("Empleos en ventas", "Acapulco", "Tiempo completo"),
    ("Empleos en educación", "Chilpancingo", "Medio tiempo"),
    ("Empleos en contabilidad y finanzas", "Acapulco", "Tiempo completo"),
]
filas_ej = []
for ind, ciu, tipo in ejemplos:
    p_rf, p_xgb = predecir_vacante(ind, ciu, tipo)
    filas_ej.append(f"| {ind} | {ciu} | {tipo} | ${p_rf:,.0f} | ${p_xgb:,.0f} |")

texto = f"""# Evidencia: generacion de predicciones (Scrum 35)

## Predicciones sobre el conjunto de prueba
Se predijo el salario de las {len(pred)} vacantes de prueba (que los modelos no vieron al entrenar).
Detalle por vacante en `reports/predicciones_test.csv`; grafica en `reports/figures/05_real_vs_predicho.png`.

- Error absoluto medio Random Forest: ${pred['error_abs_rf'].mean():,.0f} MXN
- Error absoluto medio XGBoost: ${pred['error_abs_xgb'].mean():,.0f} MXN

## Ejemplos de prediccion para vacantes nuevas (salario anual estimado, MXN)
| Industria | Ciudad | Tipo de empleo | Random Forest | XGBoost |
|---|---|---|---|---|
{chr(10).join(filas_ej)}

Nota: el modelo solo conoce industria, ciudad y tipo de empleo (lo unico que entrega Adzuna),
asi que dos vacantes con esas tres caracteristicas iguales reciben la misma prediccion.
Son estimaciones iniciales, no los valores definitivos.
"""
(REPORTS_DIR / "log_predicciones.md").write_text(texto, encoding="utf-8")
print(texto)
