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
import sys
sys.path.insert(0, str(MODELS_DIR.parent / "src" / "features"))
from variables_derivadas import agregar_variables

prep = joblib.load(MODELS_DIR / "preprocesador.joblib")
df_limpio = pd.read_csv(MODELS_DIR.parent / "data" / "processed" / "dataset_limpio_adzuna.csv")


def predecir_vacante(titulo, empresa, industria, estado, tipo_empleo,
                     fecha_publicacion="2026-09-20", fecha_extraccion="2026-09-25"):
    """Deriva las variables de la vacante, aplica el preprocesador y predice con ambos modelos."""
    nueva = pd.DataFrame([{
        "titulo_puesto": titulo, "empresa": empresa, "industria": industria,
        "ubicacion_estado": estado, "tipo_empleo": tipo_empleo,
        "fecha_publicacion": fecha_publicacion, "fecha_extraccion": fecha_extraccion,
    }])
    # Se calcula junto con el dataset para que n_vacantes_empresa cuente igual que al entrenar
    base = pd.concat([df_limpio, nueva], ignore_index=True)
    fila = agregar_variables(base).iloc[[-1]]
    fila_t = pd.DataFrame(
        prep["transformador"].transform(fila[prep["cols_numericas"] + prep["cols_categoricas"]]),
        columns=X_train.columns,
    )
    return rf.predict(fila_t)[0], xgb.predict(fila_t)[0]


ejemplos = [
    ("Asesor de ventas", "Empresa nueva", "Empleos en ventas", "Guerrero", "Tiempo completo"),
    ("Asesor de ventas", "Empresa nueva", "Empleos en ventas", "Nuevo León", "Tiempo completo"),
    ("Gerente de tienda", "Tiendas NETO", "Empleos en ventas", "Guerrero", "Tiempo completo"),
    ("Ingeniero civil con experiencia", "Empresa nueva", "No especificado", "Guerrero", "Tiempo completo"),
    ("Ingeniero civil con experiencia", "Empresa nueva", "No especificado", "Ciudad de México", "Tiempo completo"),
    ("Auxiliar de almacen temporal", "Empresa nueva", "No especificado", "Guerrero", "Tiempo completo"),
    ("Profesor/a de matematicas", "SuperProf", "Empleos en educación", "Guerrero", "Medio tiempo"),
]
filas_ej = []
for tit, emp, ind, ciu, tipo in ejemplos:
    p_rf, p_xgb = predecir_vacante(tit, emp, ind, ciu, tipo)
    filas_ej.append(f"| {tit} | {emp} | {ind} | {ciu} | {tipo} | ${p_rf:,.0f} | ${p_xgb:,.0f} |")

texto = f"""# Evidencia: generacion de predicciones (Scrum 37)

## Predicciones sobre el conjunto de prueba
Se predijo el salario de las {len(pred)} vacantes de prueba (que los modelos no vieron al entrenar).
Detalle por vacante en `reports/predicciones_test.csv`; grafica en `reports/figures/05_real_vs_predicho.png`.

- Error absoluto medio Random Forest: ${pred['error_abs_rf'].mean():,.0f} MXN
- Error absoluto medio XGBoost: ${pred['error_abs_xgb'].mean():,.0f} MXN

## Ejemplos de prediccion para vacantes nuevas (salario anual estimado, MXN)
| Titulo | Empresa | Industria | Ciudad | Tipo de empleo | Random Forest | XGBoost |
|---|---|---|---|---|---|---|
{chr(10).join(filas_ej)}

Nota: el modelo usa {len(prep["cols_categoricas"]) + len(prep["cols_numericas"])} variables: las 3 de Adzuna
(industria, estado, tipo de empleo), las derivadas del titulo, la empresa y las fechas, y el ingreso de
referencia de la ENOE para el grupo de ocupacion del puesto
(ver `log_preparacion.md`). Por eso dos vacantes de la misma industria y estado ya pueden recibir
predicciones distintas segun el puesto.
Son estimaciones iniciales, no los valores definitivos.
"""
(REPORTS_DIR / "log_predicciones.md").write_text(texto, encoding="utf-8")
print(texto)
