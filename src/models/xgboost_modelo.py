import joblib
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from utils_datos import cargar_train_test, MODELS_DIR, REPORTS_DIR


# ---------------------------------------------------------------------------
# Scrum 35 - Implementar XGBoost
# ---------------------------------------------------------------------------
def crear_modelo_xgb():
    """Define XGBoost con hiperparametros conservadores (dataset chico)."""
    return XGBRegressor(
        n_estimators=200,    # numero de arboles (se construyen uno tras otro)
        max_depth=3,         # arboles chicos: XGBoost sobreajusta mas facil que RF
        learning_rate=0.05,  # cuanto corrige cada arbol al anterior
        reg_lambda=1.0,      # regularizacion L2
        random_state=42,
    )


# ---------------------------------------------------------------------------
# Scrum 36 - Entrenar el modelo XGBoost
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    X_train, y_train, X_test, y_test = cargar_train_test()

    modelo = crear_modelo_xgb()
    modelo.fit(X_train, y_train)

    pred_train = modelo.predict(X_train)
    pred_test = modelo.predict(X_test)
    mae_train, r2_train = mean_absolute_error(y_train, pred_train), r2_score(y_train, pred_train)
    mae_test, r2_test = mean_absolute_error(y_test, pred_test), r2_score(y_test, pred_test)

    joblib.dump(modelo, MODELS_DIR / "xgboost.joblib")

    importancias = (
        pd.Series(modelo.feature_importances_, index=X_train.columns)
        .sort_values(ascending=False)
        .head(8)
    )
    tabla_imp = "\n".join(f"- `{c}`: {v:.1%}" for c, v in importancias.items())

    texto = f"""# Evidencia: XGBoost (Scrums 35-36)

## Scrum 35 - Implementar XGBoost
Modelo: `XGBRegressor` (libreria xgboost).
Hiperparametros: `n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, `reg_lambda=1.0`, `random_state=42`.
A diferencia de Random Forest, los arboles se construyen en secuencia y cada uno corrige los
errores del anterior; por eso se usan arboles chicos y tasa de aprendizaje baja con pocos datos.

## Scrum 36 - Entrenar el modelo XGBoost
Entrenado con {len(X_train)} registros y {X_train.shape[1]} columnas. Modelo guardado en `models/xgboost.joblib`.

| Conjunto | MAE (MXN) | R2 |
|---|---|---|
| Entrenamiento ({len(X_train)}) | ${mae_train:,.0f} | {r2_train:.2f} |
| Prueba ({len(X_test)}) | ${mae_test:,.0f} | {r2_test:.2f} |

Con {len(X_test)} registros de prueba, estas metricas son una referencia preliminar.

## Variables con mayor importancia (top 8)
{tabla_imp}
"""
    (REPORTS_DIR / "log_xgboost.md").write_text(texto, encoding="utf-8")
    print(texto)
    print("Modelo guardado en:", MODELS_DIR / "xgboost.joblib")
